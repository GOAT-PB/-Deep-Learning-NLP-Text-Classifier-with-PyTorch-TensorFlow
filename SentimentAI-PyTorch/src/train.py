"""Training pipeline: seeding, early stopping, fit loop and artifact saving.

Run end-to-end:  python -m src.train
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

import config
from src.model import SentimentMLP, count_parameters


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarlyStopping:
    """Stop when validation loss has not improved for ``patience`` epochs.

    Keeps the best weights in memory and (optionally) checkpoints them to disk.
    """

    def __init__(self, patience: int = config.PATIENCE, min_delta: float = config.MIN_DELTA,
                 checkpoint_path: Path | None = None):
        self.patience, self.min_delta, self.checkpoint_path = patience, min_delta, checkpoint_path
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict | None = None
        self.counter = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> tuple[bool, bool]:
        """Returns ``(improved, should_stop)``."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch, self.counter = val_loss, epoch, 0
            self.best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            if self.checkpoint_path is not None:
                Path(self.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.best_state, self.checkpoint_path)
            return True, False
        self.counter += 1
        return False, self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is None:
            raise RuntimeError("No checkpoint to restore: step() never saw an improvement")
        model.load_state_dict(self.best_state)


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        if y.size(0) < 2:
            raise RuntimeError("Singleton batch reached BatchNorm; check the DataLoader")
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


@torch.inference_mode()
def validate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += y.size(0)
    return total_loss / n, correct / n


def fit(model, train_loader, val_loader, device, lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY, max_epochs=config.MAX_EPOCHS,
        patience=config.PATIENCE, checkpoint_path: Path | None = config.MODEL_PATH,
        verbose: bool = True) -> dict:
    """Train with AdamW, ReduceLROnPlateau and early stopping on validation loss.

    The best weights (lowest validation loss) are restored into ``model`` before returning.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.SCHEDULER_FACTOR, patience=config.SCHEDULER_PATIENCE)
    stopper = EarlyStopping(patience, config.MIN_DELTA, checkpoint_path)
    history = {k: [] for k in ("epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr", "seconds")}
    stop_reason = f"reached max_epochs={max_epochs}"

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = validate(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        improved, should_stop = stopper.step(va_loss, model, epoch)
        secs = time.time() - t0
        for k, v in zip(history, (epoch, tr_loss, va_loss, tr_acc, va_acc, current_lr, secs)):
            history[k].append(v)
        if verbose:
            print(f"Epoch {epoch:02d}/{max_epochs} | train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} | "
                  f"train_acc {tr_acc:.4f} | val_acc {va_acc:.4f} | lr {current_lr:.2e} | {secs:.1f}s"
                  f"{'  <- best (checkpoint saved)' if improved else ''}")
        if should_stop:
            stop_reason = f"early stopping: no val_loss improvement for {patience} epochs"
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}.")
            break

    stopper.restore_best(model)
    history.update(best_epoch=stopper.best_epoch, best_val_loss=stopper.best_loss,
                   epochs_run=len(history["epoch"]), stop_reason=stop_reason, device=str(device))
    if verbose:
        print(f"Restored best weights from epoch {stopper.best_epoch} (val_loss {stopper.best_loss:.4f}).")
    return history


def save_artifacts(model: SentimentMLP, vectorizer, history: dict, models_dir: Path = config.MODELS_DIR,
                   outputs_dir: Path = config.OUTPUTS_DIR) -> dict[str, Path]:
    """Persist model weights, vectorizer, configuration, label map and history."""
    models_dir, outputs_dir = Path(models_dir), Path(outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    paths = {"model": models_dir / config.MODEL_PATH.name,
             "vectorizer": models_dir / config.VECTORIZER_PATH.name,
             "model_config": models_dir / config.MODEL_CONFIG_PATH.name,
             "label_map": models_dir / config.LABEL_MAP_PATH.name,
             "history": outputs_dir / config.HISTORY_PATH.name}
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, paths["model"])
    joblib.dump(vectorizer, paths["vectorizer"])
    trainable, total = count_parameters(model)
    cfg = {**model.get_config(), "trainable_parameters": trainable, "seed": config.SEED,
           "tfidf": {"max_features": config.MAX_FEATURES, "ngram_range": list(config.NGRAM_RANGE),
                     "min_df": config.MIN_DF, "max_df": config.MAX_DF, "sublinear_tf": config.SUBLINEAR_TF},
           "training": {"learning_rate": config.LEARNING_RATE, "batch_size": config.BATCH_SIZE,
                        "max_epochs": config.MAX_EPOCHS, "patience": config.PATIENCE,
                        "weight_decay": config.WEIGHT_DECAY, "optimizer": "AdamW",
                        "scheduler": "ReduceLROnPlateau", "torch_version": torch.__version__}}
    paths["model_config"].write_text(json.dumps(cfg, indent=2))
    paths["label_map"].write_text(json.dumps({"label2id": config.LABEL2ID,
                                              "id2label": {str(k): v for k, v in config.ID2LABEL.items()}}, indent=2))
    paths["history"].write_text(json.dumps(history, indent=2))
    return paths


def run_training(max_epochs: int = config.MAX_EPOCHS, models_dir: Path = config.MODELS_DIR,
                 outputs_dir: Path = config.OUTPUTS_DIR) -> dict:
    """Full pipeline: load -> split -> TF-IDF (train only) -> train -> save."""
    from src.dataset import build_vectorizer, load_imdb, make_dataloader, prepare_splits

    set_seed()
    device = get_device()
    print(f"Device: {device}")
    splits, report = prepare_splits(load_imdb())
    print("Split sizes:", report["split_sizes"], "| cross-split duplicates:", report["cross_split_duplicates"])

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(splits["train"]["clean_text"])      # fit on TRAIN only
    X_val = vectorizer.transform(splits["val"]["clean_text"])
    print("TF-IDF train matrix:", X_train.shape, "| val:", X_val.shape)

    train_loader = make_dataloader(X_train, splits["train"]["label"].values, shuffle=True)
    val_loader = make_dataloader(X_val, splits["val"]["label"].values)
    model = SentimentMLP(input_dim=X_train.shape[1])
    history = fit(model, train_loader, val_loader, device, max_epochs=max_epochs,
                  checkpoint_path=Path(models_dir) / config.MODEL_PATH.name)
    paths = save_artifacts(model, vectorizer, history, models_dir, outputs_dir)
    print("Saved:", {k: str(v) for k, v in paths.items()})
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SentimentAI (TF-IDF + PyTorch MLP)")
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR)
    args = parser.parse_args()
    run_training(args.max_epochs, args.models_dir, args.outputs_dir)
