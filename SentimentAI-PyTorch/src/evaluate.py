"""Evaluation metrics, error analysis and all plots.

Run test-set evaluation from saved artifacts:  python -m src.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch import nn

import config

sns.set_theme(style="whitegrid", context="notebook")
LABELS = [config.ID2LABEL[0], config.ID2LABEL[1]]
PALETTE = {"negative": "#d1495b", "positive": "#2e86ab"}


def _save(fig, name: str, plots_dir: Path) -> Path:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    path = plots_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ----------------------------------------------------------------------------
# Model evaluation
# ----------------------------------------------------------------------------
@torch.inference_mode()
def predict_loader(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (cross-entropy loss, true labels, Softmax probabilities [n, 2])."""
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, ys, probs = 0.0, [], []
    for x, y in loader:
        logits = model(x.to(device))
        total_loss += criterion(logits, y.to(device)).item()
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    return total_loss / len(y_true), y_true, np.concatenate(probs)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, loss: float) -> dict:
    y_pred = probs.argmax(axis=1)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),       # positive class
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probs[:, 1])),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=LABELS,
                                                       output_dict=True, digits=4),
        "n_samples": int(len(y_true)),
    }


def error_analysis(texts: pd.Series, y_true: np.ndarray, probs: np.ndarray, n: int = 8) -> pd.DataFrame:
    """Most confidently wrong reviews (largest probability on the wrong class)."""
    y_pred = probs.argmax(axis=1)
    wrong = np.where(y_pred != y_true)[0]
    df = pd.DataFrame({"review_excerpt": texts.iloc[wrong].str.slice(0, 260).values,
                       "true": [LABELS[i] for i in y_true[wrong]],
                       "predicted": [LABELS[i] for i in y_pred[wrong]],
                       "confidence": probs[wrong].max(axis=1)})
    return df.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Plots (each returns the figure and saves a PNG)
# ----------------------------------------------------------------------------
def plot_sentiment_distribution(df: pd.DataFrame, plots_dir=config.PLOTS_DIR, title_suffix=""):
    counts = df["label"].map(config.ID2LABEL).value_counts().reindex(LABELS)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE, legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")
    ax.set(title=f"Sentiment Class Distribution{title_suffix}", xlabel="Sentiment", ylabel="Number of reviews")
    _save(fig, "01_sentiment_distribution.png", plots_dir)
    return fig


def plot_length_distribution(df: pd.DataFrame, plots_dir=config.PLOTS_DIR):
    words = df["clean_text"].str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(words.clip(upper=words.quantile(0.99)), bins=50, color="#4c6a92", ax=axes[0])
    axes[0].axvline(words.median(), color="red", ls="--", label=f"median = {words.median():.0f}")
    axes[0].set(title="Review Length Distribution (words, top 1% clipped)", xlabel="Words per review",
                ylabel="Number of reviews")
    axes[0].legend()
    plot_df = pd.DataFrame({"words": words, "sentiment": df["label"].map(config.ID2LABEL)})
    sns.boxplot(data=plot_df, x="sentiment", y="words", hue="sentiment", order=LABELS, palette=PALETTE,
                showfliers=False, legend=False, ax=axes[1])
    axes[1].set(title="Review Length by Sentiment", xlabel="Sentiment", ylabel="Words per review")
    fig.tight_layout()
    _save(fig, "02_review_length_distribution.png", plots_dir)
    return fig


def _curve(history: dict, key: str, ylabel: str, title: str, fname: str, plots_dir):
    epochs = history["epoch"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history[f"train_{key}"], "o-", label=f"Training {key}", color="#2e86ab")
    ax.plot(epochs, history[f"val_{key}"], "s-", label=f"Validation {key}", color="#d1495b")
    ax.axvline(history["best_epoch"], color="green", ls="--", label=f"Best epoch ({history['best_epoch']})")
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.set_xticks(epochs)
    ax.legend()
    _save(fig, fname, plots_dir)
    return fig


def plot_loss_curve(history, plots_dir=config.PLOTS_DIR):
    return _curve(history, "loss", "Cross-entropy loss", "Training vs Validation Loss", "03_loss_curve.png", plots_dir)


def plot_accuracy_curve(history, plots_dir=config.PLOTS_DIR):
    return _curve(history, "acc", "Accuracy", "Training vs Validation Accuracy", "04_accuracy_curve.png", plots_dir)


def plot_confusion_matrix(cm, plots_dir=config.PLOTS_DIR, title="Confusion Matrix (Test Set)"):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, cbar=False, ax=ax)
    ax.set(title=title, xlabel="Predicted label", ylabel="True label")
    _save(fig, "05_confusion_matrix.png", plots_dir)
    return fig


def plot_roc_curve(y_true, probs, plots_dir=config.PLOTS_DIR):
    fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
    auc = roc_auc_score(y_true, probs[:, 1])
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, color="#2e86ab", lw=2, label=f"SentimentMLP (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random classifier (AUC = 0.5)")
    ax.set(title="ROC Curve (Test Set)", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    _save(fig, "06_roc_curve.png", plots_dir)
    return fig


def plot_prf_comparison(report: dict, plots_dir=config.PLOTS_DIR):
    rows = [(cls, m, report[cls][m]) for cls in LABELS + ["macro avg"]
            for m in ("precision", "recall", "f1-score")]
    df = pd.DataFrame(rows, columns=["class", "metric", "score"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="class", y="score", hue="metric", palette="viridis", ax=ax)
    ax.set(title="Precision, Recall and F1-score by Class (Test Set)", xlabel="Class", ylabel="Score",
           ylim=(max(0, df.score.min() - 0.05), 1.0))
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    ax.legend(loc="lower right")
    _save(fig, "07_precision_recall_f1.png", plots_dir)
    return fig


# ----------------------------------------------------------------------------
# CLI: evaluate saved model on the untouched test split
# ----------------------------------------------------------------------------
def run_evaluation(models_dir: Path = config.MODELS_DIR, outputs_dir: Path = config.OUTPUTS_DIR) -> dict:
    from src.dataset import load_imdb, make_dataloader, prepare_splits
    from src.model import SentimentMLP
    from src.train import get_device, set_seed

    set_seed()
    device = get_device()
    models_dir, outputs_dir = Path(models_dir), Path(outputs_dir)
    cfg = json.loads((models_dir / config.MODEL_CONFIG_PATH.name).read_text())
    vectorizer = joblib.load(models_dir / config.VECTORIZER_PATH.name)
    model = SentimentMLP.from_config(cfg)
    model.load_state_dict(torch.load(models_dir / config.MODEL_PATH.name, map_location=device))

    splits, report = prepare_splits(load_imdb())
    X_test = vectorizer.transform(splits["test"]["clean_text"])          # transform only
    loss, y_true, probs = predict_loader(model, make_dataloader(X_test, splits["test"]["label"].values), device)
    metrics = compute_metrics(y_true, probs, loss)
    history = json.loads((outputs_dir / config.HISTORY_PATH.name).read_text())
    out = {"dataset": report, "training": {k: history[k] for k in
           ("best_epoch", "best_val_loss", "epochs_run", "stop_reason", "device")}, "test": metrics}
    (outputs_dir / config.METRICS_PATH.name).write_text(json.dumps(out, indent=2))
    plots = outputs_dir / "plots"
    plot_loss_curve(history, plots); plot_accuracy_curve(history, plots)
    plot_confusion_matrix(metrics["confusion_matrix"], plots)
    plot_roc_curve(y_true, probs, plots)
    plot_prf_comparison(metrics["classification_report"], plots)
    plt.close("all")
    print(f"Test loss {loss:.4f} | accuracy {metrics['accuracy']:.4f} | precision {metrics['precision']:.4f} | "
          f"recall {metrics['recall']:.4f} | F1 {metrics['f1']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}")
    print(f"Metrics written to {outputs_dir / config.METRICS_PATH.name}")
    return out


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description="Evaluate the saved model on the test split")
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=config.OUTPUTS_DIR)
    args = parser.parse_args()
    run_evaluation(args.models_dir, args.outputs_dir)
