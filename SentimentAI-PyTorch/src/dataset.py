"""Dataset loading, leakage-safe splitting, TF-IDF construction and PyTorch Dataset."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

import config
from src.preprocessing import clean_text


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@dataclass
class RawIMDb:
    train: pd.DataFrame                 # columns: text, label (0 = negative, 1 = positive)
    test: pd.DataFrame | None           # None when no official test split is available
    source: str                         # human-readable provenance
    has_official_split: bool


def download_csv(dest: Path = config.LOCAL_CSV, url: str = config.CSV_URL, force: bool = False) -> Path:
    """Download the fallback CSV copy of IMDb once (about 66 MB)."""
    dest = Path(dest)
    if dest.exists() and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _load_hf() -> RawIMDb:
    from datasets import load_dataset                    # imported lazily: optional dependency
    ds = load_dataset(config.HF_DATASET)
    train = ds["train"].to_pandas()[["text", "label"]]
    test = ds["test"].to_pandas()[["text", "label"]]
    return RawIMDb(train, test, f"Hugging Face Datasets: {config.HF_DATASET} (official train/test split)", True)


def _load_csv() -> RawIMDb:
    path = download_csv()
    df = pd.read_csv(path).rename(columns={"review": "text", "sentiment": "label"})
    df["label"] = df["label"].map(config.LABEL2ID)
    if df["label"].isna().any():
        raise ValueError("Unexpected sentiment labels in the CSV file")
    df["label"] = df["label"].astype(int)
    return RawIMDb(df[["text", "label"]], None,
                   "IMDb 50k reviews CSV copy (no official split; derived from Maas et al., 2011)", False)


def load_imdb(source: str = config.DATA_SOURCE) -> RawIMDb:
    """Load IMDb. ``auto`` tries Hugging Face first and falls back to the CSV copy."""
    if source == "hf":
        return _load_hf()
    if source == "csv":
        return _load_csv()
    if source != "auto":
        raise ValueError("source must be 'auto', 'hf' or 'csv'")
    try:
        return _load_hf()
    except Exception as exc:                              # network, missing package, ...
        print(f"[dataset] Hugging Face load failed ({type(exc).__name__}: {str(exc)[:100]}). "
              "Falling back to the CSV copy.")
        return _load_csv()


# ----------------------------------------------------------------------------
# Splitting (always BEFORE fitting TF-IDF)
# ----------------------------------------------------------------------------
def _prepare(df: pd.DataFrame, name: str, report: dict) -> pd.DataFrame:
    df = df.copy()
    df["clean_text"] = df["text"].map(clean_text)
    n0 = len(df)
    df = df[df["clean_text"].str.len() > 0]
    n_empty = n0 - len(df)
    df = df.drop_duplicates(subset="clean_text", keep="first")
    report[f"{name}_rows_raw"] = n0
    report[f"{name}_empty_removed"] = n_empty
    report[f"{name}_duplicates_removed"] = n0 - n_empty - len(df)
    return df.reset_index(drop=True)


def check_leakage(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Count identical cleaned reviews shared between every pair of splits."""
    names = list(splits)
    sets = {n: set(splits[n]["clean_text"]) for n in names}
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps[f"{a}&{b}"] = len(sets[a] & sets[b])
    return overlaps


def prepare_splits(raw: RawIMDb, seed: int = config.SEED, val_size: float = config.VAL_SIZE,
                   test_size: float = config.TEST_SIZE) -> tuple[dict[str, pd.DataFrame], dict]:
    """Clean, de-duplicate and split. Returns ``(splits, report)``.

    * Official test split available -> keep it untouched; carve a stratified
      validation set out of the training split.
    * Otherwise -> stratified train / validation / test split of the pool.
    Duplicates are removed inside each split and any training review that also
    appears in the test set is dropped, so no review can leak across splits.
    """
    report: dict = {"source": raw.source, "official_test_split": raw.has_official_split}
    if raw.has_official_split:
        pool = _prepare(raw.train, "train_pool", report)
        test = _prepare(raw.test, "test", report)
        leaked = pool["clean_text"].isin(set(test["clean_text"]))
        report["train_rows_removed_overlapping_test"] = int(leaked.sum())
        pool = pool[~leaked].reset_index(drop=True)
        train, val = train_test_split(pool, test_size=val_size, stratify=pool["label"], random_state=seed)
    else:
        pool = _prepare(raw.train, "pool", report)
        rest, test = train_test_split(pool, test_size=test_size, stratify=pool["label"], random_state=seed)
        train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                      stratify=rest["label"], random_state=seed)
    splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    overlaps = check_leakage(splits)
    report["split_sizes"] = {k: len(v) for k, v in splits.items()}
    report["cross_split_duplicates"] = overlaps
    if any(overlaps.values()):
        raise ValueError(f"Data leakage detected between splits: {overlaps}")
    return splits, report


# ----------------------------------------------------------------------------
# TF-IDF
# ----------------------------------------------------------------------------
def build_vectorizer(max_features: int = config.MAX_FEATURES) -> TfidfVectorizer:
    """Unfitted TF-IDF vectorizer. Text must already be passed through ``clean_text``."""
    return TfidfVectorizer(lowercase=False, token_pattern=config.TOKEN_PATTERN,
                           ngram_range=config.NGRAM_RANGE, max_features=max_features,
                           min_df=config.MIN_DF, max_df=config.MAX_DF,
                           sublinear_tf=config.SUBLINEAR_TF, dtype=np.float32)


# ----------------------------------------------------------------------------
# PyTorch Dataset / DataLoader (sparse matrix, dense only per batch)
# ----------------------------------------------------------------------------
class TfidfDataset(Dataset):
    """Keeps the TF-IDF matrix sparse and densifies only the requested mini-batch."""

    def __init__(self, X: sp.spmatrix, y):
        self.X = X.tocsr()
        self.y = torch.as_tensor(np.array(y, copy=True), dtype=torch.long)
        if self.X.shape[0] != len(self.y):
            raise ValueError("X and y must have the same number of rows")

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.X[idx].toarray().ravel()), self.y[idx]

    def __getitems__(self, indices):                      # fast batched path used by DataLoader
        dense = self.X[indices].toarray()
        return [(torch.from_numpy(dense[k]), self.y[i]) for k, i in enumerate(indices)]


def make_dataloader(X, y, batch_size: int = config.BATCH_SIZE, shuffle: bool = False,
                    seed: int = config.SEED) -> DataLoader:
    """DataLoader that never yields a singleton training batch (BatchNorm needs >= 2 samples)."""
    ds = TfidfDataset(X, y)
    drop_last = shuffle and len(ds) % batch_size == 1
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      generator=gen if shuffle else None, num_workers=0,
                      pin_memory=torch.cuda.is_available())
