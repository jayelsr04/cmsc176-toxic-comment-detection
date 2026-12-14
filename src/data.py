"""Data loading, sampling, and light cleaning for Civil Comments (Phase 1)."""

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset

LABEL_COLS = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def light_clean(text: str) -> str:
    """Strip URLs, HTML tags, and extra whitespace; keep stop words & punctuation."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_civil_comments_splits(
    train_sample_size: int = 200_000,
    seed: int = 42,
    cache_dir: str | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load google/civil_comments, sample train split, and apply light cleaning.

    Returns (train_df, val_df, test_df) with columns:
      - text (raw)
      - clean_text (lightly cleaned)
      - 7 continuous label columns in [0, 1]
    """
    ds = load_dataset("google/civil_comments", cache_dir=cache_dir)

    cols = ["text"] + LABEL_COLS

    train_full = ds["train"].select_columns(cols)
    if train_sample_size and train_sample_size < len(train_full):
        train_ds = train_full.shuffle(seed=seed).select(range(train_sample_size))
    else:
        train_ds = train_full

    val_ds = ds["validation"].select_columns(cols)
    test_ds = ds["test"].select_columns(cols)

    train_df = train_ds.to_pandas()
    val_df = val_ds.to_pandas()
    test_df = test_ds.to_pandas()

    for df in (train_df, val_df, test_df):
        df["clean_text"] = df["text"].map(light_clean)

    return train_df, val_df, test_df


def binarize_labels(df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
    """Convert continuous annotator scores to binary multi-label matrix (score >= 0.5)."""
    return (df[LABEL_COLS].to_numpy(dtype=np.float32) >= threshold).astype(np.int32)


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: str | Path,
) -> Dict[str, Path]:
    """Save sampled & cleaned splits to parquet for fast reload across notebooks."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_path / "train_200k.parquet",
        "val": out_path / "val_full.parquet",
        "test": out_path / "test_full.parquet",
    }
    train_df.to_parquet(paths["train"], index=False)
    val_df.to_parquet(paths["val"], index=False)
    test_df.to_parquet(paths["test"], index=False)
    return paths
