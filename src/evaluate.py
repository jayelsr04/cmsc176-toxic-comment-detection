"""Evaluation utilities for Classification, Severity Scoring, and Plausibility Export (Phase 6)."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import LABEL_COLS

SEVERITY_ORDER = ["None", "Mild", "Moderate", "Severe"]
SEVERITY_TO_INT = {name: i for i, name in enumerate(SEVERITY_ORDER)}


def map_severity_level(score: float, threshold: float) -> str:
    """Map continuous toxicity score to None / Mild / Moderate / Severe."""
    if score < threshold:
        return "None"
    if score < 0.67:
        return "Mild"
    if score < 0.83:
        return "Moderate"
    return "Severe"


def evaluate_classification(
    y_true_bin: np.ndarray,
    probs: np.ndarray,
    thresholds: Dict[str, float],
) -> pd.DataFrame:
    """Per-attribute PR-AUC (primary), ROC-AUC, Precision, Recall, and F1."""
    rows = []
    for idx, label in enumerate(LABEL_COLS):
        t = thresholds[label]
        y_pred = (probs[:, idx] >= t).astype(int)
        has_pos = int(y_true_bin[:, idx].sum()) > 0
        rows.append(
            {
                "attribute": label,
                "threshold": t,
                "pr_auc": float(average_precision_score(y_true_bin[:, idx], probs[:, idx])) if has_pos else 0.0,
                "roc_auc": float(roc_auc_score(y_true_bin[:, idx], probs[:, idx])) if has_pos else float("nan"),
                "precision": float(precision_score(y_true_bin[:, idx], y_pred, zero_division=0)),
                "recall": float(recall_score(y_true_bin[:, idx], y_pred, zero_division=0)),
                "f1": float(f1_score(y_true_bin[:, idx], y_pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_severity(
    gold_toxicity: np.ndarray,
    pred_toxicity: np.ndarray,
    pred_threshold: float,
    gold_threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate severity scoring via Spearman, Pearson, and Quadratic Weighted Kappa (QWK)."""
    spearman_r, spearman_p = spearmanr(gold_toxicity, pred_toxicity)
    pearson_r, pearson_p = pearsonr(gold_toxicity, pred_toxicity)

    gold_levels = [
        SEVERITY_TO_INT[map_severity_level(float(s), gold_threshold)] for s in gold_toxicity
    ]
    pred_levels = [
        SEVERITY_TO_INT[map_severity_level(float(s), pred_threshold)] for s in pred_toxicity
    ]
    qwk = float(cohen_kappa_score(gold_levels, pred_levels, weights="quadratic"))

    return {
        "spearman_r": round(float(spearman_r), 4),
        "spearman_p": float(spearman_p),
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": float(pearson_p),
        "quadratic_weighted_kappa": round(qwk, 4),
    }


def export_plausibility_sample(
    test_df: pd.DataFrame,
    pred_toxicity: np.ndarray,
    toxicity_threshold: float,
    out_csv: str | Path,
    n_samples: int = 100,
    seed: int = 42,
) -> Path:
    """Export 100 randomly sampled flagged test comments for manual rationale annotation (T14)."""
    flagged_mask = pred_toxicity >= toxicity_threshold
    flagged_indices = np.where(flagged_mask)[0]

    rng = np.random.default_rng(seed)
    chosen = rng.choice(flagged_indices, size=min(n_samples, len(flagged_indices)), replace=False)

    rows = []
    for idx in chosen:
        score = float(pred_toxicity[idx])
        rows.append(
            {
                "test_index": int(idx),
                "text": str(test_df.iloc[idx]["text"]),
                "predicted_toxicity": round(score, 4),
                "severity": map_severity_level(score, toxicity_threshold),
                "human_rationale_words": "",
            }
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def save_json(payload: Dict, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
