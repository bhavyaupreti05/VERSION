"""Early-warning evaluation metrics: PR-AUC, latency, per-family, benign FPs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Precision-Recall AUC (Average Precision)."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(average_precision_score(y_true, y_score))


def compute_early_warning_latency(te_index: int, alert_index: int | None) -> int | None:
    """Return events before te (te_index - alert_index), or None if no alert fired."""
    if alert_index is None:
        return None
    return int(te_index - alert_index)


def evaluate_per_family(
    metadata_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Compute per-ransomware-family detection rate and mean score."""
    df = metadata_df.copy()
    df["score"] = scores
    ransom_df = df[df["label"] == 1]

    results: dict[str, dict[str, Any]] = {}
    for family, group in ransom_df.groupby("family"):
        detected = (group["score"] >= threshold).to_numpy()
        results[str(family)] = {
            "count": int(len(group)),
            "detection_rate": float(np.mean(detected)),
            "mean_score": float(group["score"].mean()),
        }
    return results


def evaluate_benign_false_positives(
    metadata_df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Compute per-benign-app-category false positive rate."""
    df = metadata_df.copy()
    df["score"] = scores
    benign_df = df[df["label"] == 0]

    results: dict[str, dict[str, Any]] = {}
    for category, group in benign_df.groupby("family"):
        fps = (group["score"] >= threshold).to_numpy()
        results[str(category)] = {
            "count": int(len(group)),
            "false_positive_rate": float(np.mean(fps)),
            "false_positives": int(np.sum(fps)),
        }
    return results
