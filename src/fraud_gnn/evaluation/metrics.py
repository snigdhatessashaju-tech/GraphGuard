"""Illicit-class metrics. Undefined ratios stay null instead of being coerced to zero."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    """Score illicit-class detection at one threshold, plus threshold-free ranking metrics.

    Precision is null when there are no predicted illicit rows. Recall is null when
    there are no labelled illicit rows. F1 is null when either input is null.
    Average precision and ROC-AUC are null when the labelled rows contain only one class.
    """
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.shape != probabilities.shape:
        raise ValueError(
            f"Label and probability lengths differ: {y_true.shape} vs {probabilities.shape}"
        )
    if y_true.size == 0:
        raise ValueError("Cannot score an empty set of labelled rows.")
    predicted = probabilities >= threshold
    positive = y_true == 1
    negative = y_true == 0
    tp = int(np.sum(predicted & positive))
    fp = int(np.sum(predicted & negative))
    tn = int(np.sum(~predicted & negative))
    fn = int(np.sum(~predicted & positive))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    average_precision = None
    roc_auc = None
    if np.unique(y_true).size == 2:
        average_precision = float(average_precision_score(y_true, probabilities))
        roc_auc = float(roc_auc_score(y_true, probabilities))
    return {
        "threshold": float(threshold),
        "n": int(y_true.size),
        "prevalence_illicit": float(np.mean(positive)),
        "precision_illicit": precision,
        "recall_illicit": recall,
        "f1_illicit": f1,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
