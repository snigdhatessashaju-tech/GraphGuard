"""Validation-only operating points for the illicit class."""

from __future__ import annotations

import numpy as np

from fraud_gnn.evaluation.metrics import classification_metrics


def select_f1_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, float | int | None]]:
    """Choose the illicit F1 threshold from validation scores.

    Scores are swept from high to low, and equal scores are applied together.
    A tie keeps the higher threshold, which does not add alerts without an F1 gain.
    """
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.shape != probabilities.shape:
        raise ValueError("Labels and probabilities must have the same shape.")
    n_positive = int(np.sum(y_true == 1))
    if n_positive == 0:
        raise ValueError("Illicit F1 needs at least one illicit validation row.")

    order = np.argsort(-probabilities, kind="mergesort")
    y_sorted = y_true[order]
    scores = probabilities[order]
    true_positive = 0
    false_positive = 0
    best_f1 = -1.0
    best_threshold = float(np.max(scores) + 1.0)
    index = 0
    n_rows = len(y_sorted)
    while index < n_rows:
        start = index
        threshold = float(scores[start])
        while index < n_rows and scores[index] == scores[start]:
            if y_sorted[index] == 1:
                true_positive += 1
            else:
                false_positive += 1
            index += 1
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / n_positive
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold, classification_metrics(y_true, probabilities, best_threshold)
