"""Undefined metric cases and the validation threshold rule."""

from __future__ import annotations

import numpy as np
import pytest

from fraud_gnn.evaluation.metrics import classification_metrics
from fraud_gnn.evaluation.thresholds import select_f1_threshold


def test_all_negative_predictions_leave_precision_undefined() -> None:
    metrics = classification_metrics(
        np.array([0, 1, 0, 1]),
        np.array([0.1, 0.2, 0.0, 0.05]),
        threshold=0.5,
    )
    assert metrics["precision_illicit"] is None
    assert metrics["recall_illicit"] == 0.0
    assert metrics["f1_illicit"] is None
    assert metrics["tp"] == 0
    assert metrics["fn"] == 2
    assert metrics["average_precision"] is not None


def test_single_class_ranking_metrics_are_undefined() -> None:
    metrics = classification_metrics(np.array([0, 0, 0]), np.array([0.2, 0.8, 0.1]), threshold=0.5)
    assert metrics["recall_illicit"] is None
    assert metrics["average_precision"] is None
    assert metrics["roc_auc"] is None


def test_threshold_maximises_illicit_f1() -> None:
    labels = np.array([1, 0, 1, 0])
    probabilities = np.array([0.9, 0.8, 0.2, 0.1])
    threshold, metrics = select_f1_threshold(labels, probabilities)
    # 0.9 alone: precision 1, recall 0.5, F1 2/3.
    # 0.9, 0.8, and 0.2: precision 2/3, recall 1, F1 0.8.
    assert threshold == 0.2
    assert metrics["f1_illicit"] == pytest.approx(0.8)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1


def test_equal_f1_keeps_the_higher_threshold() -> None:
    labels = np.array([0, 1, 0, 0, 0, 1])
    probabilities = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.50])
    threshold, metrics = select_f1_threshold(labels, probabilities)
    assert threshold == 0.90
    assert metrics["f1_illicit"] == pytest.approx(0.5)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
