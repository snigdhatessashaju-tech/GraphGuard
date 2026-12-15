"""Logistic regression and random forest baselines."""

from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight


def training_class_weight(y_train: np.ndarray) -> dict[int, float]:
    """Balanced weights from the rows actually used to fit the model."""
    labels = np.asarray(y_train).astype(int)
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError(
            "Class weights require both licit (0) and illicit (1) labels in the "
            "current training rows. Validation and test labels are not used."
        )
    weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=labels)
    return {0: float(weights[0]), 1: float(weights[1])}


def logistic_rank(average_precision: float, c_value: float) -> tuple[float, float, float]:
    """Sort key: higher average precision, then C closer to 1, then smaller C."""
    return (-average_precision, abs(math.log10(c_value)), c_value)


def forest_rank(average_precision: float, max_depth: int) -> tuple[float, int]:
    """Sort key: higher average precision, then a shallower tree."""
    return (-average_precision, max_depth)


def make_logistic_regression(
    c_value: float,
    max_iter: int,
    class_weight: dict[int, float],
    seed: int,
) -> LogisticRegression:
    """L2 logistic regression. ``C`` is the inverse regularisation strength."""
    return LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=seed,
    )


def make_random_forest(
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
    n_jobs: int,
    class_weight: dict[int, float],
    seed: int,
) -> RandomForestClassifier:
    """A depth-capped forest. Scaling is not applied to its inputs."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=n_jobs,
        class_weight=class_weight,
        random_state=seed,
    )
