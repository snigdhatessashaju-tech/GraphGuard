"""Small baseline fits. These do not touch the Elliptic files or the test split."""

from __future__ import annotations

import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_gnn.models.baseline import forest_rank, logistic_rank, make_logistic_regression, training_class_weight
from fraud_gnn.training.train_baseline import (
    positive_probabilities,
    prediction_table,
    select_logistic_regression,
    select_random_forest,
)


def test_class_weight_uses_only_the_supplied_training_labels() -> None:
    weights = training_class_weight(np.array([0, 0, 0, 1]))
    assert weights[1] > weights[0]


def test_rank_keys_prefer_validation_score_then_simpler_models() -> None:
    assert logistic_rank(0.8, 10.0) < logistic_rank(0.2, 1.0)
    assert logistic_rank(0.5, 1.0) < logistic_rank(0.5, 0.1)
    assert logistic_rank(0.5, 0.1) < logistic_rank(0.5, 10.0)
    assert forest_rank(0.5, 12) < forest_rank(0.5, 24)


def test_selection_functions_do_not_accept_test_arrays() -> None:
    for function in (select_logistic_regression, select_random_forest):
        assert "test" not in inspect.signature(function).parameters


def test_logistic_selection_and_reloaded_predictions(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(40, 3))
    y_train = (x_train[:, 0] > 0).astype(int)
    y_train[0] = 0
    y_train[1] = 1
    x_validation = rng.normal(size=(20, 3))
    y_validation = (x_validation[:, 0] > 0).astype(int)
    y_validation[0] = 0
    y_validation[1] = 1
    selected = select_logistic_regression(
        x_train,
        y_train,
        x_validation,
        y_validation,
        c_grid=(0.1, 1.0),
        max_iter=200,
        seed=0,
    )
    probabilities = positive_probabilities(selected["model"], x_validation)
    assert probabilities.shape == (20,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    model_path = tmp_path / "logistic.joblib"
    joblib.dump(selected["model"], model_path)
    restored = joblib.load(model_path)
    assert np.allclose(positive_probabilities(restored, x_validation), probabilities)
    table = prediction_table(
        np.arange(20),
        np.full(20, 35),
        y_validation,
        probabilities,
        threshold=0.5,
        model_name="logistic_regression",
        split_name="validation",
    )
    csv_path = tmp_path / "predictions.csv"
    table.to_csv(csv_path, index=False)
    loaded = pd.read_csv(csv_path)
    assert list(loaded.columns)[:5] == [
        "tx_id",
        "time_step",
        "true_label",
        "illicit_probability",
        "predicted_class",
    ]
    assert len(loaded) == 20


def test_random_forest_probability_shape() -> None:
    rng = np.random.default_rng(1)
    x_train = rng.normal(size=(30, 2))
    y_train = (x_train[:, 0] + x_train[:, 1] > 0).astype(int)
    y_train[0] = 0
    y_train[1] = 1
    x_validation = rng.normal(size=(10, 2))
    y_validation = (x_validation[:, 0] + x_validation[:, 1] > 0).astype(int)
    y_validation[0] = 0
    y_validation[1] = 1
    selected = select_random_forest(
        x_train,
        y_train,
        x_validation,
        y_validation,
        n_estimators=5,
        max_depth_grid=(2, 4),
        min_samples_leaf=1,
        n_jobs=1,
        seed=1,
    )
    model = make_logistic_regression(1.0, 100, training_class_weight(y_train), seed=1)
    model.fit(x_train, y_train)
    assert positive_probabilities(model, x_validation).shape == (10,)
    assert positive_probabilities(selected["model"], x_validation).shape == (10,)
    assert selected["chosen"]["max_depth"] in {2, 4}
