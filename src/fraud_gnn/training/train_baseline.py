"""Fit logistic regression and random forest under the temporal protocol.

Model selection uses development train (time steps 1–27) and validation
(28–34). The decision threshold maximises illicit-class F1 on validation
probabilities from that development model. Final models are then refit on
time steps 1–34 with those choices frozen. Test time steps 35–49 are scored
once and are not used to pick features, hyperparameters, or thresholds.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score

from fraud_gnn.config import load_config
from fraud_gnn.data.load import load_elliptic
from fraud_gnn.data.preprocess import TabularPreprocessor, feature_metadata, prepare_tables
from fraud_gnn.data.schema import PUBLISHER_FEATURE_CAVEAT
from fraud_gnn.data.split import build_temporal_masks
from fraud_gnn.data.validate import validate_tables
from fraud_gnn.evaluation.metrics import classification_metrics
from fraud_gnn.evaluation.thresholds import select_f1_threshold
from fraud_gnn.models.baseline import (
    forest_rank,
    logistic_rank,
    make_logistic_regression,
    make_random_forest,
    training_class_weight,
)
from fraud_gnn.utils.io import write_json


def positive_probabilities(model: object, features: np.ndarray) -> np.ndarray:
    """Return P(illicit) using the estimator's class order."""
    classes = [int(label) for label in model.classes_]  # type: ignore[attr-defined]
    if 1 not in classes:
        raise RuntimeError(f"Fitted model has classes {classes} and no illicit class.")
    probabilities = model.predict_proba(features)  # type: ignore[attr-defined]
    return np.asarray(probabilities[:, classes.index(1)], dtype=np.float64)


def _fit_estimator(model: object, features: np.ndarray, labels: np.ndarray) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)  # type: ignore[attr-defined]
    return [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]


def select_logistic_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    c_grid: tuple[float, ...],
    max_iter: int,
    seed: int,
) -> dict[str, object]:
    """Pick C by validation average precision. Test data is not an argument."""
    class_weight = training_class_weight(y_train)
    best: dict[str, object] | None = None
    candidates = []
    for c_value in c_grid:
        started = time.perf_counter()
        model = make_logistic_regression(c_value, max_iter, class_weight, seed)
        warnings_seen = _fit_estimator(model, x_train, y_train)
        probabilities = positive_probabilities(model, x_validation)
        score = float(average_precision_score(y_validation, probabilities))
        record = {
            "C": c_value,
            "validation_average_precision": score,
            "seconds": round(time.perf_counter() - started, 3),
            "n_iter": int(np.max(model.n_iter_)),
            "convergence_warnings": warnings_seen,
            "class_weight": class_weight,
        }
        candidates.append(record)
        print(
            f"logistic C={c_value} validation_average_precision={score:.6f} "
            f"seconds={record['seconds']}",
            flush=True,
        )
        rank = logistic_rank(score, c_value)
        if best is None or rank < best["rank"]:  # type: ignore[operator]
            best = {"rank": rank, "model": model, "probabilities": probabilities, "record": record}
        else:
            del model
    if best is None:
        raise RuntimeError("Logistic regression grid was empty.")
    return {
        "model": best["model"],
        "probabilities": best["probabilities"],
        "chosen": best["record"],
        "candidates": candidates,
        "class_weight": class_weight,
    }


def select_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    n_estimators: int,
    max_depth_grid: tuple[int, ...],
    min_samples_leaf: int,
    n_jobs: int,
    seed: int,
) -> dict[str, object]:
    """Pick tree depth by validation average precision. Test data is not an argument."""
    class_weight = training_class_weight(y_train)
    best: dict[str, object] | None = None
    candidates = []
    for depth in max_depth_grid:
        started = time.perf_counter()
        model = make_random_forest(
            n_estimators,
            depth,
            min_samples_leaf,
            n_jobs,
            class_weight,
            seed,
        )
        _fit_estimator(model, x_train, y_train)
        probabilities = positive_probabilities(model, x_validation)
        score = float(average_precision_score(y_validation, probabilities))
        record = {
            "max_depth": depth,
            "n_estimators": n_estimators,
            "min_samples_leaf": min_samples_leaf,
            "validation_average_precision": score,
            "seconds": round(time.perf_counter() - started, 3),
            "class_weight": class_weight,
        }
        candidates.append(record)
        print(
            f"random_forest max_depth={depth} validation_average_precision={score:.6f} "
            f"seconds={record['seconds']}",
            flush=True,
        )
        rank = forest_rank(score, depth)
        if best is None or rank < best["rank"]:  # type: ignore[operator]
            if best is not None:
                del best["model"]
                gc.collect()
            best = {"rank": rank, "model": model, "probabilities": probabilities, "record": record}
        else:
            del model
            gc.collect()
    if best is None:
        raise RuntimeError("Random forest grid was empty.")
    return {
        "model": best["model"],
        "probabilities": best["probabilities"],
        "chosen": best["record"],
        "candidates": candidates,
        "class_weight": class_weight,
    }


def prediction_table(
    tx_id: np.ndarray,
    time_step: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    model_name: str,
    split_name: str,
) -> pd.DataFrame:
    """Labelled-row predictions. Unknown transactions are not included."""
    return pd.DataFrame(
        {
            "tx_id": tx_id.astype(np.int64),
            "time_step": time_step.astype(np.int64),
            "true_label": labels.astype(np.int64),
            "illicit_probability": probabilities.astype(np.float64),
            "predicted_class": (probabilities >= threshold).astype(np.int64),
            "threshold": float(threshold),
            "model": model_name,
            "split": split_name,
        }
    )


def _matrix(
    preprocessor: TabularPreprocessor,
    features: pd.DataFrame,
    mask: np.ndarray,
    scaled: bool,
) -> np.ndarray:
    rows = features.iloc[np.flatnonzero(mask)]
    if scaled:
        return preprocessor.transform_linear(rows)
    return preprocessor.transform_tree(rows)


def _metric_row(model_name: str, stage: str, hyperparameter: str, metrics: dict[str, object]) -> dict[str, object]:
    row = {"model": model_name, "stage": stage, "hyperparameter": hyperparameter}
    row.update(metrics)
    return row


def main() -> int:
    """Train both baselines, score validation, then score the frozen test once."""
    started = time.perf_counter()
    config = load_config()
    from fraud_gnn.utils.reproducibility import set_seed

    set_seed(config.seed)
    features, classes, edges = load_elliptic(config.paths["data_raw"])
    audit = validate_tables(features, classes, edges)
    prepared = prepare_tables(features, classes)
    masks = build_temporal_masks(prepared.time_step, config.splits)
    supervised = masks.supervised(prepared.labelled)
    for name, mask in supervised.items():
        labels = prepared.labels[mask]
        if not (np.any(labels == 0) and np.any(labels == 1)):
            raise RuntimeError(f"{name} does not contain both licit and illicit labels.")

    development = TabularPreprocessor().fit(
        prepared.features.iloc[np.flatnonzero(supervised["dev_train"])],
        prepared.feature_names,
    )
    print(
        f"development preprocessor fit on {development.n_rows_fit_} labelled rows; "
        f"kept {len(development.feature_names_out_ or [])} features",
        flush=True,
    )
    x_dev_linear = _matrix(development, prepared.features, supervised["dev_train"], scaled=True)
    x_val_linear = _matrix(development, prepared.features, supervised["validation"], scaled=True)
    y_dev = prepared.labels[supervised["dev_train"]].astype(int)
    y_val = prepared.labels[supervised["validation"]].astype(int)

    logistic = select_logistic_regression(
        x_dev_linear,
        y_dev,
        x_val_linear,
        y_val,
        config.baseline.logistic_regression.c_grid,
        config.baseline.logistic_regression.max_iter,
        config.seed,
    )
    logistic_threshold, _ = select_f1_threshold(y_val, logistic["probabilities"])  # type: ignore[arg-type]
    logistic_validation = classification_metrics(
        y_val,
        logistic["probabilities"],  # type: ignore[arg-type]
        logistic_threshold,
    )

    x_dev_tree = _matrix(development, prepared.features, supervised["dev_train"], scaled=False)
    x_val_tree = _matrix(development, prepared.features, supervised["validation"], scaled=False)
    forest_config = config.baseline.random_forest
    forest = select_random_forest(
        x_dev_tree,
        y_dev,
        x_val_tree,
        y_val,
        forest_config.n_estimators,
        forest_config.max_depth_grid,
        forest_config.min_samples_leaf,
        forest_config.n_jobs,
        config.seed,
    )
    forest_threshold, _ = select_f1_threshold(y_val, forest["probabilities"])  # type: ignore[arg-type]
    forest_validation = classification_metrics(
        y_val,
        forest["probabilities"],  # type: ignore[arg-type]
        forest_threshold,
    )

    predictions = config.paths["artifacts_predictions"]
    models = config.paths["artifacts_models"]
    tables = config.paths["reports_tables"]
    predictions.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    val_ids = prepared.tx_id[supervised["validation"]]
    val_time = prepared.time_step[supervised["validation"]]
    prediction_table(
        val_ids,
        val_time,
        y_val,
        logistic["probabilities"],  # type: ignore[arg-type]
        logistic_threshold,
        "logistic_regression",
        "validation",
    ).to_csv(predictions / "logistic_regression_validation.csv", index=False)
    prediction_table(
        val_ids,
        val_time,
        y_val,
        forest["probabilities"],  # type: ignore[arg-type]
        forest_threshold,
        "random_forest",
        "validation",
    ).to_csv(predictions / "random_forest_validation.csv", index=False)
    joblib.dump(logistic["model"], models / "logistic_regression_selection.joblib")
    joblib.dump(forest["model"], models / "random_forest_selection.joblib")
    joblib.dump(development, models / "preprocessor_dev_train.joblib")
    chosen_c = float(logistic["chosen"]["C"])  # type: ignore[index]
    chosen_depth = int(forest["chosen"]["max_depth"])  # type: ignore[index]
    del logistic["model"], forest["model"], x_dev_linear, x_val_linear, x_dev_tree, x_val_tree
    gc.collect()

    # Choices above are frozen. Test labels are used only in the metrics below.
    final_preprocessor = TabularPreprocessor().fit(
        prepared.features.iloc[np.flatnonzero(supervised["final_train"])],
        prepared.feature_names,
    )
    x_final_linear = _matrix(final_preprocessor, prepared.features, supervised["final_train"], scaled=True)
    x_test_linear = _matrix(final_preprocessor, prepared.features, supervised["test"], scaled=True)
    y_final = prepared.labels[supervised["final_train"]].astype(int)
    y_test = prepared.labels[supervised["test"]].astype(int)
    final_logistic_weight = training_class_weight(y_final)
    final_logistic = make_logistic_regression(
        chosen_c,
        config.baseline.logistic_regression.max_iter,
        final_logistic_weight,
        config.seed,
    )
    logistic_refit_started = time.perf_counter()
    logistic_refit_warnings = _fit_estimator(final_logistic, x_final_linear, y_final)
    logistic_refit_seconds = round(time.perf_counter() - logistic_refit_started, 3)
    logistic_test_probability = positive_probabilities(final_logistic, x_test_linear)
    logistic_test = classification_metrics(y_test, logistic_test_probability, logistic_threshold)
    print(
        f"final logistic test average_precision={logistic_test['average_precision']} "
        f"f1={logistic_test['f1_illicit']}",
        flush=True,
    )

    x_final_tree = _matrix(final_preprocessor, prepared.features, supervised["final_train"], scaled=False)
    x_test_tree = _matrix(final_preprocessor, prepared.features, supervised["test"], scaled=False)
    del x_final_linear, x_test_linear
    final_forest_weight = training_class_weight(y_final)
    final_forest = make_random_forest(
        forest_config.n_estimators,
        chosen_depth,
        forest_config.min_samples_leaf,
        forest_config.n_jobs,
        final_forest_weight,
        config.seed,
    )
    forest_refit_started = time.perf_counter()
    _fit_estimator(final_forest, x_final_tree, y_final)
    forest_refit_seconds = round(time.perf_counter() - forest_refit_started, 3)
    forest_test_probability = positive_probabilities(final_forest, x_test_tree)
    forest_test = classification_metrics(y_test, forest_test_probability, forest_threshold)
    print(
        f"final random_forest test average_precision={forest_test['average_precision']} "
        f"f1={forest_test['f1_illicit']}",
        flush=True,
    )

    test_ids = prepared.tx_id[supervised["test"]]
    test_time = prepared.time_step[supervised["test"]]
    prediction_table(
        test_ids,
        test_time,
        y_test,
        logistic_test_probability,
        logistic_threshold,
        "logistic_regression",
        "test",
    ).to_csv(predictions / "logistic_regression_test.csv", index=False)
    prediction_table(
        test_ids,
        test_time,
        y_test,
        forest_test_probability,
        forest_threshold,
        "random_forest",
        "test",
    ).to_csv(predictions / "random_forest_test.csv", index=False)
    joblib.dump(final_logistic, models / "logistic_regression_final.joblib")
    joblib.dump(final_forest, models / "random_forest_final.joblib")
    joblib.dump(final_preprocessor, models / "preprocessor_final_train.joblib")

    rows = [
        _metric_row("logistic_regression", "validation", f"C={chosen_c}", logistic_validation),
        _metric_row("logistic_regression", "test", f"C={chosen_c}", logistic_test),
        _metric_row("random_forest", "validation", f"max_depth={chosen_depth}", forest_validation),
        _metric_row("random_forest", "test", f"max_depth={chosen_depth}", forest_test),
    ]
    comparison = pd.DataFrame(rows)
    comparison_path = tables / "baseline_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    try:
        import torch

        mps_available = bool(torch.backends.mps.is_available())
    except Exception as exc:  # pragma: no cover - torch is installed in this project
        mps_available = f"unavailable ({exc})"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "seed": config.seed,
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "compute": "cpu",
        "compute_note": (
            "scikit-learn logistic regression and random forest run on CPU. "
            f"MPS available for later PyTorch models: {mps_available}."
        ),
        "split": {
            "dev_train": list(config.splits.dev_train),
            "validation": list(config.splits.validation),
            "final_train": list(config.splits.final_train),
            "test": list(config.splits.test),
        },
        "test_used_for_selection": False,
        "threshold_rule": (
            "Maximise illicit F1 on validation probabilities from the development-train "
            "model. Ties keep the higher threshold. The threshold is not refit after "
            "the final-train refit and is not chosen with test labels."
        ),
        "selection_metric": "validation average precision (illicit class)",
        "feature_policy": feature_metadata(prepared, development),
        "final_feature_policy": feature_metadata(prepared, final_preprocessor),
        "publisher_feature_caveat": PUBLISHER_FEATURE_CAVEAT if prepared.feature_groups else None,
        "dataset_published_count_match": audit["published_count_match"],
        "logistic_regression": {
            "candidates": logistic["candidates"],
            "chosen": logistic["chosen"],
            "validation_threshold": logistic_threshold,
            "validation_metrics": logistic_validation,
            "final_class_weight": final_logistic_weight,
            "final_fit_seconds": logistic_refit_seconds,
            "final_convergence_warnings": logistic_refit_warnings,
            "test_metrics": logistic_test,
        },
        "random_forest": {
            "candidates": forest["candidates"],
            "chosen": forest["chosen"],
            "validation_threshold": forest_threshold,
            "validation_metrics": forest_validation,
            "final_class_weight": final_forest_weight,
            "final_fit_seconds": forest_refit_seconds,
            "test_metrics": forest_test,
        },
        "seconds_total": round(time.perf_counter() - started, 3),
    }
    metrics_path = tables / "baseline_metrics.json"
    write_json(metrics_path, payload)
    write_json(config.paths["artifacts_logs"] / "baseline_run.json", payload)
    print(comparison.to_string(index=False))
    print(f"wrote {comparison_path}")
    print(f"wrote {metrics_path}")
    print(f"total_seconds {payload['seconds_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
