"""Loader, label, and preprocessing checks on tiny fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_gnn.data.load import load_elliptic
from fraud_gnn.data.preprocess import TabularPreprocessor, map_labels, prepare_tables
from fraud_gnn.data.schema import MODEL_FEATURE_COUNT, DatasetError, feature_groups, model_feature_names
from fraud_gnn.data.validate import validate_tables
from tests.helpers import write_elliptic_fixture


def test_loader_maps_headerless_features_and_labels(tmp_path: Path) -> None:
    write_elliptic_fixture(tmp_path)
    features, classes, edges = load_elliptic(tmp_path)
    assert list(features.columns[:2]) == ["tx_id", "time_step"]
    assert features["tx_id"].tolist() == [101, 102, 103, 104]
    prepared = prepare_tables(features, classes)
    assert prepared.labels.tolist() == [1, 0, -1, 0]
    assert prepared.labelled.tolist() == [True, True, False, True]
    assert prepared.feature_groups is None
    audit = validate_tables(features, classes, edges)
    assert audit["class_counts"] == {"illicit": 1, "licit": 2, "unknown": 1}
    assert audit["edges"]["n_self_loops"] == 1
    assert audit["edges"]["n_unresolved_edges"] == 0


def test_feature_groups_match_published_width() -> None:
    names = model_feature_names(MODEL_FEATURE_COUNT)
    groups = feature_groups(names)
    assert groups is not None
    assert groups["local_excluding_time_step"] == [f"f{index}" for index in range(2, 95)]
    assert groups["aggregated"][0] == "f95"
    assert groups["aggregated"][-1] == "f166"
    assert feature_groups(["f2", "f3"]) is None


def test_loader_rejects_a_header_row(tmp_path: Path) -> None:
    write_elliptic_fixture(tmp_path)
    path = tmp_path / "elliptic_txs_features.csv"
    path.write_text("txId,time_step,f2\n1,1,0.1\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="headerless"):
        load_elliptic(tmp_path)


def test_validation_rejects_unknown_class_and_bad_edges(tmp_path: Path) -> None:
    write_elliptic_fixture(tmp_path)
    classes = pd.read_csv(tmp_path / "elliptic_txs_classes.csv")
    classes.loc[0, "class"] = "maybe"
    classes.to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)
    features, labels, edges = load_elliptic(tmp_path)
    with pytest.raises(DatasetError, match="Unsupported class"):
        validate_tables(features, labels, edges)

    write_elliptic_fixture(tmp_path)
    edges = pd.read_csv(tmp_path / "elliptic_txs_edgelist.csv")
    edges.loc[0, "txId2"] = 999
    edges.to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)
    features, labels, edges = load_elliptic(tmp_path)
    with pytest.raises(DatasetError, match="endpoints"):
        validate_tables(features, labels, edges)


def test_label_mapping_uses_the_unlabelled_sentinel() -> None:
    labels, mask = map_labels(pd.Series([1, "2", "unknown"]))
    assert labels.tolist() == [1, 0, -1]
    assert mask.tolist() == [True, True, False]


def test_preprocessor_statistics_come_from_training_rows_only() -> None:
    frame = pd.DataFrame(
        {
            "keep": [0.0, 2.0, 10.0, 10.0],
            "constant": [5.0, 5.0, 9.0, 9.0],
            "missing": [0.0, 4.0, np.nan, 8.0],
        }
    )
    train = frame.iloc[:2]
    validation = frame.iloc[2:]
    preprocessor = TabularPreprocessor().fit(train, ["keep", "constant", "missing"])
    assert preprocessor.dropped_columns() == ["constant"]
    assert preprocessor.n_rows_fit_ == 2
    linear = preprocessor.transform_linear(validation)
    # Train keep values are 0 and 2: mean 1, population std 1.
    # Train missing values are 0 and 4: mean 2, population std 2. The validation
    # NaN is filled with the training median, 2.
    assert linear.shape == (2, 2)
    assert np.allclose(linear[:, 0], [9.0, 9.0])
    assert np.allclose(linear[:, 1], [0.0, 3.0])
