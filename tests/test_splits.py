"""Temporal mask definitions and config checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fraud_gnn.config import load_config
from fraud_gnn.data.split import build_temporal_masks, split_counts


def test_default_masks_are_disjoint_and_cover_every_row() -> None:
    config = load_config()
    time_step = np.array([1, 10, 27, 28, 30, 34, 35, 40, 49])
    masks = build_temporal_masks(time_step, config.splits)
    assert masks.dev_train.tolist() == [True, True, True, False, False, False, False, False, False]
    assert masks.validation.tolist() == [False, False, False, True, True, True, False, False, False]
    assert masks.test.tolist() == [False, False, False, False, False, False, True, True, True]
    assert not np.any(masks.dev_train & masks.validation)
    assert not np.any(masks.dev_train & masks.test)
    assert not np.any(masks.validation & masks.test)
    assert not np.any(masks.final_train & masks.test)
    assert np.array_equal(masks.final_train, masks.dev_train | masks.validation)
    labels = np.array([1, -1, 0, 1, 0, -1, 1, 0, -1])
    counts = split_counts(labels, time_step, masks).set_index("split")
    assert int(counts.loc["dev_train", "unknown"]) == 1
    assert int(counts.loc["dev_train", "illicit"]) == 1
    supervised = masks.supervised(labels >= 0)
    assert supervised["dev_train"].tolist() == [True, False, True, False, False, False, False, False, False]
    assert not np.any(supervised["test"] & (labels < 0))


def test_config_rejects_overlapping_splits(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        "splits:\n"
        "  dev_train: [1, 30]\n"
        "  validation: [28, 34]\n"
        "  final_train: [1, 34]\n"
        "  test: [35, 49]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="validation must start"):
        load_config(path)
