"""Chronological Elliptic partitions.

Development train, validation, and test are disjoint. Final train is the union
of development train and validation, and it is disjoint from test. Unknown
labels remain in every time range so the masks describe nodes, not only
supervised rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_gnn.config import SplitConfig, load_config
from fraud_gnn.data.load import load_elliptic
from fraud_gnn.data.preprocess import TabularPreprocessor, feature_metadata, prepare_tables
from fraud_gnn.data.validate import validate_tables
from fraud_gnn.utils.io import write_json


@dataclass(frozen=True)
class TemporalMasks:
    """Boolean masks aligned to prepared-table row order."""

    dev_train: np.ndarray
    validation: np.ndarray
    final_train: np.ndarray
    test: np.ndarray

    def supervised(self, labelled: np.ndarray) -> dict[str, np.ndarray]:
        """Restrict each node mask to labelled illicit/licit rows."""
        return {
            "dev_train": self.dev_train & labelled,
            "validation": self.validation & labelled,
            "final_train": self.final_train & labelled,
            "test": self.test & labelled,
        }


def _in_range(time_step: np.ndarray, bounds: tuple[int, int]) -> np.ndarray:
    start, end = bounds
    return (time_step >= start) & (time_step <= end)


def build_temporal_masks(time_step: np.ndarray, splits: SplitConfig) -> TemporalMasks:
    """Build the four protocol masks and check the time-step definitions."""
    dev_train = _in_range(time_step, splits.dev_train)
    validation = _in_range(time_step, splits.validation)
    final_train = _in_range(time_step, splits.final_train)
    test = _in_range(time_step, splits.test)
    if np.any(dev_train & validation) or np.any(dev_train & test) or np.any(validation & test):
        raise ValueError("Development train, validation, and test masks overlap.")
    if np.any(final_train & test):
        raise ValueError("Final train and test masks overlap.")
    if not np.array_equal(final_train, dev_train | validation):
        raise ValueError("Final train is not the union of development train and validation.")
    if not np.all(dev_train | validation | test):
        raise ValueError("Some rows are outside development train, validation, and test.")
    _assert_bounds(time_step, dev_train, splits.dev_train, "dev_train")
    _assert_bounds(time_step, validation, splits.validation, "validation")
    _assert_bounds(time_step, final_train, splits.final_train, "final_train")
    _assert_bounds(time_step, test, splits.test, "test")
    return TemporalMasks(
        dev_train=dev_train,
        validation=validation,
        final_train=final_train,
        test=test,
    )


def _assert_bounds(
    time_step: np.ndarray,
    mask: np.ndarray,
    bounds: tuple[int, int],
    name: str,
) -> None:
    if not mask.any():
        raise ValueError(f"{name} mask is empty for bounds {bounds}.")
    observed = time_step[mask]
    if int(observed.min()) != bounds[0] or int(observed.max()) != bounds[1]:
        raise ValueError(
            f"{name} time steps span {int(observed.min())}–{int(observed.max())}, "
            f"expected {bounds[0]}–{bounds[1]}."
        )
    if np.any(observed < bounds[0]) or np.any(observed > bounds[1]):
        raise ValueError(f"{name} contains a time step outside {bounds}.")


def split_counts(labels: np.ndarray, time_step: np.ndarray, masks: TemporalMasks) -> pd.DataFrame:
    """Count illicit, licit, and unknown rows for each mask."""
    rows = []
    for name, mask in (
        ("dev_train", masks.dev_train),
        ("validation", masks.validation),
        ("final_train", masks.final_train),
        ("test", masks.test),
    ):
        subset = labels[mask]
        rows.append(
            {
                "split": name,
                "time_min": int(time_step[mask].min()),
                "time_max": int(time_step[mask].max()),
                "n_nodes": int(mask.sum()),
                "illicit": int(np.sum(subset == 1)),
                "licit": int(np.sum(subset == 0)),
                "unknown": int(np.sum(subset < 0)),
                "labelled": int(np.sum(subset >= 0)),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    """Join the raw tables, check the masks, fit the development preprocessor, and save metadata."""
    config = load_config()
    features, classes, edges = load_elliptic(config.paths["data_raw"])
    validate_tables(features, classes, edges)
    prepared = prepare_tables(features, classes)
    masks = build_temporal_masks(prepared.time_step, config.splits)
    counts = split_counts(prepared.labels, prepared.time_step, masks)
    supervised = masks.supervised(prepared.labelled)
    preprocessor = TabularPreprocessor().fit(
        prepared.features.loc[supervised["dev_train"]],
        prepared.feature_names,
    )
    if preprocessor.n_rows_fit_ != int(supervised["dev_train"].sum()):
        raise RuntimeError("Preprocessor row count does not match labelled development train.")

    tables = config.paths["reports_tables"]
    models = config.paths["artifacts_models"]
    tables.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    counts_path = tables / "split_counts.csv"
    counts.to_csv(counts_path, index=False)
    metadata = feature_metadata(prepared, preprocessor)
    metadata_path = tables / "feature_metadata.json"
    write_json(metadata_path, metadata)

    import joblib

    model_path = models / "preprocessor_dev_train.joblib"
    joblib.dump(preprocessor, model_path)
    print(counts.to_string(index=False))
    print(
        "preprocessor_fit_rows",
        preprocessor.n_rows_fit_,
        "kept_features",
        len(preprocessor.feature_names_out_ or []),
        "dropped_constant",
        len(preprocessor.dropped_columns()),
    )
    print(f"wrote {counts_path}")
    print(f"wrote {metadata_path}")
    print(f"wrote {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
