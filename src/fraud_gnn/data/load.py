"""Load the three Elliptic tables into canonical dataframes.

Supported layout, checked against the downloaded files:

* ``elliptic_txs_features.csv`` has no header. Column 0 is the transaction id,
  column 1 is ``time_step``, and every later column is a numeric feature.
* ``elliptic_txs_classes.csv`` has a header with transaction id and class.
* ``elliptic_txs_edgelist.csv`` has a header ``txId1,txId2`` for a directed edge.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud_gnn.data.schema import CLASS_FILE, EDGE_FILE, FEATURE_FILE, DatasetError, model_feature_names


def _require_file(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.is_file() or path.stat().st_size == 0:
        raise DatasetError(
            f"Missing {path}. Run `python -m fraud_gnn.data.download` from the "
            "repository root first. Raw Elliptic files are not stored in git."
        )
    return path


def parse_tx_ids(series: pd.Series, field_name: str) -> pd.Series:
    """Parse a column of transaction ids into int64 values."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        bad = series[numeric.isna()].head(5).tolist()
        raise DatasetError(f"{field_name} has non-numeric transaction ids, for example {bad}")
    if not np.all(np.mod(numeric.to_numpy(dtype=np.float64), 1) == 0):
        raise DatasetError(f"{field_name} transaction ids must be whole numbers")
    return numeric.astype(np.int64)


def parse_time_steps(series: pd.Series) -> pd.Series:
    """Parse time steps, which must be whole numbers. Range checks happen later."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise DatasetError("time_step contains non-numeric values")
    if not np.all(np.mod(numeric.to_numpy(dtype=np.float64), 1) == 0):
        raise DatasetError("time_step values must be whole numbers")
    return numeric.astype(np.int64)


def load_features(path: Path) -> pd.DataFrame:
    """Load the headerless features file into ``tx_id``, ``time_step``, and ``f*`` columns."""
    probe = pd.read_csv(path, header=None, nrows=3)
    if probe.shape[1] < 3:
        raise DatasetError(
            f"{path.name} has {probe.shape[1]} columns. The supported layout needs "
            "a transaction id, a time step, and at least one feature."
        )
    first = probe.iloc[0, 0]
    if not _looks_numeric(first):
        raise DatasetError(
            f"{path.name} is not the supported headerless layout. The first cell is "
            f"{first!r}. Expected a numeric transaction id, with time_step in the "
            "second column and numeric features after that. This loader does not "
            "guess column names from an unseen header."
        )
    frame = pd.read_csv(path, header=None)
    feature_names = model_feature_names(frame.shape[1] - 2)
    renamed = frame.copy()
    renamed.columns = ["tx_id", "time_step", *feature_names]
    renamed["tx_id"] = parse_tx_ids(renamed["tx_id"], path.name)
    renamed["time_step"] = parse_time_steps(renamed["time_step"])
    feature_frame = renamed.loc[:, feature_names]
    coerced = feature_frame.apply(pd.to_numeric, errors="coerce")
    bad_columns = [
        name
        for name in feature_names
        if coerced[name].isna().sum() > feature_frame[name].isna().sum()
    ]
    if bad_columns:
        raise DatasetError(
            f"{path.name} has non-numeric feature values in {bad_columns[:8]}. "
            "The supported layout is entirely numeric after the transaction id."
        )
    renamed.loc[:, feature_names] = coerced
    return renamed


def load_classes(path: Path) -> pd.DataFrame:
    """Load transaction ids and the raw class column."""
    frame = pd.read_csv(path)
    columns = {_normalise_header(column): column for column in frame.columns}
    id_column = columns.get("txid")
    class_column = columns.get("class")
    if id_column is None or class_column is None:
        raise DatasetError(
            f"{path.name} columns are {list(frame.columns)}. The supported header "
            "is a transaction id (txId) and a class column."
        )
    return pd.DataFrame(
        {
            "tx_id": parse_tx_ids(frame[id_column], path.name),
            "class_raw": frame[class_column],
        }
    )


def load_edges(path: Path) -> pd.DataFrame:
    """Load directed edges as ``source_tx_id`` and ``target_tx_id``."""
    frame = pd.read_csv(path)
    columns = {_normalise_header(column): column for column in frame.columns}
    source = columns.get("txid1")
    target = columns.get("txid2")
    if source is None or target is None:
        raise DatasetError(
            f"{path.name} columns are {list(frame.columns)}. The supported header "
            "is txId1,txId2 for a directed source to destination edge."
        )
    return pd.DataFrame(
        {
            "source_tx_id": parse_tx_ids(frame[source], f"{path.name} source"),
            "target_tx_id": parse_tx_ids(frame[target], f"{path.name} target"),
        }
    )


def load_elliptic(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return features, classes, and edges from ``raw_dir``."""
    features = load_features(_require_file(raw_dir, FEATURE_FILE))
    classes = load_classes(_require_file(raw_dir, CLASS_FILE))
    edges = load_edges(_require_file(raw_dir, EDGE_FILE))
    return features, classes, edges


def _looks_numeric(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return np.isfinite(number)


def _normalise_header(name: object) -> str:
    return str(name).strip().lower().replace("_", "")
