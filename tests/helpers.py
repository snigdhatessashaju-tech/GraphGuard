"""Shared builders for tiny Elliptic-shaped fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_elliptic_fixture(directory: Path, n_features: int = 4) -> None:
    """Write a headerless feature file plus class and edge tables.

    Time steps stay inside 1–49. Feature groups are only assigned by the loader
    when ``n_features`` is the published 165, so the default fixture leaves them unresolved.
    """
    directory.mkdir(parents=True, exist_ok=True)
    tx_ids = np.array([101, 102, 103, 104], dtype=np.int64)
    time_steps = np.array([1, 2, 3, 4], dtype=np.int64)
    values = np.arange(len(tx_ids) * n_features, dtype=np.float64).reshape(len(tx_ids), n_features)
    features = pd.DataFrame(np.column_stack([tx_ids, time_steps, values]))
    features.to_csv(directory / "elliptic_txs_features.csv", header=False, index=False)
    classes = pd.DataFrame({"txId": tx_ids, "class": ["1", "2", "unknown", "2"]})
    classes.to_csv(directory / "elliptic_txs_classes.csv", index=False)
    edges = pd.DataFrame({"txId1": [101, 102, 104], "txId2": [102, 103, 104]})
    edges.to_csv(directory / "elliptic_txs_edgelist.csv", index=False)
