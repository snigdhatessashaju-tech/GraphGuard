"""Edge and cross-time summaries on a handful of nodes."""

from __future__ import annotations

import pandas as pd

from fraud_gnn.graph.graph_stats import compute_graph_statistics, cross_time_edge_counts


def test_cross_time_edges_are_counted_from_the_edge_list() -> None:
    features = pd.DataFrame({"tx_id": [1, 2, 3], "time_step": [1, 1, 2]})
    edges = pd.DataFrame({"source_tx_id": [1, 2, 1], "target_tx_id": [2, 3, 2]})
    counts = cross_time_edge_counts(features, edges)
    assert counts == {
        "n_cross_time_edges": 1,
        "n_same_time_edges": 2,
        "n_edges_missing_time": 0,
    }
    stats = compute_graph_statistics(features, edges)
    assert stats["edges"]["n_duplicate_directed_edges"] == 1
    assert stats["degrees"]["n_isolated_nodes"] == 0
    assert "0 cross-time" not in stats["message_passing_decision"]
