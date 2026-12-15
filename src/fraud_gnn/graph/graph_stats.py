"""Graph summaries that do not build a layout of the full transaction graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud_gnn.config import load_config
from fraud_gnn.data.load import load_elliptic
from fraud_gnn.data.schema import PUBLISHER_FEATURE_CAVEAT
from fraud_gnn.data.validate import audit_edges, normalise_class_code
from fraud_gnn.utils.io import write_json


def cross_time_edge_counts(features: pd.DataFrame, edges: pd.DataFrame) -> dict[str, int]:
    """Count directed edges whose endpoints sit in different time steps."""
    time_step = pd.Series(features["time_step"].to_numpy(), index=features["tx_id"].to_numpy())
    source_time = edges["source_tx_id"].map(time_step)
    target_time = edges["target_tx_id"].map(time_step)
    both_known = source_time.notna() & target_time.notna()
    cross_time = both_known & source_time.ne(target_time)
    return {
        "n_cross_time_edges": int(cross_time.sum()),
        "n_same_time_edges": int((both_known & ~cross_time).sum()),
        "n_edges_missing_time": int((~both_known).sum()),
    }


def degree_summary(features: pd.DataFrame, edges: pd.DataFrame) -> dict[str, object]:
    """In/out degree on unique directed edges. A self-loop counts once in and once out."""
    unique_edges = edges.drop_duplicates()
    out_counts = unique_edges["source_tx_id"].value_counts()
    in_counts = unique_edges["target_tx_id"].value_counts()
    out_degree = features["tx_id"].map(out_counts).fillna(0).to_numpy(dtype=np.int64)
    in_degree = features["tx_id"].map(in_counts).fillna(0).to_numpy(dtype=np.int64)
    total_degree = out_degree + in_degree
    return {
        "n_isolated_nodes": int(np.sum(total_degree == 0)),
        "out_degree": _degree_stats(out_degree),
        "in_degree": _degree_stats(in_degree),
        "total_degree": _degree_stats(total_degree),
        "total_degree_values": total_degree,
    }


def _degree_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "min": int(values.min()) if len(values) else 0,
        "p50": float(np.quantile(values, 0.50)) if len(values) else 0.0,
        "p90": float(np.quantile(values, 0.90)) if len(values) else 0.0,
        "p99": float(np.quantile(values, 0.99)) if len(values) else 0.0,
        "max": int(values.max()) if len(values) else 0,
        "mean": float(values.mean()) if len(values) else 0.0,
    }


def compute_graph_statistics(features: pd.DataFrame, edges: pd.DataFrame) -> dict[str, object]:
    """Summarise nodes, edges, degrees, and whether any edge crosses a time step."""
    edges_audit = audit_edges(edges, features["tx_id"])
    cross_time = cross_time_edge_counts(features, edges)
    degrees = degree_summary(features, edges)
    total_degree = degrees.pop("total_degree_values")
    return {
        "n_nodes": int(len(features)),
        "edges": edges_audit,
        "cross_time": cross_time,
        "degrees": degrees,
        "total_degree_values": total_degree,
        "message_passing_decision": _message_passing_note(cross_time["n_cross_time_edges"]),
    }


def _message_passing_note(n_cross_time: int) -> str:
    claim = (
        "The dataset description says each time step is a connected component of "
        "transactions and that no edges connect different time steps. "
    )
    if n_cross_time == 0:
        observed = "This edge list has 0 cross-time edges, so that claim holds for the downloaded file."
    else:
        observed = (
            f"This edge list has {n_cross_time} cross-time edges, so the claim does not "
            "hold for the downloaded file."
        )
    decision = (
        " Tabular baselines do not use edges. When a graph model is added, the stored "
        "direction will be preserved and any symmetrised message-passing graph will be "
        "labelled as a separate choice. Edges are not deduplicated here; duplicate and "
        "self-loop counts are reported instead."
    )
    return claim + observed + decision


def render_graph_markdown(stats: dict[str, object], class_counts: dict[str, int]) -> str:
    """Human-readable graph inspection report."""
    edges = stats["edges"]
    cross_time = stats["cross_time"]
    degrees = stats["degrees"]
    lines = [
        "# Graph inspection",
        "",
        f"- Nodes: {stats['n_nodes']}",
        f"- Illicit: {class_counts['illicit']}",
        f"- Licit: {class_counts['licit']}",
        f"- Unknown: {class_counts['unknown']}",
        f"- Directed edges: {edges['n_edges']}",
        f"- Unique directed edges: {edges['n_unique_directed_edges']}",
        f"- Duplicate directed edges: {edges['n_duplicate_directed_edges']}",
        f"- Self-loops: {edges['n_self_loops']}",
        f"- Unresolved endpoints: {edges['n_unresolved_edges']}",
        f"- Same-time edges: {cross_time['n_same_time_edges']}",
        f"- Cross-time edges: {cross_time['n_cross_time_edges']}",
        f"- Isolated nodes (in-degree + out-degree = 0 on unique edges): {degrees['n_isolated_nodes']}",
        f"- Total-degree p50 / p90 / p99 / max: "
        f"{degrees['total_degree']['p50']} / {degrees['total_degree']['p90']} / "
        f"{degrees['total_degree']['p99']} / {degrees['total_degree']['max']}",
        "",
        str(stats["message_passing_decision"]),
        "",
        "The full graph is not drawn. A single layout of about 200,000 nodes would not be readable.",
        "",
        PUBLISHER_FEATURE_CAVEAT,
        "",
    ]
    return "\n".join(lines)


def class_counts_from_raw(classes: pd.DataFrame) -> dict[str, int]:
    """Count raw class codes after the same normalisation used by validation."""
    codes = classes["class_raw"].map(normalise_class_code)
    return {
        "illicit": int(codes.eq("1").sum()),
        "licit": int(codes.eq("2").sum()),
        "unknown": int(codes.eq("unknown").sum()),
    }


def save_graph_plots(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    total_degree: np.ndarray,
    figure_dir: Path,
) -> list[Path]:
    """Save class, time-step, and degree plots. The full graph is not rendered."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    aligned = classes.set_index("tx_id").loc[features["tx_id"].to_numpy()]
    codes = aligned["class_raw"].map(normalise_class_code).reset_index(drop=True)
    label_names = codes.map({"1": "illicit", "2": "licit", "unknown": "unknown"})
    order = ["licit", "unknown", "illicit"]
    counts = label_names.value_counts().reindex(order).fillna(0)

    class_path = figure_dir / "class_distribution.png"
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(order, counts.to_numpy(), color=["#4C78A8", "#B0B0B0", "#E45756"])
    axis.set_ylabel("Transactions")
    axis.set_title("Class distribution")
    figure.tight_layout()
    figure.savefig(class_path, dpi=120)
    plt.close(figure)

    labelled = np.where(codes.eq("unknown").to_numpy(), "unknown", "labelled")
    time_frame = pd.DataFrame({"time_step": features["time_step"].to_numpy(), "group": labelled})
    pivot = (
        time_frame.groupby(["time_step", "group"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["labelled", "unknown"], fill_value=0)
        .sort_index()
    )
    time_path = figure_dir / "labels_by_time_step.png"
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.bar(pivot.index, pivot["labelled"], label="labelled", color="#4C78A8")
    axis.bar(
        pivot.index,
        pivot["unknown"],
        bottom=pivot["labelled"],
        label="unknown",
        color="#B0B0B0",
    )
    axis.set_xlabel("Time step")
    axis.set_ylabel("Transactions")
    axis.set_title("Labelled and unknown transactions by time step")
    axis.legend()
    figure.tight_layout()
    figure.savefig(time_path, dpi=120)
    plt.close(figure)

    degree_path = figure_dir / "degree_distribution.png"
    figure, axis = plt.subplots(figsize=(6, 4))
    positive = total_degree[total_degree > 0]
    if len(positive) == 0:
        axis.text(0.5, 0.5, "No positive degrees", ha="center", va="center")
    else:
        upper = max(int(positive.max()), 1)
        bins = np.geomspace(1, upper + 1, num=min(30, upper + 1))
        axis.hist(positive, bins=bins, color="#4C78A8")
        axis.set_xscale("log")
    axis.set_xlabel("In-degree + out-degree")
    axis.set_ylabel("Transactions")
    axis.set_title("Degree distribution (isolated nodes omitted from bars)")
    figure.tight_layout()
    figure.savefig(degree_path, dpi=120)
    plt.close(figure)
    return [class_path, time_path, degree_path]


def main() -> int:
    """Compute graph statistics, save plots, and write the inspection report."""
    config = load_config()
    features, classes, edges = load_elliptic(config.paths["data_raw"])
    stats = compute_graph_statistics(features, edges)
    total_degree = stats.pop("total_degree_values")
    counts = class_counts_from_raw(classes)
    figures = save_graph_plots(features, classes, total_degree, config.paths["reports_figures"])
    payload = {key: value for key, value in stats.items()}
    tables = config.paths["reports_tables"]
    json_path = tables / "graph_statistics.json"
    markdown_path = tables / "graph_statistics.md"
    write_json(json_path, payload)
    markdown_path.write_text(render_graph_markdown(payload, counts), encoding="utf-8")
    print(render_graph_markdown(payload, counts))
    for path in figures:
        print(f"wrote {path}")
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
