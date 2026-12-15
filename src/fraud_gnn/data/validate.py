"""Validate Elliptic tables and write an audit report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud_gnn.config import load_config
from fraud_gnn.data.load import load_elliptic
from fraud_gnn.data.schema import (
    ILLICIT_CODES,
    LICIT_CODES,
    MODEL_FEATURE_COUNT,
    PUBLISHER_FEATURE_CAVEAT,
    UNKNOWN_CODES,
    DatasetError,
    feature_groups,
)
from fraud_gnn.utils.io import write_json

PUBLISHED_NODE_COUNT = 203_769
PUBLISHED_EDGE_COUNT = 234_355
PUBLISHED_ILLICIT = 4_545
PUBLISHED_LICIT = 42_019
TIME_STEP_MIN = 1
TIME_STEP_MAX = 49


def normalise_class_code(value: object) -> str:
    """Map a raw class cell to ``1``, ``2``, or ``unknown``."""
    if pd.isna(value):
        raise DatasetError("Class file contains a missing label. Every transaction needs a class cell.")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip().lower()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def audit_edges(edges: pd.DataFrame, tx_ids: pd.Series) -> dict[str, int]:
    """Count endpoint coverage, self-loops, and duplicate directed edges."""
    known = set(tx_ids.tolist())
    source_ok = edges["source_tx_id"].isin(known)
    target_ok = edges["target_tx_id"].isin(known)
    self_loops = edges["source_tx_id"].eq(edges["target_tx_id"])
    duplicate_rows = int(edges.duplicated().sum())
    return {
        "n_edges": int(len(edges)),
        "n_duplicate_directed_edges": duplicate_rows,
        "n_unique_directed_edges": int(len(edges) - duplicate_rows),
        "n_self_loops": int(self_loops.sum()),
        "n_edges_missing_source": int((~source_ok).sum()),
        "n_edges_missing_target": int((~target_ok).sum()),
        "n_unresolved_edges": int((~(source_ok & target_ok)).sum()),
    }


def validate_tables(
    features: pd.DataFrame,
    classes: pd.DataFrame,
    edges: pd.DataFrame,
) -> dict[str, object]:
    """Validate ids, labels, time steps, features, and edges. Raise on hard failures."""
    if features["tx_id"].duplicated().any():
        raise DatasetError("Feature file has duplicate transaction ids.")
    if classes["tx_id"].duplicated().any():
        raise DatasetError("Class file has duplicate transaction ids.")

    feature_ids = set(features["tx_id"].tolist())
    class_ids = set(classes["tx_id"].tolist())
    if feature_ids != class_ids:
        missing = len(feature_ids - class_ids)
        extra = len(class_ids - feature_ids)
        raise DatasetError(
            f"Feature and class transaction ids differ. "
            f"Missing from classes: {missing}. Extra in classes: {extra}."
        )

    time_steps = features["time_step"]
    outside = ~time_steps.between(TIME_STEP_MIN, TIME_STEP_MAX)
    if outside.any():
        sample = time_steps[outside].head(5).tolist()
        raise DatasetError(
            f"time_step values must be integers from {TIME_STEP_MIN} to {TIME_STEP_MAX}. "
            f"Found {int(outside.sum())} outside that range, for example {sample}."
        )

    codes = classes["class_raw"].map(normalise_class_code)
    allowed = ILLICIT_CODES | LICIT_CODES | UNKNOWN_CODES
    unexpected = sorted(set(codes) - allowed)
    if unexpected:
        raise DatasetError(
            f"Unsupported class values {unexpected}. Supported values are "
            "'1' (illicit), '2' (licit), and 'unknown'."
        )

    feature_names = [column for column in features.columns if column not in {"tx_id", "time_step"}]
    feature_frame = features.loc[:, feature_names]
    if not all(np.issubdtype(dtype, np.number) for dtype in feature_frame.dtypes):
        raise DatasetError("Feature columns must be numeric.")

    missing_cells = int(feature_frame.isna().sum().sum())
    columns_with_missing = feature_frame.columns[feature_frame.isna().any()].tolist()
    constant_columns = [
        column
        for column in feature_names
        if feature_frame[column].nunique(dropna=False) <= 1
    ]
    edge_report = audit_edges(edges, features["tx_id"])
    if edge_report["n_unresolved_edges"]:
        raise DatasetError(
            "Edge list has endpoints that are not in the feature table: "
            f"{edge_report['n_edges_missing_source']} missing sources, "
            f"{edge_report['n_edges_missing_target']} missing targets."
        )

    present_steps = set(int(step) for step in time_steps.unique().tolist())
    missing_time_steps = [step for step in range(TIME_STEP_MIN, TIME_STEP_MAX + 1) if step not in present_steps]
    class_counts = {
        "illicit": int(codes.isin(ILLICIT_CODES).sum()),
        "licit": int(codes.isin(LICIT_CODES).sum()),
        "unknown": int(codes.isin(UNKNOWN_CODES).sum()),
    }
    groups = feature_groups(feature_names)
    published_comparison = {
        "nodes": {"observed": int(len(features)), "published": PUBLISHED_NODE_COUNT},
        "edges": {"observed": edge_report["n_edges"], "published": PUBLISHED_EDGE_COUNT},
        "illicit": {"observed": class_counts["illicit"], "published": PUBLISHED_ILLICIT},
        "licit": {"observed": class_counts["licit"], "published": PUBLISHED_LICIT},
        "model_features": {
            "observed": len(feature_names),
            "published_excluding_time_step": MODEL_FEATURE_COUNT,
        },
    }
    return {
        "n_nodes": int(len(features)),
        "n_feature_columns": len(feature_names),
        "feature_names_head": feature_names[:5],
        "feature_groups_resolved": groups is not None,
        "feature_group_sizes": {key: len(value) for key, value in groups.items()} if groups else None,
        "publisher_feature_caveat": PUBLISHER_FEATURE_CAVEAT if groups else None,
        "class_counts": class_counts,
        "time_step_min": int(time_steps.min()),
        "time_step_max": int(time_steps.max()),
        "n_time_steps": int(time_steps.nunique()),
        "missing_time_steps": missing_time_steps,
        "missing_feature_cells": missing_cells,
        "n_columns_with_missing": len(columns_with_missing),
        "columns_with_missing": columns_with_missing[:20],
        "n_constant_columns_full_table": len(constant_columns),
        "constant_columns_full_table_head": constant_columns[:20],
        "constant_column_note": (
            "Full-table constant columns are descriptive only. Preprocessing drops "
            "constant columns using the training rows of the current fit, not this list."
        ),
        "edges": edge_report,
        "published_comparison": published_comparison,
        "published_count_match": all(
            item["observed"] == item["published"]
            for item in (
                published_comparison["nodes"],
                published_comparison["edges"],
                published_comparison["illicit"],
                published_comparison["licit"],
            )
        )
        and len(feature_names) == MODEL_FEATURE_COUNT,
    }


def render_audit_markdown(audit: dict[str, object]) -> str:
    """Render the machine-readable audit as a short report."""
    counts = audit["class_counts"]
    edges = audit["edges"]
    lines = [
        "# Elliptic dataset audit",
        "",
        f"- Nodes: {audit['n_nodes']}",
        f"- Model feature columns, excluding time_step: {audit['n_feature_columns']}",
        f"- Feature groups resolved from the published 94 + 72 layout: {audit['feature_groups_resolved']}",
        f"- Illicit (`1`): {counts['illicit']}",
        f"- Licit (`2`): {counts['licit']}",
        f"- Unknown: {counts['unknown']}",
        f"- Time steps: {audit['time_step_min']}–{audit['time_step_max']} "
        f"({audit['n_time_steps']} distinct; missing {audit['missing_time_steps'] or 'none'})",
        f"- Missing feature cells: {audit['missing_feature_cells']}",
        f"- Columns with any missing value: {audit['n_columns_with_missing']}",
        f"- Constant columns on the full table: {audit['n_constant_columns_full_table']}",
        f"- Directed edges: {edges['n_edges']}",
        f"- Duplicate directed edges: {edges['n_duplicate_directed_edges']}",
        f"- Self-loops: {edges['n_self_loops']}",
        f"- Unresolved edge endpoints: {edges['n_unresolved_edges']}",
        f"- Published node/edge/class counts match: {audit['published_count_match']}",
        "",
        audit["constant_column_note"],
        "",
    ]
    if audit["publisher_feature_caveat"]:
        lines.extend([audit["publisher_feature_caveat"], ""])
    else:
        lines.extend(
            [
                "The downloaded feature width does not match the published 165 model "
                "columns, so local versus aggregated groups were not assigned.",
                "",
            ]
        )
    return "\n".join(lines)


def write_audit(audit: dict[str, object], report_dir: Path) -> tuple[Path, Path]:
    """Write JSON and Markdown audit files under ``report_dir``."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "dataset_audit.json"
    markdown_path = report_dir / "dataset_audit.md"
    write_json(json_path, audit)
    markdown_path.write_text(render_audit_markdown(audit), encoding="utf-8")
    return json_path, markdown_path


def main() -> int:
    """Load the raw tables, validate them, and save the audit."""
    config = load_config()
    features, classes, edges = load_elliptic(config.paths["data_raw"])
    audit = validate_tables(features, classes, edges)
    json_path, markdown_path = write_audit(audit, config.paths["reports_tables"])
    print(render_audit_markdown(audit))
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
