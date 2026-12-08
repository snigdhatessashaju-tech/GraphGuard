"""Load project configuration from YAML, with validated defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_ALLOWED_TOP_LEVEL = {"seed", "project_name", "device", "paths"}
_ALLOWED_DEVICES = {"auto", "cpu", "mps"}
_DEFAULT_PATHS = {
    "data_raw": "data/raw",
    "data_interim": "data/interim",
    "data_processed": "data/processed",
    "artifacts_models": "artifacts/models",
    "artifacts_predictions": "artifacts/predictions",
    "artifacts_logs": "artifacts/logs",
    "reports_figures": "reports/figures",
    "reports_tables": "reports/tables",
}


@dataclass(frozen=True)
class ProjectConfig:
    """Resolved project settings. Paths are absolute and rooted at the repository."""

    seed: int
    project_name: str
    device: str
    root: Path
    paths: dict[str, Path]


def find_project_root(start: Path | None = None) -> Path:
    """Walk upward until the repository root containing configs and the package is found."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "configs" / "default.yaml").is_file() and (
            candidate / "src" / "fraud_gnn"
        ).is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate the GraphGuard project root from "
        f"{current}. Expected configs/default.yaml and src/fraud_gnn/."
    )


def load_config(path: Path | None = None) -> ProjectConfig:
    """Load YAML config and merge it over the built-in defaults.

    Args:
        path: Optional config file. Defaults to ``configs/default.yaml``.

    Raises:
        FileNotFoundError: If an explicit config path does not exist.
        ValueError: If the file is not a mapping or a field is invalid.
    """
    root = find_project_root()
    config_path = path or (root / "configs" / "default.yaml")
    if path is not None and not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    loaded: dict[str, Any] = {}
    if config_path.is_file():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must be a mapping: {config_path}")
        unknown = set(raw) - _ALLOWED_TOP_LEVEL
        if unknown:
            raise ValueError(
                f"Unknown config keys in {config_path}: {sorted(unknown)}"
            )
        loaded = raw

    seed = int(loaded.get("seed", 42))
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")

    device = str(loaded.get("device", "auto")).lower()
    if device not in _ALLOWED_DEVICES:
        raise ValueError(
            f"device must be one of {sorted(_ALLOWED_DEVICES)}, got {device!r}"
        )

    path_values = dict(_DEFAULT_PATHS)
    if "paths" in loaded:
        custom = loaded["paths"]
        if not isinstance(custom, dict):
            raise ValueError("paths must be a mapping of name to relative path")
        for key, value in custom.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError(f"Invalid path entry: {key!r}: {value!r}")
            relative = Path(value)
            if relative.is_absolute():
                raise ValueError(
                    f"Path {key!r} must be relative to the project root, got {value!r}"
                )
            path_values[key] = value

    resolved = {key: (root / value).resolve() for key, value in path_values.items()}
    return ProjectConfig(
        seed=seed,
        project_name=str(loaded.get("project_name", "GraphGuard")),
        device=device,
        root=root,
        paths=resolved,
    )
