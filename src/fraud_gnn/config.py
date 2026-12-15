"""Load project configuration from YAML, with validated defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_ALLOWED_TOP_LEVEL = {"seed", "project_name", "device", "paths", "splits", "baseline"}
_ALLOWED_DEVICES = {"auto", "cpu", "mps"}
_ALLOWED_SPLIT_KEYS = {"dev_train", "validation", "final_train", "test"}
_DEFAULT_SPLITS = {
    "dev_train": (1, 27),
    "validation": (28, 34),
    "final_train": (1, 34),
    "test": (35, 49),
}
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
class SplitConfig:
    """Inclusive time-step bounds for the temporal protocol."""

    dev_train: tuple[int, int]
    validation: tuple[int, int]
    final_train: tuple[int, int]
    test: tuple[int, int]


@dataclass(frozen=True)
class LogisticConfig:
    """Logistic regression candidates. Validation average precision chooses ``C``."""

    c_grid: tuple[float, ...]
    max_iter: int


@dataclass(frozen=True)
class ForestConfig:
    """Random forest candidates. Validation average precision chooses depth."""

    n_estimators: int
    max_depth_grid: tuple[int, ...]
    min_samples_leaf: int
    n_jobs: int


@dataclass(frozen=True)
class BaselineConfig:
    """Tabular baseline settings. These are starting grids, not claimed optima."""

    logistic_regression: LogisticConfig
    random_forest: ForestConfig


@dataclass(frozen=True)
class ProjectConfig:
    """Resolved project settings. Paths are absolute and rooted at the repository."""

    seed: int
    project_name: str
    device: str
    root: Path
    paths: dict[str, Path]
    splits: SplitConfig
    baseline: BaselineConfig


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
        splits=_parse_splits(loaded.get("splits")),
        baseline=_parse_baseline(loaded.get("baseline")),
    )


def _parse_bounds(value: object, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [start, end] pair, got {value!r}")
    start, end = int(value[0]), int(value[1])
    if start > end:
        raise ValueError(f"{name} start must be <= end, got {start}–{end}")
    return start, end


def _parse_splits(raw: object) -> SplitConfig:
    values = dict(_DEFAULT_SPLITS)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError("splits must be a mapping of partition name to [start, end]")
        unknown = set(raw) - _ALLOWED_SPLIT_KEYS
        if unknown:
            raise ValueError(f"Unknown split keys: {sorted(unknown)}")
        for key, value in raw.items():
            values[key] = _parse_bounds(value, f"splits.{key}")
    splits = SplitConfig(
        dev_train=values["dev_train"],
        validation=values["validation"],
        final_train=values["final_train"],
        test=values["test"],
    )
    if splits.dev_train[1] + 1 != splits.validation[0]:
        raise ValueError(
            "validation must start on the time step after dev_train. "
            f"Got dev_train {splits.dev_train} and validation {splits.validation}."
        )
    if (splits.dev_train[0], splits.validation[1]) != splits.final_train:
        raise ValueError(
            "final_train must span dev_train and validation. "
            f"Got final_train {splits.final_train}."
        )
    if splits.validation[1] + 1 != splits.test[0]:
        raise ValueError(
            "test must start on the time step after validation. "
            f"Got validation {splits.validation} and test {splits.test}."
        )
    return splits


def _parse_baseline(raw: object) -> BaselineConfig:
    logistic: dict[str, object] = {"c_grid": [0.1, 1.0, 10.0], "max_iter": 1000}
    forest: dict[str, object] = {
        "max_depth_grid": [12, 24],
        "n_estimators": 100,
        "min_samples_leaf": 2,
        "n_jobs": 1,
    }
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError("baseline must be a mapping")
        unknown = set(raw) - {"logistic_regression", "random_forest"}
        if unknown:
            raise ValueError(f"Unknown baseline keys: {sorted(unknown)}")
        if "logistic_regression" in raw:
            logistic = _merge_section(logistic, raw["logistic_regression"], "logistic_regression")
        if "random_forest" in raw:
            forest = _merge_section(forest, raw["random_forest"], "random_forest")
    c_grid = tuple(float(value) for value in logistic["c_grid"])  # type: ignore[arg-type]
    if not c_grid or any(value <= 0 for value in c_grid):
        raise ValueError(f"logistic_regression.c_grid must contain positive values, got {c_grid}")
    depths = tuple(int(value) for value in forest["max_depth_grid"])  # type: ignore[arg-type]
    if not depths or any(value < 1 for value in depths):
        raise ValueError(f"random_forest.max_depth_grid must contain positive depths, got {depths}")
    return BaselineConfig(
        logistic_regression=LogisticConfig(c_grid=c_grid, max_iter=int(logistic["max_iter"])),
        random_forest=ForestConfig(
            n_estimators=int(forest["n_estimators"]),
            max_depth_grid=depths,
            min_samples_leaf=int(forest["min_samples_leaf"]),
            n_jobs=int(forest["n_jobs"]),
        ),
    )


def _merge_section(defaults: dict[str, object], raw: object, name: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise ValueError(f"baseline.{name} must be a mapping")
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown baseline.{name} keys: {sorted(unknown)}")
    merged = dict(defaults)
    merged.update(raw)
    return merged
