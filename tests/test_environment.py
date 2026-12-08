"""Stage 0 checks for configuration, seeds, and the PyG smoke forward pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fraud_gnn.config import load_config
from fraud_gnn.utils.device import check_pyg_forward, check_tensor_op, prepare_device, select_device
from fraud_gnn.utils.reproducibility import set_seed


def test_default_config_uses_relative_paths() -> None:
    config = load_config()
    assert config.seed == 42
    assert config.project_name == "GraphGuard"
    assert config.device == "auto"
    assert config.paths["data_raw"].name == "raw"
    assert config.paths["data_raw"].is_relative_to(config.root)


def test_config_rejects_absolute_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("paths:\n  data_raw: /tmp/elliptic\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        load_config(config_path)


def test_set_seed_repeats_numpy_and_torch_draws() -> None:
    set_seed(0)
    numpy_first = np.random.rand(4).copy()
    torch_first = torch.rand(4).clone()
    set_seed(0)
    numpy_second = np.random.rand(4).copy()
    torch_second = torch.rand(4).clone()
    assert np.array_equal(numpy_first, numpy_second)
    assert torch.equal(torch_first, torch_second)


def test_select_cpu_device() -> None:
    assert select_device("cpu").type == "cpu"


def test_cpu_tensor_and_pyg_smoke_checks() -> None:
    device = torch.device("cpu")
    check_tensor_op(device)
    check_pyg_forward(device)


def test_prepare_device_passes_smoke_checks() -> None:
    device, note = prepare_device("auto")
    assert device.type in {"cpu", "mps"}
    if note is not None:
        assert device.type == "cpu"
        assert "MPS" in note
    check_tensor_op(device)
    check_pyg_forward(device)
