"""Choose MPS when it works, otherwise CPU.

Some PyTorch and PyG operations are unsupported on MPS. ``prepare_device``
runs a float32 tensor multiply and a tiny GraphSAGE forward pass on the
preferred device. If either check fails on MPS, it records the failure and
retries both checks on CPU.
"""

from __future__ import annotations

import platform
import sys
from typing import Any

import numpy as np
import torch


def select_device(preference: str = "auto") -> torch.device:
    """Return the requested device without running a compute check.

    Args:
        preference: ``auto``, ``cpu``, or ``mps``. ``auto`` picks MPS when
            ``torch.backends.mps.is_available()`` is true, otherwise CPU.

    Raises:
        ValueError: If ``preference`` is not recognised.
        RuntimeError: If ``mps`` was requested but is unavailable.
    """
    choice = preference.lower()
    if choice not in {"auto", "cpu", "mps"}:
        raise ValueError(
            f"device preference must be 'auto', 'cpu', or 'mps', got {preference!r}"
        )
    if choice == "cpu":
        return torch.device("cpu")
    mps_available = torch.backends.mps.is_available()
    if choice == "mps":
        if not mps_available:
            raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false")
        return torch.device("mps")
    if mps_available:
        return torch.device("mps")
    return torch.device("cpu")


def check_tensor_op(device: torch.device) -> None:
    """Run a small float32 matrix multiply on ``device``."""
    values = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=torch.float32,
        device=device,
    )
    result = (values @ values.T).sum()
    if result.shape != () or not bool(torch.isfinite(result).item()):
        raise RuntimeError(f"Tensor check failed on {device}: {result}")


def check_pyg_forward(device: torch.device) -> None:
    """Run one GraphSAGE layer on a 4-node directed cycle."""
    from torch_geometric.nn import SAGEConv

    features = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 3], [1, 2, 3, 0]],
        dtype=torch.long,
        device=device,
    )
    layer = SAGEConv(in_channels=3, out_channels=2).to(device)
    layer.eval()
    with torch.no_grad():
        output = layer(features, edge_index)
    if tuple(output.shape) != (4, 2):
        raise RuntimeError(f"Expected PyG output shape (4, 2), got {tuple(output.shape)}")
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"PyG forward produced non-finite values on {device}")


def prepare_device(preference: str = "auto") -> tuple[torch.device, str | None]:
    """Select a device and prove a tensor op plus a tiny PyG forward pass.

    Returns:
        The device that passed both checks, and a fallback note when MPS was
        skipped. The note is ``None`` when the first selected device passed.
    """
    device = select_device(preference)
    if device.type == "cpu":
        check_tensor_op(device)
        check_pyg_forward(device)
        return device, None

    try:
        check_tensor_op(device)
        check_pyg_forward(device)
    except Exception as exc:
        note = (
            "MPS was available but a smoke check failed "
            f"({type(exc).__name__}: {exc}). Using CPU. Some PyTorch operations "
            "are unsupported on MPS."
        )
        cpu = torch.device("cpu")
        check_tensor_op(cpu)
        check_pyg_forward(cpu)
        return cpu, note
    return device, None


def describe_runtime(device: torch.device) -> dict[str, Any]:
    """Collect versions and the device actually selected for compute."""
    import torch_geometric

    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "pytorch": torch.__version__,
        "pyg": torch_geometric.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
