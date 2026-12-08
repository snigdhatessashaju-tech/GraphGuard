"""Deterministic seeds for Python, NumPy, and PyTorch."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set process-wide random seeds.

    PyTorch's ``manual_seed`` also covers the MPS generator. CUDA seeding runs
    only when CUDA is present, which it is not on this Mac.

    Args:
        seed: Non-negative integer seed.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
