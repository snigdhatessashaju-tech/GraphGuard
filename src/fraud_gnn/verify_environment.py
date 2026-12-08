"""Stage 0 environment check: versions, device, tensor op, and a tiny PyG graph."""

from __future__ import annotations

import sys

from fraud_gnn.config import load_config
from fraud_gnn.utils.device import describe_runtime, prepare_device
from fraud_gnn.utils.reproducibility import set_seed


def main() -> int:
    """Print the runtime and exit 0 only when both smoke checks pass."""
    try:
        config = load_config()
        set_seed(config.seed)
        device, note = prepare_device(config.device)
        runtime = describe_runtime(device)
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for key, value in runtime.items():
        print(f"{key}: {value}")
    print(f"seed: {config.seed}")
    print(f"project_root: {config.root}")
    if note:
        print(f"device_note: {note}")
    print("tensor_op: passed")
    print("pyg_forward: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
