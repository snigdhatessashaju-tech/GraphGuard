# GraphGuard
Graph Neural Networks for Bitcoin Transaction Fraud Detection using the Elliptic Dataset.

## Setup

This machine uses Python 3.14. Current PyTorch and PyTorch Geometric releases publish macOS Apple silicon wheels for that version. The blueprint names Python 3.11; 3.14 is the only interpreter installed here, and it is supported by those wheels.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
PYTHONPATH=src python -m fraud_gnn.verify_environment
python -m pytest -q
```

`requirements-lock.txt` is the exact environment snapshot. `requirements.txt` lists the direct packages without pins.
