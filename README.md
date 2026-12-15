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

## Stages 1–4

Raw Elliptic files are downloaded into gitignored `data/raw/`. See `data/README.md` for the source, licence, and the publisher's future-feature caveat.

```bash
source .venv/bin/activate
PYTHONPATH=src python -m fraud_gnn.data.download
PYTHONPATH=src python -m fraud_gnn.data.validate
PYTHONPATH=src python -m fraud_gnn.data.split
PYTHONPATH=src python -m fraud_gnn.graph.graph_stats
PYTHONPATH=src python -m fraud_gnn.training.train_baseline
python -m pytest -q
```

`train_baseline` fits logistic regression and random forest on time steps 1–27, chooses `C`, tree depth, and the illicit-class F1 threshold on time steps 28–34, refits the chosen settings on time steps 1–34, and scores time steps 35–49 once. Test labels are not used to choose those settings. Both models run on CPU through scikit-learn.

Small summaries are written under `reports/tables/` and `reports/figures/`. Fitted models and prediction tables are written under `artifacts/`, which git ignores.

