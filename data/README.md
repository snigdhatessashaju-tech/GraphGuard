# Data

Raw Elliptic files belong in `data/raw/` and must not be committed or redistributed.

## Provenance

- Dataset: Elliptic Bitcoin Transaction Dataset (Weber et al., 2019)
- Paper: https://arxiv.org/abs/1908.02591
- Publisher page and licence statement: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
- Licence stated on that page: CC BY-NC-ND 4.0
- Files fetched from the PyTorch Geometric public host used by `EllipticBitcoinDataset`: https://data.pyg.org/datasets/elliptic/
- Each file is downloaded as `{name}.zip` and extracted locally

`data/provenance.json` is written by the downloader and records the download time, byte sizes, and SHA-256 hashes. That file is the machine-readable provenance record. It is not a copy of the dataset.

```bash
PYTHONPATH=src python -m fraud_gnn.data.download
```

Expected filenames:

- `elliptic_txs_features.csv` — no header; transaction id, time step, then numeric features
- `elliptic_txs_classes.csv` — `txId`, `class` with values `1` (illicit), `2` (licit), and `unknown`
- `elliptic_txs_edgelist.csv` — directed `txId1`, `txId2`

## Feature caveat

Elliptic's dataset page (known issues updated 9 December 2026) reports that address features `f23`–`f94` include address activity through dataset construction, and forward-neighbour features `f131`–`f166` include later spending of outputs. Models that use the full published feature set, including the 2019 paper, are an upper bound on real-time detection. This project keeps that default set and excludes only the transaction id, the label, and `time_step` from model inputs. `time_step` is feature `f1` and is used only to define the chronological splits.

The remaining model columns are local features `f2`–`f94` and aggregated features `f95`–`f166`. Aggregated columns are precomputed neighbourhood summaries, not a graph neural network reading the edge list.
