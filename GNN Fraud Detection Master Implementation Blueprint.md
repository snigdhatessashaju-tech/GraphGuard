# GRAPH NEURAL NETWORKS FOR FRAUD DETECTION
**Complete Master Implementation Blueprint**  
*A research-oriented, reproducible machine-learning project*

* **Environment:** macOS | **IDE:** Cursor | **Language:** Python
* **Dataset:** Elliptic Bitcoin Transaction Dataset
* **Version:** 1.0 | **Prepared:** 8 December 2026

---

## How to use this document
This document is the single source of truth for implementing the project. Cursor must read it before making changes and follow its stages in order. Do not ask Cursor to implement the entire project in one pass.

The project is intentionally divided into gated milestones. Cursor may implement only the current stage, run its checks, report the results, and stop. The user reviews the evidence and explicitly authorizes the next stage.

> **Important:** Cursor cannot independently verify visual outputs, environment-specific behaviour, dataset licensing, or scientific validity merely by generating code. The user must run the stated commands and inspect the results.

### Operating rules for Cursor
* At the beginning of every work session, read this complete document and the current project files.
* Before editing, inspect the repository and report the current stage, existing files, and any mismatch with this specification.
* Implement only the current stage. Do not skip ahead, create later-stage modules prematurely, or rewrite unrelated working files.
* Do not invent dataset columns, labels, paths, metrics, results, or successful test outcomes.
* Prefer small, modular Python files with type hints, docstrings, clear error messages, and deterministic random seeds.
* Never commit raw dataset files, credentials, private information, model binaries, or large generated artefacts unless explicitly instructed.
* After implementation, run the stage's tests and commands. If something cannot be run, state exactly why; do not claim it passed.
* At the end of each stage, provide: files created/changed, commands run, actual outputs, tests passed/failed, known issues, and the exact next stage. Then **STOP**.
* Do not change the agreed dataset, target definition, split protocol, or model scope without explaining the reason and obtaining user approval.
* Keep all results honest. Never fabricate a result to make the GNN appear better than a baseline.

---

## 1. Project definition

### 1.1 Problem statement
Financial transactions are often analysed as individual tabular records. This can miss suspicious patterns that emerge from relationships between transactions. This project represents Bitcoin transactions as graph nodes and directed transaction-flow relationships as edges, then investigates whether a Graph Neural Network (GNN) can improve illicit-transaction detection compared with conventional tabular machine-learning models.

### 1.2 Research question
Does adding graph-neighbourhood information improve the detection of illicit Bitcoin transactions compared with conventional tabular machine learning when all models are evaluated under the same time-aware protocol?

### 1.3 Objectives
1. Load, inspect, document, and validate a public labelled transaction graph dataset.
2. Build reproducible preprocessing and leakage-aware train/validation/test partitions.
3. Train Logistic Regression and Random Forest tabular baselines.
4. Construct a graph representation and train at least one GNN: GraphSAGE as the primary model; GCN may be added as a secondary comparison if time and compute permit.
5. Evaluate class-imbalance-aware metrics, especially illicit-class precision, recall, F1 and PR-AUC.
6. Run at least two meaningful experiments: graph-feature ablation and label-scarcity analysis; threshold analysis is also required.
7. Analyse false positives, false negatives, temporal performance changes, and limitations.
8. Provide a Streamlit research dashboard showing saved model outputs and illustrative graph neighbourhoods.
9. Produce a reproducible GitHub repository and technical report.

### 1.4 Scope and non-goals

| In scope | Out of scope |
| :--- | :--- |
| Offline research prototype for illicit-transaction classification. | A production banking or law-enforcement fraud system. |
| One public dataset: Elliptic Bitcoin Transaction Dataset. | Collecting private financial records or identifying real people. |
| Two tabular baselines and one primary GNN. | Implementing many GNN architectures before core experiments work. |
| Reproducible evaluation, analysis, and a lightweight dashboard. | Real-time blockchain monitoring or automated enforcement decisions. |

> The dataset labels are research labels, not proof that a person committed a crime. Dashboard language must say `'model-estimated risk'` or `'predicted class'`, never `'confirmed criminal'`.

---

## 2. Dataset and task specification

### 2.1 Selected dataset
Use the **Elliptic Bitcoin Transaction Dataset** introduced by Weber et al. (2019). The original benchmark contains approximately 203,769 transaction nodes, 234,355 directed edges, 49 time steps, and 166 node features (including the time-step field as represented in common descriptions). Labels are `illicit`, `licit`, or `unknown`. The commonly reported labelled subset contains 4,545 illicit and 42,019 licit transactions; the remainder are unlabelled.

The project must use the original dataset documentation and cite the original paper. Obtain the files from an authoritative/public distribution and record the exact source URL, download date, and any access or licence conditions in `data/README.md`. Do not redistribute the raw dataset in GitHub.

### 2.2 Expected source files

| File | Expected contents | Required validation |
| :--- | :--- | :--- |
| `elliptic_txs_features.csv` | Transaction ID, time step, and anonymised feature columns. | Unique transaction IDs; numeric features; valid time-step values; missing-value report. |
| `elliptic_txs_classes.csv` | Transaction ID and class label (commonly `1`, `2`, `unknown`). | One label row per transaction where expected; class mapping documented. |
| `elliptic_txs_edgelist.csv` | Source and destination transaction IDs for directed edges. | Both endpoints must be resolvable; duplicate and self-loop counts reported. |

Do not assume that column names or header rows are identical across mirrors. Inspect the actual downloaded files first. Write a schema adapter that validates the observed layout and fails with a useful error if it does not match the supported format.

### 2.3 Prediction target
* **Primary task:** binary node classification on labelled transactions. Map `illicit` to positive class `1` and `licit` to negative class `0`. `unknown` labels must remain unlabelled: they may be retained as graph context for message passing where the chosen protocol allows it, but must never be included in supervised loss, validation metrics, test metrics, or threshold selection.
* The project must preserve a mapping from original transaction ID to internal contiguous node index and back. Never treat a transaction ID as a numeric predictive feature.

### 2.4 Feature policy
* Use observed numeric transaction features as model inputs after explicitly excluding transaction ID, target label, and `time_step` from the default predictive feature matrix.
* Keep `time_step` as metadata for chronological splitting and per-period analysis, not as a default predictive feature. A separately labelled experiment may test its inclusion only if justified.
* Document that the dataset includes anonymised aggregated neighbourhood features. These are precomputed dataset features; they are not equivalent to raw local-only features. Do not claim that all features are purely local.
* Where feature positions are documented reliably, distinguish local and aggregated feature groups for an ablation. If the downloaded schema does not support a defensible mapping, do not guess; perform an alternative clearly documented ablation.
* Fit imputers, scalers, encoders, and any feature-selection logic on training data only. Apply the fitted transforms to validation and test data.
* Report missingness, constant columns, duplicate IDs, feature dtypes, and any dropped columns.

---

## 3. Evaluation protocol and leakage prevention

### 3.1 Primary chronological protocol
Use the commonly reported Elliptic temporal benchmark boundary: time steps `1–34` are the historical training period and time steps `35–49` are the held-out future test period. For development and model selection, carve a chronological validation period from within the historical training window:

| Partition | Time steps | Purpose |
| :--- | :--- | :--- |
| **Development train** | `1–27` | Fit candidate models and preprocessing. |
| **Validation** | `28–34` | Select hyperparameters, compare candidate configurations, and choose a decision threshold. |
| **Final train** | `1–34` | After design choices are frozen, refit the selected model on all labelled historical training data. |
| **Final test** | `35–49` | One final evaluation only; do not use it to select features, hyperparameters, epochs, or thresholds. |

This is a project-specific validation carve-out layered on top of the canonical train/test boundary. Record the exact number of labelled illicit, licit, and unknown nodes in each partition after loading the actual data. If a period has insufficient labels for a stable validation metric, document the issue and propose a time-aware alternative; do not silently switch to a random split.

### 3.2 Graph evaluation semantics
The Elliptic benchmark is a temporal graph. The project must explicitly state whether the GNN experiment is **transductive** (the graph structure/features of future-period nodes are present during message passing, but their labels are hidden) or **inductive** (future nodes are withheld from the graph until inference). For the first implementation, use a clearly documented benchmark-compatible transductive setup only if the dataset's time-step structure and edge semantics support it. Add an inductive variant only as a separate experiment.

The original dataset is described as having no edges connecting different time steps in some benchmark analyses. Verify this against the actual edge list. Report the number of cross-time edges. Do not assume this property without checking.

### 3.3 Mandatory leakage safeguards
* Never use target labels as node features, graph edge attributes, or preprocessing inputs.
* Never use future labels, post-investigation fields, or test-period outcomes to train or tune a model.
* Do not randomly split individual rows for the primary result.
* Do not fit scalers or imputers on validation/test data.
* Do not calculate class weights from validation or test labels; calculate them from the relevant training labels only.
* Do not choose the classification threshold using test labels.
* Keep unknown labels out of loss and evaluation.
* Document whether graph structure from the test period is visible during inference; describe the experiment accurately.
* Run automated checks that train, validation, and test masks are disjoint and match their time-step definitions.

---

## 4. Technology stack and macOS setup

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11 or compatible supported version | Main implementation language. |
| **Environment** | `venv` + `pip` | Isolated dependencies. |
| **Data** | `pandas`, `NumPy` | Loading, cleaning, feature preparation. |
| **Visualisation** | `Matplotlib`, `Seaborn` | EDA and model evaluation plots. |
| **Traditional ML** | `scikit-learn` | Logistic Regression, Random Forest, preprocessing and metrics. |
| **Deep learning** | `PyTorch` | Neural network training. |
| **Graph learning** | `PyTorch Geometric` | Graph data structures and GNN layers. |
| **Graph inspection** | `NetworkX` (optional) | Small subgraph inspection and graph statistics. |
| **Dashboard** | `Streamlit` | Research demonstration. |
| **Testing** | `pytest` | Unit and integration tests. |
| **Version control** | `Git` + `GitHub` | Reproducibility and source control. |

### 4.1 macOS hardware considerations
First identify whether the Mac has Apple silicon (M-series) or Intel, and record the macOS version, Python version, and available memory. PyTorch's MPS acceleration applies to supported Apple-silicon Macs and compatible macOS/PyTorch combinations. Do not assume MPS is available. The code must automatically select `mps` when available and otherwise use `cpu`.

Use `float32` tensors for MPS compatibility. Some PyTorch operations may not be supported on MPS; the implementation must have a documented CPU fallback. For reproducibility, record the selected device and package versions in each experiment.

### 4.2 Initial setup commands
```bash
# In Terminal, create/open the project directory
mkdir -p gnn-fraud-detection
cd gnn-fraud-detection
 
# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate
 
# Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel
 
# Install core packages
python -m pip install numpy pandas matplotlib seaborn scikit-learn
python -m pip install torch
python -m pip install torch_geometric
python -m pip install streamlit pytest networkx joblib
 
# Save the resolved environment after installation
python -m pip freeze > requirements-lock.txt
```

Cursor must not blindly paste this full installation sequence before checking the Mac architecture, Python version, and current official PyTorch/PyG installation guidance. Keep `requirements.txt` readable and `requirements-lock.txt` as the exact environment snapshot. Do not install optional PyG extension packages unless a required feature actually needs them.

### 4.3 Environment verification
```bash
python - <<'PY'
import platform, sys
import numpy, pandas, sklearn, torch
import torch_geometric
 
print("Python:", sys.version)
print("Platform:", platform.platform())
print("Machine:", platform.machine())
print("PyTorch:", torch.__version__)
print("PyG:", torch_geometric.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
print("CUDA available:", torch.cuda.is_available())
PY
```

**Expected result:** all imports succeed and versions print. MPS may be `False` on Intel Macs or unsupported configurations; CPU execution is acceptable. Do not mark setup complete until a small tensor operation and a tiny PyG graph forward pass both work on the selected device.

---

## 5. Repository structure

```text
gnn-fraud-detection/
├── README.md
├── MASTER_IMPLEMENTATION_BLUEPRINT.docx
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── configs/
│   ├── default.yaml
│   └── experiments.yaml
├── data/
│   ├── README.md
│   ├── raw/                  # downloaded source files; never commit
│   ├── interim/              # intermediate processed files; normally ignored
│   └── processed/            # reproducible processed data; normally ignored
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   └── 02_error_analysis.ipynb
├── src/
│   └── fraud_gnn/
│       ├── __init__.py
│       ├── config.py
│       ├── utils/
│       │   ├── reproducibility.py
│       │   └── device.py
│       ├── data/
│       │   ├── download.py
│       │   ├── load.py
│       │   ├── validate.py
│       │   ├── preprocess.py
│       │   └── split.py
│       ├── graph/
│       │   ├── build_graph.py
│       │   └── graph_stats.py
│       ├── models/
│       │   ├── baseline.py
│       │   └── gnn.py
│       ├── training/
│       │   ├── train_baseline.py
│       │   ├── train_gnn.py
│       │   └── early_stopping.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   ├── plots.py
│       │   ├── thresholds.py
│       │   └── error_analysis.py
│       └── experiments/
│           ├── ablation.py
│           └── label_scarcity.py
├── app/
│   ├── streamlit_app.py
│   └── components/
├── tests/
│   ├── test_data.py
│   ├── test_splits.py
│   ├── test_graph.py
│   ├── test_metrics.py
│   └── test_models.py
├── artifacts/
│   ├── models/                # ignored by Git
│   ├── predictions/           # ignored by Git
│   └── logs/                  # selected small summaries may be committed
└── reports/
    ├── figures/
    ├── tables/
    └── final_report.md
```

Use a `src`-layout package and run modules from the repository root with `python -m ...`. Keep notebooks for exploration only; core pipeline logic must live in importable Python modules.

---

## 6. Module-by-module implementation requirements

* **Configuration and utilities**
  * **Files:** `src/fraud_gnn/config.py`; `utils/reproducibility.py`; `utils/device.py`
  * **Requirements:** Load configuration from YAML with validated defaults. Set Python, NumPy and PyTorch seeds. Select `mps` if available, else `cpu`. Log versions, seed and device. Keep paths relative to project root; avoid hard-coded machine-specific absolute paths.
* **Data acquisition and loading**
  * **Files:** `data/download.py`; `data/load.py`
  * **Requirements:** Provide documented download instructions or a downloader for a stable public source. Never silently download from an unknown mirror. Load the three CSV files, support the verified header layout, and return features, labels, and edge list as separate dataframes.
* **Data validation**
  * **Files:** `data/validate.py`
  * **Requirements:** Validate required files/columns, IDs, duplicates, missing values, class values, time-step range, numeric feature columns, edge endpoint coverage, self-loops and duplicate edges. Save a machine-readable audit summary and human-readable report.
* **Preprocessing**
  * **Files:** `data/preprocess.py`
  * **Requirements:** Join features and labels by transaction ID with explicit join validation. Create binary labels for illicit/licit and a labelled mask. Preserve unknown as unlabelled. Exclude ID, class and `time_step` from default model features. Fit transformations on train only. Save fitted preprocessing objects and feature metadata.
* **Temporal splitting**
  * **Files:** `data/split.py`
  * **Requirements:** Create development-train, validation, final-train and test masks using `time_step` boundaries `1–27`, `28–34`, `1–34` and `35–49` respectively. Assert disjointness and verify labels. Export counts per class and period.
* **Graph construction**
  * **Files:** `graph/build_graph.py`
  * **Requirements:** Map transaction IDs to contiguous node indices. Convert source/destination edge IDs to index pairs. Preserve directedness as found in source data; document whether the model uses directed edges or a symmetrised message-passing graph. Do not duplicate edges accidentally. Attach `x`, `y`, masks, `time_step` and original IDs to a PyG `Data` object.
* **Graph statistics**
  * **Files:** `graph/graph_stats.py`
  * **Requirements:** Report node count, edge count, labelled/unlabelled counts, class counts, degree distribution, isolated nodes, self-loops, duplicate edges and cross-time edges. Generate graph and class-distribution plots. Avoid rendering the full graph as one unreadable hairball.
* **Tabular baselines**
  * **Files:** `models/baseline.py`; `training/train_baseline.py`
  * **Requirements:** Implement Logistic Regression and Random Forest. Use the same feature definition and temporal masks as the GNN. Use class weighting based only on training labels. Save validation probabilities, final test probabilities, fitted model and configuration. Tune only on validation.
* **GNN model**
  * **Files:** `models/gnn.py`
  * **Requirements:** Implement a two-layer GraphSAGE classifier as the primary GNN. Use input feature dimension, hidden dimension, dropout and two-class output. Use cross-entropy with training-derived class weights. Return logits, not softmax probabilities, from `forward()`. Include a small unit-test graph.
* **GNN training**
  * **Files:** `training/train_gnn.py`; `training/early_stopping.py`
  * **Requirements:** Train only on development-train labelled nodes; compute validation loss/metrics on validation labelled nodes. Use early stopping based on a predeclared validation metric or loss. Save best checkpoint and training history. Refit selected configuration on final-train only after model selection is frozen.
* **Evaluation**
  * **Files:** `evaluation/metrics.py`; `plots.py`; `thresholds.py`
  * **Requirements:** Calculate illicit-class precision, recall, F1, PR-AUC (average precision), ROC-AUC, confusion matrix and classification report. Include threshold selection on validation only and a threshold-free PR curve. Handle undefined metrics safely and report positive-class prevalence.
* **Experiments**
  * **Files:** `experiments/ablation.py`; `label_scarcity.py`
  * **Requirements:** Run controlled experiments with fixed seeds and comparable splits. Ablation compares available feature groups or graph message passing against a feature-only model. Label-scarcity experiment uses multiple labelled fractions from training data only, while preserving validation/test protocol.
* **Error analysis**
  * **Files:** `evaluation/error_analysis.py`
  * **Requirements:** Save false-positive and false-negative IDs, scores, time steps and available feature summaries. Analyse error counts by time step and class prevalence. Never infer real-world identity or guilt.
* **Dashboard**
  * **Files:** `app/streamlit_app.py`
  * **Requirements:** Read saved metrics and predictions; do not retrain models on every page load. Show project overview, dataset statistics, model comparison, confusion matrices, PR curves, per-time-step metrics, threshold controls for exploratory display, and a small illustrative neighbourhood for selected transaction IDs.
* **Documentation and report**
  * **Files:** `README.md`; `reports/final_report.md`
  * **Requirements:** Document research question, dataset provenance/citation, setup, exact split, feature policy, graph semantics, model configuration, results, experiments, limitations, reproducibility, and instructions to run the dashboard.

---

## 7. Model and experiment design

### 7.1 Baseline models
Logistic Regression is the linear reference model. Random Forest is the non-linear tabular baseline. Standardisation is required for Logistic Regression and should be fitted only on training data; Random Forest does not require scaling, but must use the same non-leaking feature columns. Use `class_weight='balanced'` or an explicitly computed training-only class weight, and record the choice.

### 7.2 Primary GNN: GraphSAGE
Use a two-layer GraphSAGE model. Layer 1 aggregates information from each node's neighbourhood and produces hidden embeddings; apply ReLU and dropout. Layer 2 produces two logits for licit/illicit classification. Begin with a modest hidden size (for example, `64`), dropout around `0.3`, Adam optimiser, and a conservative learning rate (for example, `0.01`). These are starting hyperparameters, not guaranteed optimal values. Select final settings using validation only.

Because GraphSAGE is inductive in its design, the report must still explain whether this specific experiment is transductive or inductive based on which nodes and edges are visible during training and inference. Model architecture alone does not make the evaluation inductive.

### 7.3 Class imbalance
Illicit transactions are the minority class. Accuracy must never be the headline metric. Calculate class weights from the current training labels only. Compare precision and recall: high recall may produce many false alerts, while high precision may miss illicit cases. Report the chosen operating threshold and its validation rationale.

### 7.4 Required experiments

| Experiment | Method | Question answered |
| :--- | :--- | :--- |
| **Baseline comparison** | Logistic Regression vs Random Forest vs GraphSAGE on the same temporal protocol. | Does the GNN improve on tabular models? |
| **Graph contribution / ablation** | Compare feature-only model with GNN using the same node features; optionally compare local-only vs aggregated feature groups if reliably mapped. | Is any gain due to graph message passing or feature content? |
| **Label scarcity** | Train with reproducible fractions (e.g. 25%, 50%, 75%, 100%) of labelled development-train nodes; preserve validation/test. | How sensitive is the model to fewer labelled examples? |
| **Threshold analysis** | Evaluate validation-selected thresholds and plot precision-recall trade-offs; freeze threshold before test. | What is the alert trade-off? |
| **Temporal error analysis** | Report metrics by test time step or sensible time-step groups. | Does performance degrade over time or under distribution shift? |

At minimum, complete baseline comparison, one ablation, and label-scarcity analysis. Threshold and temporal analyses are also expected in the final report. If compute or time is limited, reduce repeated seeds before removing required scientific controls.

---

## 8. Metrics and output artefacts

| Metric / output | Definition / purpose | Requirement |
| :--- | :--- | :--- |
| **Precision (illicit class)** | Of transactions flagged illicit, fraction actually labelled illicit. | Report at selected threshold. |
| **Recall (illicit class)** | Of labelled illicit transactions, fraction detected. | Report at selected threshold. |
| **F1 (illicit class)** | Harmonic mean of precision and recall. | Report at selected threshold. |
| **PR-AUC / Average Precision** | Summarises precision-recall performance for minority positive class. | Primary threshold-free metric. |
| **ROC-AUC** | Ranking quality across thresholds. | Secondary metric; interpret with imbalance. |
| **Confusion matrix** | TP, FP, TN, FN. | Show counts, not only normalised values. |
| **Per-time-step metrics** | Performance over time. | Report where enough labelled samples exist. |

Every saved experiment must include model name, configuration, seed, split definition, feature set, threshold, metrics, runtime, device, and timestamp. Save prediction tables with original transaction ID, true label where available, predicted probability, predicted class, and `time_step`. Do not include unknown-label rows in test metrics.

---

## 9. Dashboard specification
Build the dashboard only after the core pipeline and saved results are stable. It is a presentation layer, not the source of truth for training.

* **Overview:** project purpose, dataset description, warning that this is a research prototype.
* **Dataset:** nodes, edges, labelled/unlabelled counts, illicit/licit distribution, time-step distribution.
* **Model comparison:** table comparing Logistic Regression, Random Forest and GraphSAGE.
* **Evaluation:** PR curve, confusion matrix, precision/recall/F1 and threshold explanation.
* **Temporal analysis:** metrics and class distribution by time step where sample sizes support it.
* **Transaction explorer:** choose a transaction ID from saved predictions and show predicted risk, prediction score, true label only if the evaluation context permits, and a small neighbourhood subgraph.
* **Explainability:** show available model/feature evidence carefully; do not claim causal explanations.
* **Limitations:** labels are incomplete, dataset is historical, anonymised features limit interpretation, and predictions are not proof of wrongdoing.

Do not add a free-form arbitrary transaction predictor unless a valid inference pipeline can accept the same feature schema and graph context. Do not invent node features for a transaction that is not in the dataset.

---

## 10. Implementation milestones and verification gates

* **Stage 0 — Repository and environment**
  * *Implementation:* Create the repository structure, virtual environment, dependencies, `.gitignore`, configuration and device utility.
  * *Gate:* Imports pass; PyTorch tensor operation passes; PyG tiny graph forward pass passes; device is logged; no raw data committed.
* **Stage 1 — Dataset acquisition and audit**
  * *Implementation:* Obtain the three source files, record provenance, inspect schemas and create validation report.
  * *Gate:* All files load; IDs/labels/time steps/edges are validated; class counts and missingness report saved; no schema assumptions remain unresolved.
* **Stage 2 — Preprocessing and splits**
  * *Implementation:* Join data, create feature matrix, binary labels and chronological masks.
  * *Gate:* No duplicate node IDs; unknown labels excluded from loss/metrics; masks are disjoint; counts match time-step definitions; transforms fit on train only.
* **Stage 3 — EDA and graph inspection**
  * *Implementation:* Create class/time plots and graph statistics.
  * *Gate:* Plots saved; node/edge counts and cross-time edges reported; graph construction decisions documented.
* **Stage 4 — Tabular baselines**
  * *Implementation:* Train Logistic Regression and Random Forest with validation and final-test workflows.
  * *Gate:* Both models train; validation metrics and saved predictions exist; preprocessing has no leakage; final test is not used for tuning.
* **Stage 5 — Graph construction**
  * *Implementation:* Create PyG `Data` object and graph tests.
  * *Gate:* Node mapping is reversible; edge indices are in range; labels/masks align with nodes; tiny batch and graph assertions pass.
* **Stage 6 — GNN implementation**
  * *Implementation:* Implement GraphSAGE and training loop.
  * *Gate:* Forward pass shape is correct; loss decreases on a tiny synthetic graph; training/validation masks are applied correctly; checkpoint saves and reloads.
* **Stage 7 — Final evaluation**
  * *Implementation:* Run selected final models and compare results.
  * *Gate:* All required metrics, plots, predictions and model comparison table are saved; thresholds selected without test data.
* **Stage 8 — Research experiments**
  * *Implementation:* Run ablation, label scarcity, threshold and temporal analysis.
  * *Gate:* Experiment configurations and outputs are reproducible; comparisons use compatible splits and seeds; findings are honestly interpreted.
* **Stage 9 — Error analysis**
  * *Implementation:* Inspect false positives, false negatives and time-step performance.
  * *Gate:* Error tables and plots saved; limitations and failure patterns documented.
* **Stage 10 — Streamlit dashboard**
  * *Implementation:* Implement dashboard from saved artefacts.
  * *Gate:* App launches; all pages load; charts match saved metrics; no model retraining on page refresh; research-prototype warning visible.
* **Stage 11 — Final report and repository**
  * *Implementation:* Complete README, report, citations, requirements and GitHub hygiene.
  * *Gate:* Fresh environment setup instructions work; tests pass; no raw data or secrets committed; report matches actual outputs.

---

## 11. Testing requirements

### 11.1 Unit tests
* Data loader returns expected columns and types for a small fixture.
* Label mapping maps `illicit` to `1`, `licit` to `0`, and `unknown` to an unlabelled sentinel/mask.
* Transaction ID to node-index mapping is one-to-one and reversible.
* Every edge endpoint maps to a valid node index.
* Temporal masks match their exact time-step ranges and are disjoint.
* Preprocessing is fitted only on training rows.
* Metric functions correctly handle all-negative predictions and undefined precision/recall cases.
* Baseline and GNN forward passes produce two-class scores with expected shapes.
* Saved checkpoints and prediction files can be reloaded.

### 11.2 Integration checks
```bash
# From the repository root, with the virtual environment active
python -m pytest -q
python -m fraud_gnn.data.validate
python -m fraud_gnn.graph.graph_stats
```

The exact module commands may be adjusted as the implementation is built, but they must be documented in `README.md` and remain consistent with the package structure. Cursor must not claim these commands exist before creating them.

---

## 12. Git and data management

### 12.1 `.gitignore` requirements
```gitignore
.venv/
__pycache__/
.pytest_cache/
.DS_Store
.env
*.pyc
data/raw/
data/interim/
data/processed/
artifacts/models/
artifacts/predictions/
artifacts/logs/
.ipynb_checkpoints/
```

Commit source code, tests, configs, README, report text, and small figures/tables that are appropriate to share. Do not commit raw dataset files, virtual environments, API keys, credentials, or large model checkpoints.

### 12.2 Suggested commit pattern
```bash
git status
git add src tests configs README.md requirements.txt .gitignore
git commit -m "Implement dataset validation and preprocessing"
git push
```

Use small commits after each verified milestone. Do not commit broken or unverified code merely to mark a stage complete.

---

## 13. Final deliverables checklist
* [ ] Clean GitHub repository with setup instructions and reproducible configuration.
* [ ] Dataset provenance and citation instructions; raw dataset excluded.
* [ ] Dataset audit and EDA outputs.
* [ ] Leakage-aware temporal split implementation and tests.
* [ ] Logistic Regression and Random Forest baseline training/evaluation.
* [ ] Graph builder and documented graph semantics.
* [ ] GraphSAGE model, training script and saved checkpoint.
* [ ] Model comparison table and required evaluation plots.
* [ ] Ablation and label-scarcity experiment outputs.
* [ ] Threshold and temporal analysis.
* [ ] False-positive/false-negative analysis.
* [ ] Streamlit dashboard based on saved predictions and metrics.
* [ ] Final technical report with methods, results, limitations, references and future work.

---

## 14. Final report outline
1. Abstract
2. Introduction and problem statement
3. Research question and objectives
4. Dataset description, provenance and limitations
5. Preprocessing and temporal evaluation protocol
6. Graph representation and construction decisions
7. Traditional ML baselines
8. Graph Neural Network architecture and training
9. Evaluation metrics and class-imbalance handling
10. Experimental results and model comparison
11. Ablation and label-scarcity experiments
12. Threshold analysis and temporal performance
13. Error analysis
14. Dashboard overview
15. Limitations, ethical considerations and responsible use
16. Conclusion and future work
17. References

---

## 15. Risks and responsible use
* Public benchmark labels may be incomplete, noisy, delayed, or historically specific.
* Anonymised features limit semantic interpretation.
* Class imbalance and temporal distribution shift can cause high false-positive or false-negative rates.
* Graph construction and message-passing visibility can materially affect results.
* Precomputed aggregated features may already encode neighbourhood information; interpret graph-vs-tabular comparisons carefully.
* Model scores are not proof that a transaction or person is criminal.
* Do not attempt to deanonymise transactions or identify real individuals.
* Describe the system as an academic research prototype, not a production fraud detector.

---

## 16. Reference sources
* **Primary dataset paper:**  
  Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., and Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Workshop on Anomaly Detection in Finance. https://arxiv.org/abs/1908.02591
* **Implementation references to check at setup time (versions and requirements can change):**
  * PyTorch installation guide: https://pytorch.org/get-started/locally/
  * PyTorch MPS backend notes: https://docs.pytorch.org/docs/stable/notes/mps.html
  * Apple — Accelerated PyTorch training on Mac: https://developer.apple.com/metal/pytorch/
  * PyTorch Geometric installation guide: https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html
  * Original Elliptic dataset paper: https://arxiv.org/abs/1908.02591

The dataset and split facts above are based on the supplied project proposal and the original Elliptic paper / published benchmark descriptions. Always verify the exact downloaded file schema and current package installation instructions rather than relying on copied assumptions.

---

## 17. Cursor's first instruction
After placing this document in the repository root as `MASTER_IMPLEMENTATION_BLUEPRINT.docx`, open the repository in Cursor. Ask Cursor to read the document fully, inspect the current repository, and implement **Stage 0 only**.

> Read `MASTER_IMPLEMENTATION_BLUEPRINT.docx` completely before doing anything.  
> This document is the single source of truth for the project.  
>   
> First inspect the current repository and my Mac environment. Report:  
> 1. Current repository contents.  
> 2. macOS version, CPU architecture, Python version and available memory if detectable.  
> 3. Whether a virtual environment already exists.  
> 4. Whether PyTorch, PyG and the required libraries are installed.  
> 5. Any conflicts between the current repository and the blueprint.  
>   
> Then implement Stage 0 only:  
> - create the agreed folder structure,  
> - create a minimal `requirements.txt`,  
> - create `.gitignore`,  
> - create the configuration and reproducibility/device utility modules,  
> - add a small environment verification script,  
> - add a tiny PyG graph smoke test.  
>   
> Do not download the dataset or implement later stages.  
> Run the Stage 0 verification commands and show the actual outputs.  
> If a check fails, diagnose and fix it before declaring completion.  
> Do not proceed to Stage 1.  
> At the end, provide a concise stage report and **STOP** for user review.

---

## 18. Completion rule
A stage is complete only when its verification criteria have been demonstrated with actual outputs or test results. If a criterion cannot be tested, mark it `'not verified'` and explain why. The next stage begins only after the user has reviewed the stage report and decided to continue.

The quality of this project will be judged by sound experimental design, correct implementation, reproducibility, honest comparison, and the ability to explain the decisions—not by the number of algorithms or the visual complexity of the dashboard.