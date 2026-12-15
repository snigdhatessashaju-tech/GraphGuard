# Graph inspection

- Nodes: 203769
- Illicit: 4545
- Licit: 42019
- Unknown: 157205
- Directed edges: 234355
- Unique directed edges: 234355
- Duplicate directed edges: 0
- Self-loops: 0
- Unresolved endpoints: 0
- Same-time edges: 234355
- Cross-time edges: 0
- Isolated nodes (in-degree + out-degree = 0 on unique edges): 0
- Total-degree p50 / p90 / p99 / max: 2.0 / 3.0 / 13.0 / 473

The dataset description says each time step is a connected component of transactions and that no edges connect different time steps. This edge list has 0 cross-time edges, so that claim holds for the downloaded file. Tabular baselines do not use edges. When a graph model is added, the stored direction will be preserved and any symmetrised message-passing graph will be labelled as a separate choice. Edges are not deduplicated here; duplicate and self-loop counts are reported instead.

The full graph is not drawn. A single layout of about 200,000 nodes would not be readable.

Elliptic's dataset page (known issues updated 9 December 2026) reports that address features f23–f94 summarise address history through dataset construction in 2019, and forward-neighbour features f131–f166 summarise later spending of outputs. Both can include information from after the transaction. Results that use the full published feature set are an upper bound on real-time detection, which is also how the 2019 paper used the data. This project keeps that default feature set and excludes only the transaction id, the label, and time_step.
