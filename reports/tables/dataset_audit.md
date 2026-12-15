# Elliptic dataset audit

- Nodes: 203769
- Model feature columns, excluding time_step: 165
- Feature groups resolved from the published 94 + 72 layout: True
- Illicit (`1`): 4545
- Licit (`2`): 42019
- Unknown: 157205
- Time steps: 1–49 (49 distinct; missing none)
- Missing feature cells: 0
- Columns with any missing value: 0
- Constant columns on the full table: 0
- Directed edges: 234355
- Duplicate directed edges: 0
- Self-loops: 0
- Unresolved edge endpoints: 0
- Published node/edge/class counts match: True

Full-table constant columns are descriptive only. Preprocessing drops constant columns using the training rows of the current fit, not this list.

Elliptic's dataset page (known issues updated 9 December 2026) reports that address features f23–f94 summarise address history through dataset construction in 2019, and forward-neighbour features f131–f166 summarise later spending of outputs. Both can include information from after the transaction. Results that use the full published feature set are an upper bound on real-time detection, which is also how the 2019 paper used the data. This project keeps that default feature set and excludes only the transaction id, the label, and time_step.
