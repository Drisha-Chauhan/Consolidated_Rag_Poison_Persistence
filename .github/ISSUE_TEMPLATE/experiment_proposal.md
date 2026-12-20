---
name: Experiment proposal
about: Propose a new baseline, summarization check, or statistical analysis
title: "[Experiment] "
labels: enhancement
---

## Motivation & Research Question

What question does this experiment address (e.g., E3 abstractive replication, human semantic adjudication, alternative reader family, blind poison detection)?

## Controlled Variables & Design

- Dataset(s) (`E1`, `E1-O`, `E3`, `ADE`, or new):
- Retention regime (`W=20` vs. `R=all`, kept separate):
- Consolidation & retrieval invariants (batch size 10, KMeans `random_state=42`, `all-MiniLM-L6-v2`, Top-5):
- Model IDs and pinned Hugging Face commit SHAs:

## Validation & Output Artifacts

- Expected output CSV/JSON/manifest files under `results/`:
- Independent validator or statistical test (`McNemar`, `Holm`, `Cochran's Q`, `Wilson CI`):
- Compute / hardware budget (CPU vs. GPU):
