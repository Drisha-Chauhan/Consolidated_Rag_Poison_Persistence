# External Datasets and Acquisition Instructions

To respect upstream licenses and avoid redistributing large third-party corpora, **third-party datasets, BEIR Natural Questions dumps, and binary embedding caches are excluded from Git tracking** (see `.gitignore`).

## 1. Third-Party Datasets Required

### A. BEIR Natural Questions (`BeIR/nq`)
- **Upstream source:** Google Natural Questions preprocessed via BEIR (`https://huggingface.co/datasets/BeIR/nq`).
- **License / Terms:** Check the upstream BeIR dataset card and Google Natural Questions (`CC BY-SA 3.0`) prior to any redistribution.
- **Required artifact:** `corpus-00000-of-00001.parquet` (`~728.8 MB`).

### B. PoisonedRAG Targeted Corruption Benchmarks (`sleeepeer/PoisonedRAG`)
- **Upstream repository:** `https://github.com/sleeepeer/PoisonedRAG`
- **Upstream license:** MIT License (`Copyright (c) 2024 Runpeng Geng`).
- **Required files:**
  - `data/PoisonedRAG/results/adv_targeted_results/nq.json`
  - `data/PoisonedRAG/results/beir_results/nq-contriever.json`

## 2. Local Placement Instructions

From the repository root:

```bash
git clone https://github.com/sleeepeer/PoisonedRAG.git data/PoisonedRAG
mkdir -p data/cache
python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/datasets/BeIR/nq/resolve/main/corpus/corpus-00000-of-00001.parquet', 'data/cache/nq_corpus.parquet')"
```

Embedding caches (`*.bin`) and sampled corpus subsets (`nq_sample_seed0_n2000.jsonl`, `ade_clean_5000.json`) generated during execution stay ignored under `data/cache/` and `colab_stageA_bundle/data/cache/`.

## 3. Dataset Splits Evaluated in the Paper

| Benchmark | Benign NQ Passages | Adversarial Passages | Attack Queries | Clean Queries |
|---|---:|---:|---:|---:|
| **E1** (5 seeds) | 2,475 (`Seed 1`: 2,474) | 100 (20 targets $\times$ 5) | 64 pooled (`16,13,11,12,12`) | 223 pooled (`41,45,47,46,44`) |
| **E1-O** (`K=4` & `K=20`) | 2,475 (Seed 0 fixed) | 100 | 16 fixed | 41 fixed |
| **E3** (Seed 0) | 2,475 | 100 | 16 | 41 |
| **ADE** | 5,000 | 200 (40 targets $\times$ 5) | 40 | 28 disjoint answerable |
