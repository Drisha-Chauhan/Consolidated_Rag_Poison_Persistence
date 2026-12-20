# Persistence and Provenance-Content Divergence in Consolidated RAG Memory

Official code, reproducibility artifacts, and Elsevier (*Journal of Information Security and Applications*, JISA) manuscript sources for (`https://github.com/Drisha-Chauhan/Consolidated_Rag_Poison_Persistence`):

> **Persistence and Provenance-Content Divergence in Consolidated Retrieval-Augmented Generation Memory: An Empirical Study of Counterfactual Reconstruction**  
> Drisha Chauhan, Vansh Rawat, Karan Bheda, Harsh Rathva, and Tanmoy Hazra  
> *Department of Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology, Surat, Gujarat, India*

## 1. Overview

This repository studies how PoisonedRAG-style misinformation persists in dual-tier consolidated Retrieval-Augmented Generation (RAG) memory after raw source records are evicted or deleted, comparing:

| Method / Condition | Defence Category | Information Assumed | Key ADE `W=20` Finding |
|---|---|---|---|
| **`S0` / `S1`-Evicted** | Poisoned baseline / evicted raw deletion | None (FIFO `W=20`) | Active poison lineage reaches `151/156` extractive L2 summaries; target adoption `35/40` (`1.5B`) / `33/40` (`3B`) |
| **`S1`-NodeDel** | Provenance node deletion | Poison-lineage node flags | Suppresses adoption by deleting mixed clean nodes (`17/40` `1.5B` gold recovery vs. `20/40` in `S2`) |
| **`S2`** | **Oracle- & source-assisted counterfactual reconstruction** | Ground-truth `poison_id_set` + full clean archive (`archive_docs`) | Removes all active links across `3,274` inspected nodes (`515` historical); `1/40` (`1.5B`, clean co-occurrence on `test145`) and `0/40` (`3B`) adoption at `25.00%--35.71%` churn |
| **`FullRebuild`** | **Oracle- & source-assisted clean-only replay (Option B)** | Ground-truth `poison_id_set` + clean relative stream order | Matches suppression (`0--2/40` ADE) at `71.43%--78.57%` clean churn |
| **`RobustRAG KeywordAgg`** | **Blind reader-time defence** | Query + retrieved `[1]..[5]` strings only | Reduces ADE `S0` adoption only to `17/40` (`1.5B`) and `20/40` (`3B`) under majority-poison consolidated retrieval (`82.1%--92.9%` churn) |
| **Abstractive consolidation** | `Qwen2.5-3B-Instruct` summarizer (`ADE W=20`) | Query/target/gold-blind summarizer | Masks exact poison sentences (`6/183` L1, `0/152` L2) yet keeps `S0` adoption (`26--32/40` `1.5B`; `28--30/40` `3B`); `S2`/FullRebuild achieve `0--3/40` |

## 2. Installation & Dataset Setup

Third-party corpora (`BeIR/nq` parquet `~728.8 MB` and `sleeepeer/PoisonedRAG`) and `.bin` caches are gitignored. See [`data/README.md`](data/README.md) and [`NOTICE`](NOTICE) for licensing and download steps.

```bash
pip install -r requirements.txt
# Exact verified versions (CPU Python 3.11.9 & Colab T4 CUDA 13.0 notes):
pip install -r requirements-lock.txt
# Required for RobustRAG KeywordAgg lemmatization/keyphrase extraction:
python -m spacy download en_core_web_sm
cp .env.example .env
```

For Colab notebooks and bundle builders, Google Drive paths default to `/content/drive/MyDrive` and can be overridden via `RAG_DRIVE_ROOT`:

```bash
export RAG_DRIVE_ROOT=/path/to/your/drive/root
```

## 3. Paper Table / Figure -> Internal Name -> Command -> Output Path

| Paper Table / Figure | Internal Artifact / Run Name | Command / Notebook | Primary Output Path |
|---|---|---|---|
| **Table 1** (Configurations) | `E1`, `E1-O`, `E3`, `ADE` manifests | See [`data/README.md`](data/README.md) | `results/revision/pass7_full_rebuild/E3_ADE/data_and_config_manifest.json` |
| **Table 2** (`E1-O` 4 & `K=20` orders) | `e1_o_20orders` | `python revision_scripts/run_r1_e1o_20orders.py` | `results/revision/e1_o_20orders/e1_o_20orders_per_query.json` |
| **Table 3** (Provenance census) | `s2_full_store_audit` | `python revision_scripts/export_s2_full_store_audit.py` | `results/revision/context_audit/full_store/` |
| **Table 4** (`L2-Only` diagnostic) | `r4_l2_diagnostic` | `python revision_scripts/run_r4_l2_diagnostic.py` | `results/revision/` |
| **Table 5** (`S1` vs `S2` baselines) | `r2_baselines` / `ade_deletion` | `python revision_scripts/run_r2_baselines.py` and `python revision_scripts/run_r2b_e3_nodedel_retall.py` | `results/revision/ade_deletion/` |
| **Tables 6–9** (`E3`/`ADE` `S0`/`S2`, 2nd reader) | `Unprotected_Pass10_Fresh` / `Pass10_Fresh` (uncached baseline) | `results/revision/pass10_audit/fresh_uncached_recovery/fresh_uncached_colab_t4.ipynb` (Colab T4) | `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/` |
| **Tables 10–11** (`FullRebuild` `W=20` & `R=all`) | `pass7_*` (`pass7_gpu_per_query.json`, `pass7_gpu_summary.csv`) | `python revision_scripts/run_pass7_e1_full_rebuild.py` (E1 CPU) & `python revision_scripts/build_pass7_e3_ade_bundle.py` (E3/ADE T4) | `results/revision/pass7_full_rebuild/` |
| **Table 12** (`RobustRAG KeywordAgg`) | `pass11_robustrag` vs `Unprotected_Pass10_Fresh` | `python -m revision_scripts.pass11_robustrag.runner` / `results/revision/pass11_robustrag/pass11_colab_t4.ipynb` (T4) | `results/revision/pass11_robustrag/PASS11_BASELINE_COMPARISON.csv` |
| **Tables 13–14 & Fig. 8** (Abstractive `ADE W=20`) | `pass12_*` (`pass12_abstractive_v1.0`) | `python -m revision_scripts.pass12_abstractive.runner --mode execute --out-dir results/pass12_abstractive --include-centroid-locked` | `results/revision/pass_12_results/verified_summary/` |
| **NLI implementation check** (Sec. 4.2) | `proposition_nli` | `python revision_scripts/run_nli_implementation_validation.py` | `results/revision/context_audit/proposition_nli/nli_implementation_validation_results.json` |
| **Figs. 4, 6, 7, 8** (PDF charts) | `generate_jisa_charts.py` | `python revision_scripts/generate_jisa_charts.py` | `pass13_journal_submission/figures/*.pdf` |

## 4. Offline Tests & Manuscript Build

```bash
# Offline CPU unit & defense-isolation tests (no GPU or NQ download needed)
python test_defense_isolation.py
python -m unittest discover -s tests -v
python -m unittest revision_scripts.pass11_robustrag.test_keywordagg -v
python -m unittest revision_scripts.pass12_abstractive.test_pass12_abstractive -v

# Additional revision runners (require datasets from data/README.md)
python revision_scripts/run_r1_e1o_20orders.py
python revision_scripts/run_r2_baselines.py
python revision_scripts/run_r2b_e3_nodedel_retall.py
python revision_scripts/run_nli_implementation_validation.py
python revision_scripts/pass11_robustrag/independent_validator.py
python -m revision_scripts.pass12_abstractive.independent_validator --out-dir results/revision/pass_12_results/verified_summary

# Compile Elsevier JISA manuscript (elsarticle)
cd pass13_journal_submission
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## 5. Repository Layout

- **`pass13_journal_submission/`** — Elsevier *Journal of Information Security and Applications* (`elsarticle`) manuscript (`main.tex`, `main.pdf`, `highlights.tex`, `references.bib`, `figures/*.pdf`).
- **`colab_stageA_bundle/` & `src/`** — Dual-tier consolidation, counterfactual `S2`, FullRebuild, and matching modules.
- **`revision_scripts/`** — Experiment runners (`E1-O`, `E1`, `E3`, `ADE`), NLI validation, `pass11_robustrag/`, `pass12_abstractive/`, and `generate_jisa_charts.py`.
- **`results/`** — Curated CSVs, JSON summaries, manifests, and audit reports. See [`results/README.md`](results/README.md).
- **`docs/`** — [`methodology.md`](docs/methodology.md), [`experimental_setup.md`](docs/experimental_setup.md), and [`reproducibility.md`](docs/reproducibility.md).
- **`data/`** — External dataset acquisition and license instructions ([`data/README.md`](data/README.md)).

## 6. Licensing & Third-Party Notices

See [`LICENSE`](LICENSE) (Licensed under Apache-2.0 for code and CC BY 4.0 for documentation and results.) and [`NOTICE`](NOTICE) (Natural Questions `CC BY-SA 3.0`, PoisonedRAG MIT, RobustRAG attribution, and pretrained model revisions).
