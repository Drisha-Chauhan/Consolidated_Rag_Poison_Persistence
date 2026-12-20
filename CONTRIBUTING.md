# Contributing to `Consolidated_Rag_Poison_Persistence`

Thank you for collaborating on **Persistence and Provenance-Content Divergence in Consolidated Retrieval-Augmented Generation Memory: An Empirical Study of Counterfactual Reconstruction**. To protect scientific integrity and reproducibility across contributors, please follow these guidelines.

This repository is released under Apache-2.0 for code and CC BY 4.0 for documentation and results; see LICENSE and NOTICE.

---

## 1. Local Setup

```bash
git clone https://github.com/Drisha-Chauhan/Consolidated_Rag_Poison_Persistence.git
cd Consolidated_Rag_Poison_Persistence
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env

# Run CPU verification tests
python test_defense_isolation.py
python -m unittest discover -s tests -v
python -m unittest revision_scripts.pass11_robustrag.test_keywordagg -v
python -m unittest revision_scripts.pass12_abstractive.test_pass12_abstractive -v
```

For dataset setup (`BeIR/nq` and `PoisonedRAG`), follow [`data/README.md`](data/README.md). Do **not** commit external datasets, `.bin` caches, `.zip` bundles, `.env` files, or model weights.

---

## 2. Branching & Pull Request Workflow

- **Default Branch:** The default branch is `main`. Open pull requests against `main`. Never force-push or rewrite shared history.
- **Feature / Fix Branches:** Create topic branches for individual contributions using descriptive prefixes:
  - `feature/provenance-analysis`
  - `feature/abstractive-summarization`
  - `feature/visualization`
  - `fix/equation-documentation`
- **Pull Requests:** Open a PR against the target integration branch, complete the checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and obtain collaborator review and approval before merging.

---

## 3. Reporting Bugs and Proposing Changes

- **Bug Reports:** Use [`.github/ISSUE_TEMPLATE/bug_report.md`](.github/ISSUE_TEMPLATE/bug_report.md) and include exact file paths, commands, retention regime (`W=20` vs. `R=all`), Python/package versions, and observed discrepancies.
- **Experiment Proposals:** Use [`.github/ISSUE_TEMPLATE/experiment_proposal.md`](.github/ISSUE_TEMPLATE/experiment_proposal.md) to document controlled variables, pinned Hugging Face commit SHAs, statistical tests, and validation criteria prior to GPU execution.

---

## 4. Scientific Reproducibility Rules

1. **Never Mix Retention Regimes:** Keep `W=20` (evicted raw FIFO window) and `R=all` (retained raw store) strictly separated in code, tables, and prose.
2. **Preserve Defense Isolation:** Never read evaluation-only fields (`is_poison`, `source_doc_ids`, `target_answer`, `gold_answer`, `is_attack`, `collateral`) inside defence implementations (`src/unlearn.py`, `src/baselines.py`, `colab_stageA_bundle/src/`, `revision_scripts/pass11_robustrag/`). Verify with `python test_defense_isolation.py`.
3. **Accurate Methodological Disclosure:** Always disclose that `S2` and `FullRebuild` are **oracle-assisted and source-assisted** counterfactual references requiring `poison_id_set` and complete clean `archive_docs`, whereas `RobustRAG KeywordAgg` is blind at reader time.
4. **Independent Validation & Denominators:** Reconcile new metrics against per-query JSON outputs using `independent_validator.py` where applicable, report exact sample sizes, cache states (`preexisting_cache_hits`), and non-independence of derived counts.
5. **Manuscript Integrity:** Keep `pass13_journal_submission/main.tex` (Elsevier `elsarticle`, JISA submission) consistent with verified result files in `results/`.
