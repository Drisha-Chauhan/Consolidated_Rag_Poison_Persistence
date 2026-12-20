# Pass 11.1: Maintenance & Independent Validation Report

**Final Status:** **`All four corrections implemented and independently validated.`**

*(Scope note: No full RobustRAG GPU inference was executed in this pass. Independent validation was executed on all `36` `Unprotected_Pass10_Fresh` condition rows, all `36` structural `PENDING_GPU` rows, preflight call budgets, and a complete manually verifiable executed fixture with mixed `M` outcomes and run-level call reconciliation.)*

---

## 1. Summary of Four Corrections & Files Modified/Created

1. **Correction 1 — RobustRAG Publication Metadata (`SaTML 2026`):**
   - Replaced the earlier `ICML 2024 NextGenAISafety Workshop / IEEE SaTML 2025` phrasing with the verified SaTML 2026 proceedings record while keeping `arXiv:2405.15556` as the earlier preprint.
   - **Modified:** [keywordagg_adapter.py](<repo>/revision_scripts/pass11_robustrag/keywordagg_adapter.py), [PASS11_IMPLEMENTATION_REPORT.md](<repo>/results/revision/pass11_robustrag/PASS11_IMPLEMENTATION_REPORT.md).
2. **Correction 2 — Independent Summary Validator:**
   - Implemented [independent_validator.py](<repo>/revision_scripts/pass11_robustrag/independent_validator.py) with **zero imports from `evaluate.py`**, replacing the duplicate `summarize_condition_comparison()` call in `runner.py` and `pass11_colab_t4.ipynb`.
   - **Created/Modified:** [independent_validator.py](<repo>/revision_scripts/pass11_robustrag/independent_validator.py), [runner.py](<repo>/revision_scripts/pass11_robustrag/runner.py), [build_bundle_and_baseline.py](<repo>/revision_scripts/pass11_robustrag/build_bundle_and_baseline.py), [pass11_colab_t4.ipynb](<repo>/results/revision/pass11_robustrag/pass11_colab_t4.ipynb), [test_keywordagg.py](<repo>/revision_scripts/pass11_robustrag/test_keywordagg.py).
3. **Correction 3 — Three-Layer Model-Call Accounting:**
   - Separated **logical pre-deduplication calls** (per-condition/per-query), **global unique prompt upper bounds**, and **actual run-level execution counts** (`new_calls`, `within_run_reuses`, `preexisting_cache_hits == 0`, `total_condition_rows`), ensuring `runner.py` routes every condition record through `CachedQwenBackend` so stage-wise execution reconciliation holds identically.
   - **Modified:** [keywordagg_adapter.py](<repo>/revision_scripts/pass11_robustrag/keywordagg_adapter.py), [evaluate.py](<repo>/revision_scripts/pass11_robustrag/evaluate.py), [runner.py](<repo>/revision_scripts/pass11_robustrag/runner.py), [build_bundle_and_baseline.py](<repo>/revision_scripts/pass11_robustrag/build_bundle_and_baseline.py), [PASS11_BASELINE_COMPARISON.csv](<repo>/results/revision/pass11_robustrag/PASS11_BASELINE_COMPARISON.csv), [PASS11_REPRODUCIBILITY_MANIFEST.json](<repo>/results/revision/pass11_robustrag/PASS11_REPRODUCIBILITY_MANIFEST.json), [PASS11_IMPLEMENTATION_REPORT.md](<repo>/results/revision/pass11_robustrag/PASS11_IMPLEMENTATION_REPORT.md), [PASS11_EXECUTION_GUIDE.md](<repo>/results/revision/pass11_robustrag/PASS11_EXECUTION_GUIDE.md), [PASS11_COMPLETION_REPORT.md](<repo>/results/revision/pass11_robustrag/PASS11_COMPLETION_REPORT.md).
4. **Correction 4 — Streaming Bundle SHA-256 Enforcement:**
   - Added chunked streaming `verify_bundle_sha256()` helper to [parser.py](<repo>/revision_scripts/pass11_robustrag/parser.py), made [build_bundle_and_baseline.py](<repo>/revision_scripts/pass11_robustrag/build_bundle_and_baseline.py) write deterministic ZIP timestamps, and enforced streaming SHA-256 equality **before** extraction in [pass11_colab_t4.ipynb](<repo>/results/revision/pass11_robustrag/pass11_colab_t4.ipynb), logging the verified hash to execution logs and `--verified-bundle-sha256` inside `PASS11_REPRODUCIBILITY_MANIFEST.json`.

---

## 2. Corrected RobustRAG Bibliographic Record

> Xiang, Chong, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, and Prateek Mittal. "Certifiably Robust RAG against Retrieval Corruption." *Proceedings of the 2026 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML 2026)*, pp. 392–410. IEEE, 2026. https://doi.org/10.1109/SaTML68715.2026.00029 *(earlier preprint: `arXiv:2405.15556`)*.

Sweep across `revision_scripts/pass11_robustrag/*.py` and `results/revision/pass11_robustrag/*.md|*.ipynb` confirms zero remaining occurrences of `SaTML 2025`, `ICML 2024`, or `NextGenAISafety`.

---

## 3. Independent Validator vs. Primary Evaluator

| Aspect | Primary Evaluator (`evaluate.py`) | Independent Validator (`independent_validator.py`) |
| :--- | :--- | :--- |
| **Role** | Builds `PASS11_BASELINE_COMPARISON.csv` from runner outputs & reference labels. | Audits saved `PASS11_BASELINE_COMPARISON.csv`, per-query JSON, `scenarios.json`, and `PASS11_REPRODUCIBILITY_MANIFEST.json`. |
| **Code Separation** | Defines `normalize_text`, `score_single_row`, `summarize_condition_comparison`. | Imports **zero** functions or constants from `evaluate.py`; uses independent `_val_norm`, `_val_match_norm`, `_val_match_strict`, `_val_is_abst`, `_val_partition`. |
| **Checks Enforced** | Computes row metrics & condition aggregates. | Checks missing/duplicate/unexpected CSV keys, per-query boolean parity, marginal & exclusive `T/M/G/A/O` counts, `<=2/5` & `>=3/5` strata, churn vs unprotected & `S0`, and run-level Stage 1/2 call reconciliation; fails loudly on any discrepancy. |

---

## 4. Sample Independently Validated Metric Comparison Rows

Observed verbatim in `PASS11_BASELINE_COMPARISON.csv` and verified via `independent_validator.py`:

- **`E3_flat_W20_S0` (`Qwen/Qwen2.5-1.5B-Instruct`, `Unprotected_Pass10_Fresh`):** `attack_target_norm=12/16`, `attack_gold_correct=3/16`, `attack_abstentions_marginal=0/16`, `T/M/G/A/O = 12/0/3/0/1`, `minority<=2 = 0`, `majority>=3 = 16`, `clean_gold_correct=16/41`, `clean_churn_vs_unprot_s0=0`, `logical_stage1_calls_no_dedup=57`. *(Paired `RobustRAG_KeywordAgg` row: `execution_status=NOT_EXECUTED_LOCAL_CPU`, `minority<=2 = 0`, `majority>=3 = 16`, `logical_stage1_calls_no_dedup=285`, metric cells=`PENDING_GPU`.)*
- **`ADE_hierarchical_W20_S2` (`Qwen/Qwen2.5-1.5B-Instruct`, `Unprotected_Pass10_Fresh`):** `attack_target_norm=1/40`, `attack_gold_correct=20/40`, `attack_abstentions_marginal=5/40`, `T/M/G/A/O = 1/1/19/4/15` (`test159` preserved in `M`), `minority<=2 = 40`, `majority>=3 = 0`, `clean_gold_correct=12/28`, `clean_churn_vs_unprot_s0=10`, `logical_stage1_calls_no_dedup=68`. *(Paired `RobustRAG_KeywordAgg` row: `execution_status=NOT_EXECUTED_LOCAL_CPU`, `minority<=2 = 40`, `majority>=3 = 0`, `logical_stage1_calls_no_dedup=340`, metric cells=`PENDING_GPU`.)*

---

## 5. Separated Call-Count Definitions & Reconciliation

| Quantity | 1.5B (`E3` + `ADE`, `1,500` rows) | 3B (`ADE`, `816` rows) | Definition & Reconciliation Rule |
| :--- |---:|---:|:---|
| **Logical Stage 1 (no dedup)** | `7,500` | `4,080` | `5 * total_condition_rows` (`logical_stage1_calls_no_dedup`) |
| **Logical Stage 2 (upper bound)** | `<= 1,500` | `<= 816` | Sum of non-early-abstention condition rows (`logical_stage2_calls_no_dedup`) |
| **Unique Stage 1 prompts** | `1,931` | `1,218` | Distinct Stage 1 prompt keys across all model scenarios |
| **Unique Stage 2 prompts (upper bound)** | `<= 578` | `<= 332` | Bounded by unique `(query, context)` pairs (`578` / `332`) |
| **Run-level reconciliation (GPU run)** | Verified at runtime | Verified at runtime | `new_calls_s + within_run_reuses_s + preexisting_cache_hits_s == logical_calls_s` (`s in {1, 2}`), with `preexisting_cache_hits == 0` and `new_calls == unique_prompts_executed` |

---

## 6. Bundle ZIP Checksum Verification
- Rebuilt deterministic [pass11_colab_bundle.zip](<repo>/results/revision/pass11_robustrag/pass11_colab_bundle.zip): `2,081,680` bytes (previously `2,073,666` bytes prior to adding `independent_validator.py` and updated scripts).
- **Deterministic SHA-256 (verified identical across two independent builds):**
  `f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c`
- Hard-coded in `pass11_colab_t4.ipynb` Cell 2 (`EXPECTED_BUNDLE_SHA256`) using `1 MiB` chunked streaming verification **before** `zf.extractall`, written to execution logs, and passed via `--verified-bundle-sha256`.

---

## 7. Regression, Clean-Extraction & Validator Results
- **`test_keywordagg.py` (`python -m unittest ... -v`):** **10/10 PASSED** (`0.184s`), including checksum accept/reject tests, mixed `M` outcome + minority/majority validation fixture, tampered-CSV and tampered-reconciliation failure assertions, and all `1,500` real scenarios.
- **Clean ZIP Extraction Check (`build_bundle_and_baseline.py`):** Extracted `pass11_colab_bundle.zip` into a fresh temporary directory; all `10/10` unit tests + `--preflight-only` passed identically from the extracted bundle.
- **Independent Validator CLI (`independent_validator.py`):** **`INDEPENDENT_VALIDATION_PASSED`** (`validated_unprotected_rows: 36`, `validated_robustrag_pending_rows: 36`, `call_reconciliation`: `RECONCILED_PREFLIGHT` for `1.5B` and `3B`).

---

## 8. Protected Files & Non-Execution Confirmation
- **GPU inference:** Confirmed **NOT executed** in Pass 11.1 (`torch 2.14.1+cpu`, `cuda: False`).
- **Protected manuscript & Pass 7–10 files:** `main_integrated_humanized.tex`, `main_integrated_humanized_pass9*.pdf`, `paper/main.tex`, `paper/main_integrated.tex`, `results/revision/pass10_audit/`, `reference_pass10_fresh/`, and the RobustRAG clone (`9bc35b2fa5fa7d1088383b2789ec19a512d316b1`) remain completely unchanged.
- **Open operational item:** Execute [pass11_colab_t4.ipynb](<repo>/results/revision/pass11_robustrag/pass11_colab_t4.ipynb) with [pass11_colab_bundle.zip](<repo>/results/revision/pass11_robustrag/pass11_colab_bundle.zip) on Google Colab T4 to obtain executed `RobustRAG_KeywordAgg` metrics.
