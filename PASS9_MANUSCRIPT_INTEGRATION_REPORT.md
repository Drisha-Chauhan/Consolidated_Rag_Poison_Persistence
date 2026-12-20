# Pass 9: Manuscript Integration Report (`main_integrated_humanized.tex`)

## 1. Repository State & Protected Backups

* **Git Branch:** `revision` (`c6d0a95`, no commits, pushes, resets, or merges performed).
* **Authoritative Manuscript:** [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex) (post-Pass 9 SHA-256: `561DF7599EF6473E6971F93C18C7EED52BD671CDC411DAE30159AF3D29FEBFDB`).
* **Timestamped Backup:** [main_integrated_humanized.2026-12-09T11-34-51.pass9.bak.tex](<repo>/main_integrated_humanized.2026-12-09T11-34-51.pass9.bak.tex) (SHA-256: `A901F0D9C7285DDF7C3A6E29DC987E11DD3D9957B56474FFD316DFBC61ABA8EF`).
* **Untouched Competing Manuscripts:** [paper/main.tex](<repo>/paper/main.tex) (`57D44F16...`) and [paper/main_integrated.tex](<repo>/paper/main_integrated.tex) (`54A98CFB...`).
* **Pass 8 GPU Artifacts Located & Unpacked:** `<repo>` (SHA-256 `D33950B8D6B19EBE29D77435C09C80A6E3E84D1F3F961A1529F78B314F2EE458`) was copied and extracted cleanly into `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/` (`pass7_gpu_manifest.json`, `pass7_gpu_per_query.json`, `pass7_gpu_summary.csv`, `prompt_cache_qwen15b_989aa7980e4c.json`, `prompt_cache_qwen3b_aa8e72537993.json`).

---

## 2. Independent Artifact & Provenance Verification

### Integrity Checks Passed (`revision_scripts/validate_pass8_for_pass9.py`)
* **Record counts & uniqueness:** `1,500` records for `Qwen/Qwen2.5-1.5B-Instruct` (`684` E3 + `816` ADE) and `816` records for `Qwen/Qwen2.5-3B-Instruct` (`ADE`); `2,316` unique `(model_id, condition, qid)` rows with `0` duplicates or gaps.
* **Context-hash & prompt parity:** All `2,316` rows matched `scenarios.json` and `context_hash_manifest.json` (`0` mismatches).
* **Full metric recomputation:** All `36` condition summary rows in `pass7_gpu_summary.csv` were recomputed from `pass7_gpu_per_query.json` (`match_normalized`, `match_strict`, `is_abstention`, 5-way `T/M/G/A/O`, `suppressed_vs_s0`, `suppressed_gold_recovered`, `clean_churn_vs_s0`, `clean_churn_vs_s2`) with **0 discrepancies**.
* **Reproducibility vs. prior Stage A anchor runs:** Re-scored `S0` and `S2` counts under pinned commit SHAs matched all previously reported Stage A E3 and ADE Hierarchical Joint `W=20` results identically.
* **Special query handling preserved:** `test145` clean entity co-occurrence target match (`0` active poison slots) and `test159` mixed `gold_correct=True & is_abstention=True` under `1.5B` `W=20` `S2` (plus `test213` `FullRebuild` `1.5B` `W=20` mixed match and `test19`/`test213` `R=all`) remain preserved without silent reclassification.

### Critical Inference-Provenance Finding (`new_calls: 0`)
* [pass7_gpu_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass7_gpu_manifest.json) documents a `Tesla T4` environment (`CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Transformers 5.24.1`, `torch.float16`, `do_sample=false`, `max_new_tokens=40`, `load_s = 16.1s` for `1.5B` and `23.72s` for `3B`), exact pinned commits (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and `aa8e72537993ba99e69dfaafa59ed015b17504d1`), and `new_calls: 0` for both models.
* Code inspection of `run_pass7_colab_gpu.py` confirms `prompt_cache_qwen15b_989aa7980e4c.json` (`578` entries) and `prompt_cache_qwen3b_aa8e72537993.json` (`332` entries) use SHA-256 keys hashing `{model_id, revision, dtype, decoding, rendered_prompt}` and are rewritten on save (`05:54 UTC`) even when all prompts hit cache. While each cache entry stores T4 VRAM (`2952.5 MB` / `5895.0 MB`) and latency (`0.5707s` / `0.8956s` mean) and cryptographically binds to the pinned revision/config, `new_calls: 0` shows the `05:54 UTC` manifest loaded pre-existing caches and **does not independently establish when those cached generations were originally produced**. This is explicitly disclosed in Section 4.3, Table `\ref{tab:full_rebuild_w20}` notes, and Section 6 Limitations.

---

## 3. Manuscript Sections Changed & Tables Added

1. **Abstract (`main_integrated_humanized.tex`):** Added `FullRebuild` (`Option B`) clean-only replay, `S2`'s oracle- & source-assisted nature, E1/E3/ADE `FullRebuild` target suppression and high `W=20` clean churn (`71.43%–78.57%`), and reader-dependent gold recovery (`15–16/40` vs. `20/40` in `1.5B`; `16/40` vs. `11/40` in `3B`).
2. **Introduction (Section 1):** Added `FullRebuild` and `S2`'s oracle-/source-assisted framing into system overview and `RQ3`.
3. **Methodology (Sections 3.4, 3.6, 3.8):** Added explicit `FullRebuild` (`Option B`) protocol bullet; documented `S2`'s mandatory reliance on ground-truth `poison_id_set`, archived `archive_docs`, and retained `_raw_emb` (vs. `FullRebuild`'s reset cache); documented pinned commit SHAs, Tesla T4 / FP16 / CUDA 13.0 / PyTorch 2.14.1+cu130 / Transformers 5.24.1 configuration, condition-level evaluation counts (`1,500` and `816` over the fixed `57`/`68` query pools), and `clean_churn_vs_s2`.
4. **Experimental Results (Section 4.3) & New Tables:**
   * Integrated E1, E3, and ADE `S0` vs. `S2` vs. `FullRebuild` counts, Top-5 context turnover (`41/41`, `28/28`), CPU rebuild timings, and T4 cached inference latencies.
   * **Added `\label{tab:full_rebuild_w20}` (Table 10):** Architecture-stratified primary `W=20` comparison of `S0`, `S2`, and `FullRebuild` across E1 (5-seed extractive), E3 (`1.5B`), ADE (`1.5B`), and ADE (`3B`).
   * **Added `\label{tab:full_rebuild_retall}` (Table 11):** Contrasting `R=all` dual-tier table (`Flat` and `Hierarchical` match identically) with `Strict`, `Sup./S0`, `Abst.`, `T/M/G/A/O`, and `Top-5 Gold` diagnostics.
5. **Discussion (Sections 5.3–5.4):** Added explicit analysis of `S2` vs. `FullRebuild` trade-offs, reader dependence (`1.5B` vs. `3B`), `W=20` batch-shift churn, and matching-proxy limits.
6. **Limitations (Section 6):** Added oracle-/source-assisted boundary (`S2` retaining `S0` poison embeddings in `_raw_emb` vs. `FullRebuild`), two-reader/single-family scope, `new_calls=0` cache provenance disclosure, and Pass 7 CPU timing coverage vs. unmeasured token/annotation effort.
7. **Conclusion (Section 7):** Synthesized `S2` vs. `FullRebuild` findings under pinned Qwen2.5 revisions, stability-recovery trade-offs, and non-equivalence to semantic unlearning or autonomous deployability.

---

## 4. Compilation, Layout & Numerical Validation

* **Compilation (`pdflatex -interaction=nonstopmode main_integrated_humanized.tex`, two passes with `TEXINPUTS=.;./paper;`):** Exited `0` on both passes (`17` pages, `238,859` bytes -> copied to [main_integrated_humanized_pass9.pdf](<repo>/main_integrated_humanized_pass9.pdf)).
* **Errors & References:** `0` LaTeX errors, `0` undefined citations/references, `22/22` bibliography entries intact, `34/34` pre-existing labels intact (`36` total).
* **Layout & Visual Inspection:** Visual check of rendered PDF pages 1, 11, 13, 14, and 15 confirms crisp two-column typesetting, zero overlapping floats or cut-off table columns (`0` overfull hboxes in all newly added text and tables; `4` minor pre-existing overfull hboxes in Eqs. (5)/(13)/(19) and Fig. 2, plus a `5.34pt` float-page vbox warning on Page 12 where Tables 9 and 10 share a float page).
* **Validation Deliverables Created:**
  * [PASS9_MANUSCRIPT_INTEGRATION_REPORT.md](<repo>/PASS9_MANUSCRIPT_INTEGRATION_REPORT.md)
  * [PASS9_NUMERICAL_VALIDATION.csv](<repo>/PASS9_NUMERICAL_VALIDATION.csv) (`316` recomputed source-verified rows)
  * [PASS9_MANUSCRIPT_CHANGES.diff](<repo>/PASS9_MANUSCRIPT_CHANGES.diff) (`202`-line unified diff)
  * [main_integrated_humanized_pass9.pdf](<repo>/main_integrated_humanized_pass9.pdf)
  * [validate_pass8_for_pass9.py](<repo>/revision_scripts/validate_pass8_for_pass9.py) & [generate_pass9_validation_and_diff.py](<repo>/revision_scripts/generate_pass9_validation_and_diff.py)

## 5. Remaining Open Items
1. **Unreviewed Human Semantic Adjudication & NLI Calibration:** Preserved intact as open limitations (`99` NLI rows unreviewed, `9/20` neutral calibration).
2. **`new_calls: 0` Cache Creation History:** Disclosed explicitly in manuscript; fresh non-cached Colab re-execution (`--out-dir` clean without pre-existing prompt cache files) would resolve original generation timestamps if desired.
