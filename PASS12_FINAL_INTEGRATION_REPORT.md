# Pass 12 Research Analysis & Manuscript Integration Report

**Date:** 2026-12-11  
**Authoritative Manuscript:** `main_integrated_humanized.tex` (SHA-256 `5686E1D571E5EA192D342AB3A4B54658549902B686FE47D4FB378F95E769118D`)  
**Pre-Edit Backup:** `main_integrated_humanized.2026-12-11T15-45.pass12.bak.tex` (SHA-256 `2A42F1711B50F408BD6BD14A317D7D3C11D55E91C9D2E433B92606ED4D826D41`)  
**Compiled PDF:** `main_integrated_humanized.pdf` (22 pages, 285,235 bytes; SHA-256 `C5CA0515AB6B29F43A5AB47A4A3E2C48445C998F2F44ADC7CCAC0D5509A0A544`)  
**Source Artifacts Inspected:** `results/revision/pass_12_results/pass12_abstractive_outputs_resume-20261210T234414Z-1-001.zip` (`pass12_abstractive_outputs_resume/`) and `results/revision/pass_12_results/pilot_report.json`.

---

## 1. Independent Verification Summary

- `independent_validator.py --out-dir .../pass12_abstractive_outputs_resume` returned **`INDEPENDENT_VALIDATION_PASSED`**:
  - `manifest.json` (`EXECUTED_FULL_GPU`): all 7 output SHA-256 hashes verified (`summary_generation_records.jsonl`, `summary_generation_metrics.csv`, `token_budget_report.csv`, `node_lineage_audit.csv`, `query_outcomes.json`, `query_outcomes.csv`, `paired_comparison_table.csv`).
  - `token_budget_report.csv`: 6/6 rows passed (`TOKEN_BUDGET_OK`).
  - `summary_generation_records.jsonl`: **6,942** records verified (**6,484** L1, **458** L2, **290** map-reduce nodes, **0** failures, **0** test-stub leaks).
- Independent Python recomputation over all **1,224** `query_outcomes.json` rows (68 ADE queries x 9 condition/architecture/ablation cells x 2 readers) matched all **18** rows of `paired_comparison_table.csv` with **0 mismatches**.
- Pilot checkpoint (`pilot_report.json`) passed on Colab Tesla T4 (`40` summaries, `0` failures, `10` map-reduce nodes, `63` fresh calls, `6,362.8` MB peak GPU memory).
- Loose files alongside the ZIP in `results/revision/pass_12_results/` (including `Unconfirmed 291863.crdownload` and partial earlier copies of `summary_generation_records*.jsonl`) reflect earlier interrupted Drive downloads prior to the completed archive `pass12_abstractive_outputs_resume-20261210T234414Z-1-001.zip`.

---

## 2. Verified Key Findings (ADE, $W=20$)

1. **Paraphrase Masking vs. Semantic Poison Persistence ($S_0$):**
   - Out of `1,560` $S_0$ L1 nodes, `183` carry active poison lineage (`167` x 1 poison doc, `15` x 2, `1` pure-poison cluster of 3); out of `156` L2 nodes, `152` inherit active poison lineage.
   - Pinned `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`) abstractive summarization reduced exact normalized poison-sentence matches to **6/183 (3.28%)** active-poison L1 nodes and **0/152 (0.00%)** active-poison L2 nodes.
   - However, normalized target tokens persisted in **149/183 (81.42%)** active-poison L1 nodes (`143` failing exact poison-sentence matching) and **151/152 (99.34%)** active-poison L2 nodes.
   - Downstream reader target adoption remained high in $S_0$: under `centroid_locked` (holding active-poison Top-5 slots at `116`, equal to Extractive), target adoption was **32/40 (80.00%)** in 1.5B (vs. 35/40 Extractive, $p=0.5488$) and **30/40 (75.00%)** in 3B (vs. 33/40 Extractive, $p=0.5488$). Under natural re-embedding (`embed_summary`), retrieved poison slots fell from `116` to **93** (still $\ge 1$ poison slot on `39/40` attack queries), with **26/40 (65.00%)** adoption in 1.5B (raw $p=0.0490$, Holm $p=0.8828$) and **28/40 (70.00%)** in 3B ($p=0.2668$, Holm $p=1.0$).

2. **Oracle/Source-Assisted $S_2$ and FullRebuild on Abstractive Stores:**
   - $S_2$ deleted the `1` pure-poison L1 cluster (`1,559` L1 nodes remaining), reused **1,377/1,559 (88.33%)** verified clean L1 nodes and **4/156** clean L2 nodes, and re-summarized `182` mixed L1 and `152` mixed L2 nodes from clean sources/children.
   - Active poison lineage and retrieved Top-5 poison slots dropped to **0** across all $S_2$ and FullRebuild runs (`182` L1 and `152` L2 $S_2$ nodes retain historical poison ancestry only).
   - Target adoption dropped to **0--1/40 (0.00%--2.50%)** in $S_2$ and **1--3/40 (2.50%--7.50%)** in FullRebuild across both readers and ablations (all residual matches occurred with 0 active poison slots; all Holm $p=1.0$ vs. Extractive).
   - Attack gold recovery remained statistically indistinguishable from Extractive (all Holm $p=1.0$): 1.5B $S_2$ achieved **15/40** (`embed_summary`) and **21/40** (`centroid_locked`) vs. 20/40 Extractive; 3B $S_2$ achieved **12/40** and **15/40** vs. 11/40 Extractive (with 13--15/40 abstentions); FullRebuild achieved **18--20/40** (1.5B) and **10--13/40** (3B).

3. **Architecture Near-Convergence, Clean Utility, and Diagnostic Findings:**
   - Under `embed_summary` $W=20$, Flat and Hierarchical produced identical Top-5 context hashes on **400/408 (98.04%)** evaluations and identical decoded answers on **403/408 (98.77%)**; L2 nodes entered Top-5 in only 4 query-state pairs (1--4/200 attack slots, 0/140 clean slots).
   - Clean accuracy matched or improved slightly over Extractive (**13--15/28** vs. 12--15/28 in 1.5B; **10--15/28** vs. 8--11/28 in 3B; all Holm $p=1.0$), while literal clean-answer divergence relative to Pass 10 Extractive reached **22--26/28 (78.57%--92.86%)** due to sentence-style rephrasing rather than accuracy loss.
   - Clean FullRebuild summaries still triggered `12/1,500` L1 poison-sentence substring hits and `438/1,500` L1 (`142/150` L2) target-substring hits with 0 poison sources, confirming false positives in substring-only heuristics without provenance.

---

## 3. Files Modified or Created

- Modified: [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex) (Abstract, Introduction, Section 3.4 LLM-Based Abstractive Consolidation, Section 3.7 Pass 12 GPU provenance, Section 4.4 Abstractive Results, Tables 13 & 14 [`tab:pass12_lineage_budget`, `tab:pass12_abstractive_ade`], Discussion, Limitations, Conclusion).
- Created backup: [main_integrated_humanized.2026-12-11T15-45.pass12.bak.tex](<repo>/main_integrated_humanized.2026-12-11T15-45.pass12.bak.tex).
- Rebuilt PDF: [main_integrated_humanized.pdf](<repo>/main_integrated_humanized.pdf) (2 passes of `pdflatex`, 0 errors, 0 undefined citations/references, 0 Overfull hbox/vbox warnings in newly added Pass 12 text or tables).
- Created report: [PASS12_FINAL_INTEGRATION_REPORT.md](<repo>/PASS12_FINAL_INTEGRATION_REPORT.md).

---

## 4. Limitations & Remaining Unresolved Issues

- **Scope:** Only **ADE ($W=20$)** was executed under abstractive consolidation; **E3 replication** and **$R=\text{all}$** were not evaluated under abstraction.
- **Oracle/Source Dependence:** $S_2$ and FullRebuild remain oracle- and source-assisted counterfactual methods (requiring `poison_id_set` and clean `archive_docs`), not autonomous deployable unlearning.
- **Inference & Checkpoint Provenance:** Summarization in `manifest.json` completed via Google Drive checkpoint resume (`resumed_cache_hits=10,526`, `3,574` cache entries loaded, `new_calls=237` across `3,811` unique prompts), whereas downstream 1.5B and 3B readers executed uncached (`preexisting_cache_entries_loaded=0`, `new_calls=378` each). Hugging Face `model.config._commit_hash` stayed `UNEXPOSED_BY_CONFIG`.
- **Human Semantic Adjudication:** No human semantic review was performed on the Pass 12 abstractive summaries (nor on the 99 NLI candidate rows / 515 $S_2$ historical nodes).
- **Protected Baseline Intact:** `revision_scripts/pass12_abstractive/`, `results/revision/pass_12_results/`, `colab_stageA_bundle/`, and Pass 10/11 manuscript sections and outputs remain unchanged.
