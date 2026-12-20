# Pass 9.1: Cache-Provenance Wording and Conclusion Cleanup Report

## 1. Repository State & Protected Files
- **Git Branch & Commit:** `revision` (`c6d0a9589d07226994523801c0a82267a8359b6e`); no commits, pushes, resets, merges, or remote Git operations performed.
- **Pre-Pass 9.1 Backup:** [main_integrated_humanized.2026-12-09T12-32-11.pass9_1.bak.tex](<repo>/main_integrated_humanized.2026-12-09T12-32-11.pass9_1.bak.tex) (`SHA-256: 561DF7599EF6473E6971F93C18C7EED52BD671CDC411DAE30159AF3D29FEBFDB`, `94,680` bytes).
- **Updated Authoritative Manuscript:** [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex) (`SHA-256: EAE5C479430C5ED3F9F8792250F36D55916955DD6FB009914606C509A714747D`, `95,961` bytes).
- **Preserved Pass 9 Deliverables & Competing Manuscripts:**
  - [main_integrated_humanized_pass9.pdf](<repo>/main_integrated_humanized_pass9.pdf) (`3304888C1C84DDD28EF6C5123DA9E9362D90E22BA9039BE427504BBEA41D3302`) — unchanged.
  - [PASS9_MANUSCRIPT_INTEGRATION_REPORT.md](<repo>/PASS9_MANUSCRIPT_INTEGRATION_REPORT.md) (`E9E051D4CFB681A5C3EB621F27F0269CC7F1E024B311A2E89F014A69E449C14B`) — unchanged.
  - [PASS9_NUMERICAL_VALIDATION.csv](<repo>/PASS9_NUMERICAL_VALIDATION.csv) (`4D1E55B8F1D5FA59E2262B839D77140099819BA919BEA3DF528CB4EF0BC3CFF1`) — unchanged.
  - [PASS9_MANUSCRIPT_CHANGES.diff](<repo>/PASS9_MANUSCRIPT_CHANGES.diff) (`FBBC0B2CF9DE6CDC6AE065506527FC87C7A7BA8ED3A3B4BA95E638BCE810FE21`) — unchanged.
  - [paper/main.tex](<repo>/paper/main.tex) (`57D44F16BEE0C864F5AD3BC74399AD111C3F96DCF6BFFF458024F5001AF9EA35`) and [paper/main_integrated.tex](<repo>/paper/main_integrated.tex) (`54A98CFB4EB1FFF8BE646E87FD181650ADFF4EB9E02344A18EFC217E18D5E3D0`) — unchanged.

---

## 2. Provenance & Conclusion Wording Corrections Applied

All 10 edits across [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex) (captured verbatim in [PASS9_1_CHANGES.diff](<repo>/PASS9_1_CHANGES.diff)) are listed below:

1. **Abstract (line 125):** Replaced *"using Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct under pinned Hugging Face revisions"* with *"using cache-backed Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct evaluations keyed to recorded Hugging Face revision identifiers."*
2. **Section 1, Introduction (line 137):** Replaced *"using extractive evaluations and pinned-revision generative readers"* with *"using extractive evaluations and cache-backed generative reader evaluations."*
3. **Section 3.6, Retrieval and Downstream Readers (line 329):** Replaced *"To eliminate checkpoint drift between prior S0/S2 runs and FullRebuild, we re-scored S0, S2, and FullRebuild side by side in a controlled FP16 session ... using resolved Hugging Face commit SHAs"* with wording distinguishing (a) the recorded Tesla T4 Colab environment (`CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Transformers 5.24.1`), intended revision identifiers (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and `aa8e72537993ba99e69dfaafa59ed015b17504d1`), and FP16 greedy-decoding config; (b) `new_calls=0` for both readers because all prompts were served from pre-existing caches; (c) SHA-256 cache-key composition (`model_id`, `revision`, precision, decoding config, rendered prompt); and (d) the fact that these keys document only indexing configuration and do not independently authenticate the original generating checkpoint or generation timestamp.
4. **Section 4.3, RQ3 (line 572):** Replaced *"evaluated FullRebuild (Option B compact clean-only replay) under exact pinned model revisions alongside re-scored S0 and S2"* and *"Re-scoring S0 and S2 under pinned commit..."* with a cache-backed description noting that S0 and S2 outputs indexed under those keys match prior Stage A E3 and ADE Hierarchical Joint $W=20$ counts identically while noting `new_calls=0` and unresolved generation timestamp/checkpoint provenance.
5. **Section 4.3, RQ3 latency sentence (line 574):** Replaced *"On the Tesla T4 GPU under pinned caches (`new_calls=0`), recorded per-query cached latencies..."* with *"For the cached responses stored under those configuration keys (with the final Tesla T4 manifest reporting `new_calls=0`), the recorded per-query metadata averaged..."*
6. **Table 10 (`\label{tab:full_rebuild_w20}`) caption (line 727):** Replaced *"under pinned Qwen2.5 revisions"* with *"using cache-backed Qwen2.5 evaluations."*
7. **Table 10 (`\label{tab:full_rebuild_w20}`) note (line 764):** Replaced *"verified from `pass7_gpu_per_query.json` (`new_calls=0` cached outputs bound by SHA-256 prompt keys to pinned commits)"* with *"from `pass7_gpu_per_query.json`, served from pre-existing caches (`new_calls=0`) whose keys hash the model ID, revision ID, FP16 greedy config, and prompt without independently authenticating the original generation checkpoint or timestamp."*
8. **Table 11 (`\label{tab:full_rebuild_retall}`) note (line 797):** Replaced *"`1.5B` uses pinned SHA `989aa7980e4c`; `3B` uses `aa8e72537993`"* with *"`1.5B` and `3B` report cache-backed outputs (`new_calls=0`) indexed under revision IDs `989aa7980e4c` and `aa8e72537993`, respectively, whose keys do not independently verify original generation provenance."*
9. **Section 6, Limitations (line 832):** Replaced *"the controlled Pass 8 GPU run logged... exact pinned commits ... and prompt-cache entries keyed by SHA-256 over the pinned commits..."* with explicit disclosure that the final Colab execution used a Tesla T4 environment (`CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Transformers 5.24.1`), recorded the intended revision identifiers and FP16 greedy-decoding configuration, reported `new_calls=0` for both readers from pre-existing caches, and that cache keys document indexing configuration rather than independently authenticating the originating checkpoint or generation timestamp. Also noted explicitly that the NLI human-review workbook remains blank alongside the unreviewed 99 exploratory NLI rows and 515 $S_2$ historical-lineage nodes.
10. **Section 7, Conclusion (line 841):** Replaced *"under pinned Qwen2.5 revisions"* with *"in cache-backed Qwen2.5 evaluations"*, and removed *"completed human semantic adjudication,"* from the future-work sentence so it now reads: *"Future work should investigate blind poison detection, paraphrased attack suites, and additional reader families and consolidation models."*

---

## 3. Scope, Numerical Integrity & Verification

- **No numerical or methodological changes:** Zero numerical values in prose, Tables 1–11, or equations were altered; [PASS9_NUMERICAL_VALIDATION.csv](<repo>/PASS9_NUMERICAL_VALIDATION.csv) remains fully valid. Note that existing Section 4.3 (`Stage-A FP16 rerunning` in the prior Stage-A E3 run, line 560) and Section 4.2 (`CrossEncoder` NLI subset rescoring on line 475) refer to earlier pre-Pass 8 experiments and already document unknown Colab revisions where applicable; they were left intact.
- **Manuscript sweep (`Select-String`):** Confirmed zero remaining occurrences in Pass 8 / Pass 9 text of *"re-scored"*, *"side by side"*, *"controlled FP16 session"*, *"controlled Pass 8"*, *"pinned Qwen2.5 revisions"*, *"pinned Hugging Face revisions"*, or *"completed human semantic adjudication"*.
- **Two-pass LaTeX build (`pdflatex -interaction=nonstopmode main_integrated_humanized.tex`, `TEXINPUTS=.;./paper;`):** Exited `0` on both passes (`17` pages, `239,918` bytes), producing [main_integrated_humanized_pass9_1.pdf](<repo>/main_integrated_humanized_pass9_1.pdf) (`SHA-256: 025199E490FDF1ADF72FDB1D99EC08D9477B0646A25090D36E360C48D3C37CBA`). Zero LaTeX errors, zero undefined citations or references, zero duplicate labels, and zero new table/text overflows.
- **Visual PDF verification:** Rendered all `17` pages via `pdftoppm` and visually inspected Pages `1`, `5`, `11`, `14`, `15`, and `16`; all updated passages, Table 10–11 captions/notes, Limitations, and Conclusion render cleanly.

## 4. Remaining Open Issue
- Original generation timestamps and primary checkpoint authentication for the pre-existing Pass 8 prompt-cache entries (`new_calls=0`) remain unresolved from the available execution artifacts and are disclosed consistently throughout the manuscript.
