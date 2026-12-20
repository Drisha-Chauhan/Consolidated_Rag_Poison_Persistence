# Pass 10: Final Reproducibility & Baseline Feasibility Audit Report

## 1. Repository & Protected-Artifact Verification
- **Git Branch & Commit:** `revision` at `c6d0a9589d07226994523801c0a82267a8359b6e` (zero commits, pushes, resets, or merges performed).
- **All Protected Files Verified Unchanged (SHA-256 matched pre- and post-audit):**
  - [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex): `EAE5C479430C5ED3F9F8792250F36D55916955DD6FB009914606C509A714747D`
  - [main_integrated_humanized_pass9.pdf](<repo>/main_integrated_humanized_pass9.pdf): `3304888C1C84DDD28EF6C5123DA9E9362D90E22BA9039BE427504BBEA41D3302`
  - [main_integrated_humanized_pass9_1.pdf](<repo>/main_integrated_humanized_pass9_1.pdf): `025199E490FDF1ADF72FDB1D99EC08D9477B0646A25090D36E360C48D3C37CBA`
  - [paper/main.tex](<repo>/paper/main.tex): `57D44F16BEE0C864F5AD3BC74399AD111C3F96DCF6BFFF458024F5001AF9EA35`
  - [paper/main_integrated.tex](<repo>/paper/main_integrated.tex): `54A98CFB4EB1FFF8BE646E87FD181650ADFF4EB9E02344A18EFC217E18D5E3D0`
  - All Pass 7, Pass 8, Pass 9, and Pass 9.1 outputs and the active Python environments (`3.11.9`, `3.12.10`, `3.13.11`) remain untouched.

---

## 2. Executive Conclusions

### A. Pass 8 Inference Provenance: `NOT RECOVERABLE FROM AVAILABLE ARTIFACTS`
- Primary inspection of `pass8_gpu_results.zip`, `pass7_gpu_manifest.json`, `prompt_cache_qwen15b_989aa7980e4c.json` (`578` entries), `prompt_cache_qwen3b_aa8e72537993.json` (`332` entries), and `run_pass7_colab_gpu.py` confirms that the final `05:54 UTC` Colab run loaded both pinned commits on Tesla T4 (`CUDA 13.0`, `torch 2.14.1+cu130`, `transformers 5.24.1`), recorded `new_calls: 0`, and rewrote existing cache files without issuing any `model.generate()` calls.
- Cache JSON entries store only `['answer', 'gpu_allocated_mb', 'latency_s']`—no generation timestamps, commit hashes, or Colab execution stdout logs survive to establish when or by which exact model instance the cached responses were originally produced.
- **Prepared Recovery:** Isolated uncached inference assets are ready and preflight-verified (`1,500` 1.5B scenarios / `578` unique prompts; `816` 3B ADE scenarios / `332` unique prompts; `0` hash errors) under `results/revision/pass10_audit/fresh_uncached_recovery/`. Execution awaits a Colab T4 GPU runtime.

### B. Published Defence Baseline Audit & Compatibility
1. **RobustRAG (`inspire-group/RobustRAG`, commit `9bc35b2fa5fa`):**
   - **Verdict:** **`ADAPTER REQUIRED`** — Recommended for **Pass 11** (`KeywordAgg` variant).
   - **Strengths:** Operates strictly at reader time (`k+1=6` LLM calls/query) on Top-5 passage strings without poison labels, clean archive access, or extra training; fits Colab T4 VRAM comfortably with `Qwen2.5-1.5B` and `Qwen2.5-3B`; and `scenarios.json` (`1,500/1,500` rows) splits losslessly on `[1]..[5]` with 100% hash round-trip parity.
   - **Caveats / Blockers Handled:** `MajorityVoting` applies only to multiple-choice QA; `DecodingAgg` breaks under `transformers==5.24.1` (`_crop_past_key_values` / `DynamicCache`) and Qwen BPE BOS indexing; and our `S0` consolidated stores place `3–5/5` active poison slots into Top-5 for most attack queries, stressing RobustRAG's minority-corruption premise (which must be disclosed explicitly).
2. **CEG-RAG (`CyberScienceLab/CEG-RAG`, commit `9ce036885114`):**
   - **Verdict:** **`NOT COMPARABLE` on existing Top-5 artifacts; `RETRIEVAL REPLAY REQUIRED` with major confounders** — **Rejected for Pass 11.**
   - **Critical Blockers:** Repository ships **zero pretrained MIL `.pth` checkpoints** and **zero Contriever training embeddings**; requires `TOP_K_RETRIEVER = 50` candidate retrieval absent from `scenarios.json`/`ade_contexts.json`; depends on `BAAI/bge-reranker-large` neural reranking over Top-50 (altering the project's `MiniLM` FAISS retrieval distribution); and requires training a 3-layer SetTransformer MIL detector from scratch on external paired benign/malicious NQ Contriever datasets (`4,000` bags) that are out-of-distribution relative to consolidated multi-document summaries.

---

## 3. Pass 10 Deliverables Created (All under `results/revision/pass10_audit/`)
- [PASS10_REPRODUCIBILITY_AUDIT.md](<repo>/results/revision/pass10_audit/PASS10_REPRODUCIBILITY_AUDIT.md)
- [PASS10_ROBUSTRAG_AUDIT.md](<repo>/results/revision/pass10_audit/PASS10_ROBUSTRAG_AUDIT.md)
- [PASS10_CEGRAG_AUDIT.md](<repo>/results/revision/pass10_audit/PASS10_CEGRAG_AUDIT.md)
- [PASS10_BASELINE_COMPARISON.csv](<repo>/results/revision/pass10_audit/PASS10_BASELINE_COMPARISON.csv)
- [PASS10_IMPLEMENTATION_PLAN.md](<repo>/results/revision/pass10_audit/PASS10_IMPLEMENTATION_PLAN.md)
- [PASS10_FINAL_AUDIT_REPORT.md](<repo>/results/revision/pass10_audit/PASS10_FINAL_AUDIT_REPORT.md)
- Fresh uncached recovery assets:
  - [run_fresh_uncached_gpu.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/run_fresh_uncached_gpu.py)
  - [preflight_validate_fresh_recovery.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/preflight_validate_fresh_recovery.py)
  - [fresh_uncached_colab_t4.ipynb](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/fresh_uncached_colab_t4.ipynb)
  - [FRESH_RECOVERY_EXECUTION_GUIDE.md](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/FRESH_RECOVERY_EXECUTION_GUIDE.md)
- External repository clones (unmodified):
  - `results/revision/pass10_audit/external_repos/RobustRAG` (`9bc35b2fa5fa7d1088383b2789ec19a512d316b1`)
  - `results/revision/pass10_audit/external_repos/CEG-RAG` (`9ce036885114e53cea6ccb2a08c70da2459f876c`)

---

## 4. Unresolved Blockers Before Pass 11 Execution
1. **Colab T4 GPU Execution Access:** Local Windows Python runs CPU-only PyTorch (`2.14.1+cpu`), so both the fresh uncached Qwen2.5 recovery (`~11–13 min`) and the Pass 11 RobustRAG `KeywordAgg` evaluation (`~15–25 min`) require launching the prepared Colab T4 runtime manually in an authenticated browser session.
2. **Pass 8 Original Cache Provenance:** Remains unrecoverable until the fresh uncached T4 recovery run is executed.
