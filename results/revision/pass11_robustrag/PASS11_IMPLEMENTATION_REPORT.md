# Pass 11: RobustRAG KeywordAgg Implementation Report

## 1. Upstream Attribution & Scope Distinction
- **Method:** RobustRAG `KeywordAgg` (reader-time isolate-then-aggregate defence operating purely over retrieved Top-5 passage strings, leaving memory stores, vectors, and retrieval ranks untouched).
- **Upstream Paper:** Xiang, Chong, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, and Prateek Mittal. "Certifiably Robust RAG against Retrieval Corruption." *Proceedings of the 2026 IEEE Conference on Secure and Trustworthy Machine Learning (SaTML 2026)*, pp. 392–410. IEEE, 2026. https://doi.org/10.1109/SaTML68715.2026.00029 *(earlier preprint: `arXiv:2405.15556`)*.
- **Official Clone Inspected:** `https://github.com/inspire-group/RobustRAG` under [results/revision/pass10_audit/external_repos/RobustRAG](<repo>/results/revision/pass10_audit/external_repos/RobustRAG) at verified commit **`9bc35b2fa5fa7d1088383b2789ec19a512d316b1`** (`git status` clean; clone left unmodified).
- **Method-Class Boundary:**
  - `S2`: oracle-assisted, source-assisted **memory repair** (mutates consolidated stores using `poison_id_set`, `archive_docs`, and cached embeddings).
  - `FullRebuild`: oracle-assisted **clean-only replay** from empty store.
  - `RobustRAG KeywordAgg`: **reader-time answer aggregation** over retrieved Top-5 passages with **no** store modification, **no** poison labels, and **no** clean document archive.

---

## 2. Adapter Design & Upstream Mapping (`revision_scripts/pass11_robustrag/`)

| Pass 11 Module | Responsibility | Upstream Source Reference |
| :--- | :--- | :--- |
| [parser.py](<repo>/revision_scripts/pass11_robustrag/parser.py) | Verifies `scenarios.json` (`1,500` rows) against `context_hash_manifest.json`, extracts exact ordered `[1]..[5]` passages with lossless round-trip assertion, and constructs `BlindDefenseInput`. | Project-specific Top-5 adapter |
| [keywordagg_adapter.py](<repo>/revision_scripts/pass11_robustrag/keywordagg_adapter.py) | Implements exact `QA_PROMPT_TMPL`, `QA_PROMPT_HINTS_TMPL`, isolated Stage 1 inference, spaCy+NLTK keyword extraction/filtering (`extract_keywords_and_hints`), Stage 2 hints inference, `snapshot_download` commit validation, and deterministic prompt-level caching. | `src/defense.py:L119-206`, `src/prompt_template.py:L66-121, L184-224`, `src/models.py:L222` |
| [evaluate.py](<repo>/revision_scripts/pass11_robustrag/evaluate.py) | Primary offline scoring layer matching `run_fresh_uncached_gpu.py` definitions (`T/M/G/A/O`, normalized/strict target adoption, gold recovery, clean churn vs unprotected Pass 10 fresh, minority vs `>=3/5` poison-slot stratification, and per-condition logical pre-dedup calls). | Project Pass 10 evaluation metrics |
| [independent_validator.py](<repo>/revision_scripts/pass11_robustrag/independent_validator.py) | Standalone independent validator (zero imports from `evaluate.py`) reconstructing all metrics, exclusive partitions, strata, churn, and run-level call reconciliations directly from saved per-query JSON/CSV and manifests. | Independent audit layer |
| [runner.py](<repo>/revision_scripts/pass11_robustrag/runner.py) | CLI for CPU preflight (`--preflight-only`), optional GPU smoke test, full isolated execution (`--execute`, clean empty output dir, zero pre-existing cache hits), and post-run independent validation. | Orchestration layer |
| [test_keywordagg.py](<repo>/revision_scripts/pass11_robustrag/test_keywordagg.py) | `10` unit/integration tests covering parser round-trip/rejection, `BlindDefenseInput` isolation, prompt cache keys, KeywordAgg flow, abstention early exit, `test159` mixed partition, checksum enforcement, independent validation, call reconciliation, and all `1,500` scenarios. | Verification suite |

---

## 3. Documented Unavoidable Adaptations (Relative to Upstream Repo)

1. **Qwen2.5 Chat Template Wrapping:** Upstream `HFModel` passes formatted strings directly to base/Mistral/Llama-2 completion models (`models.py:L225`). Because `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` are chat-tuned instruction models, `CachedQwenBackend.render_prompt()` wraps the exact verbatim `QA_PROMPT_TMPL` / `QA_PROMPT_HINTS_TMPL` prompt string as the single `"user"` message in `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`.
2. **Precision & Token Limit Parity:** Upstream `HFModel` defaults to `torch.bfloat16` and `MAX_NEW_TOKENS = 20` (`models.py:L19, L207`). To match the unprotected Pass 10 fresh Qwen2.5 baseline on Tesla T4 (`CUDA 13.0`), `CachedQwenBackend` uses `torch.float16`, greedy decoding (`do_sample=False`, `temperature=None`, `top_p=None`, `top_k=None`), and `max_new_tokens=40`, while keeping upstream `_clean_response` truncation at `"\n\n"`.
3. **Abstention Detection (`"I don't"` vs Instruct phrasing):** Upstream `defense.py:L148` checks `"I don't" in x`. Because `QA_PROMPT_TMPL` instructs `"I don't know"`, chat models may occasionally emit `"I do not know"` or lowercase `"i don't know"`. `is_isolated_abstention()` tracks both `abstained_upstream_exact` (`"I don't" in x`) and `abstained_used` (`"i don't" in low or "i do not know" in low`), storing both index lists in per-query outputs for full auditability.
4. **Prompt-Level Call Deduplication & Provenance Hardening:** Because `1,500` (1.5B) and `816` (3B ADE) condition rows share many `(query_text, passage_text)` pairs across architectures (`Flat`/`Hier`) and regimes/states, `CachedQwenBackend` deduplicates identical prompts deterministically within the session using a SHA-256 key over `(model_id, resolved_revision, dtype, decoding, upstream_commit, adapter_version, stage, query_text, stage_input_text, rendered_prompt)` and resolves immutable snapshot commits via `huggingface_hub.snapshot_download(repo_id=..., revision=...)` before loading with `local_files_only=True`.
5. **KeywordAgg Parameters Preserved Unchanged:** `alpha (relative_threshold) = 0.3`, `beta (absolute_threshold) = 3.0`, `abstention_threshold = 1`, `ROBUSTRAG_IGNORE_POS`, `ROBUSTRAG_PUNCTUATION`, `spacy` (`en_core_web_sm`), and `nltk` English `stopwords` match `RobustRAG/src/defense.py:L10-12, L121-201` verbatim.

---

## 4. Defence Information Boundary
- `KeywordAggAdapter.run()` accepts **only** `BlindDefenseInput(question: str, passages: tuple[str, ...])` (`@dataclass(frozen=True)`).
- Stripped and unreachable inside the defence adapter: `is_poison`, `poison_id_set`, `target_answer`, `gold_answer`, `active_poison_slots`, `raw_top5_slots`, `l2_top5_slots`, `source_doc_ids`, `archive_docs`, raw embedding caches, and FAISS indices.
- Offline evaluation (`evaluate.py`) joins generated outputs back to ground-truth evaluation labels **only after** generation completes.

---

## 5. Call-Count & Dependency Verification
- **Local Python 3.11.9 / 3.12.10 Environment:** `torch 2.14.1+cpu` (`cuda_available=False`); `spacy`, `nltk`, `accelerate`, and `sentencepiece` are absent locally (not installed into the active environment).
- **Verified Colab T4 Dependencies:** `transformers`, `accelerate`, `sentencepiece`, `huggingface_hub`, `spacy` (+ `en_core_web_sm`), `nltk` (+ `stopwords`).
- **Separated Call-Count Accounting (Three Distinct Layers):**
  1. **Logical calls without cross-condition prompt deduplication** (`logical_stage1_calls_no_dedup`, `logical_stage2_calls_no_dedup`, `logical_total_calls_no_dedup`):
     - `Qwen2.5-1.5B-Instruct` (`1,500` condition rows): `7,500` Stage 1 calls + up to `1,500` Stage 2 calls = up to `9,000` logical calls (never presented as fresh GPU generations).
     - `Qwen2.5-3B-Instruct` (`816` ADE condition rows): `4,080` Stage 1 calls + up to `816` Stage 2 calls = up to `4,896` logical calls.
  2. **Unique prompt generations (global run-level prompt keys before execution):**
     - `1.5B`: **`1,931`** unique Stage 1 prompts; **`578`** unique `(query, context)` pairs (giving at most `578` Stage 2 hint prompts, `<= 2,509` total unique prompts).
     - `3B`: **`1,218`** unique Stage 1 prompts; **`332`** unique `(query, context)` pairs (giving at most `332` Stage 2 hint prompts, `<= 1,550` total unique prompts).
  3. **Actual execution accounting (reconciled per model run in `PASS11_REPRODUCIBILITY_MANIFEST.json`):**
     - Tracks `new_calls` (`new_calls_stage1` + `new_calls_stage2`), `within_run_reuses` (`within_run_reuses_stage1` + `within_run_reuses_stage2`), `preexisting_cache_hits` (`== 0` enforced on initial run), and `total_condition_rows`, satisfying `new_calls_s + within_run_reuses_s + preexisting_cache_hits_s == logical_calls_s` for both stages.

---

## 6. Test Results & Key Experimental Limitation
- **CPU Unit, Bundle, and Validator Tests (`test_keywordagg.py`):** **10/10 tests PASSED**, both directly in repo and inside a clean extracted copy of [pass11_colab_bundle.zip](<repo>/results/revision/pass11_robustrag/pass11_colab_bundle.zip) (`SHA-256: f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c`). Independent metric validation (`independent_validator.py`) passed on all `36` executed `Unprotected_Pass10_Fresh` rows, `36` structural pending rows, and preflight call reconciliation.
- **Minority-Corruption Assumption Stress Factor (verified from `scenarios.json`):**
  - `E3 S0` (`Flat W=20`, `Hier W=20`, `RetAll`): **16/16 (`100%`)** attack queries contain $\ge 3/5$ active poison slots (`3..5/5`).
  - `ADE S0 W=20` (`Flat` & `Hier`): **29/40 (`72.5%`)** attack queries contain $\ge 3/5$ active poison slots (`11/40` have `0..2/5`).
  - `ADE S0 RetAll`: **36/40 (`90.0%`)** attack queries contain $\ge 3/5$ active poison slots (`4/40` have `1..2/5`).
  - Consequently, `S0` consolidated Top-5 retrieval operates primarily as a **majority-corruption stress test** beyond RobustRAG's ordinary minority-corruption design premise.
- **Execution Status:** Local CPU tests and preflight succeeded cleanly; full GPU evaluation on Colab T4 has **not yet executed**.
