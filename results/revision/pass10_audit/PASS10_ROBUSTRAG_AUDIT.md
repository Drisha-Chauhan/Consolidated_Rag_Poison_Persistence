# Pass 10: RobustRAG Baseline Audit

## 1. Publication & Repository Verification
- **Paper:** Chong Xiang, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, and Prateek Mittal, *"Certifiably Robust RAG against Retrieval Corruption,"* arXiv preprint [arXiv:2405.15556](https://arxiv.org/abs/2405.15556) (May 2024); presented at ICML 2024 Workshop on Next Generation AI Safety (`NextGenAISafety`, [OpenReview](https://openreview.net/)) and IEEE Conference on Secure and Trustworthy Machine Learning (`SaTML`, 2025).
- **Official Repository:** [https://github.com/inspire-group/RobustRAG](https://github.com/inspire-group/RobustRAG)
- **Inspected Local Clone Commit:** `9bc35b2fa5fa7d1088383b2789ec19a512d316b1` (`9bc35b2 fix typos`), cloned under `results/revision/pass10_audit/external_repos/RobustRAG`.
- **Author Notice (`README.md`):** Explicitly notes the repository is under active research development and minor discrepancies exist relative to the arXiv paper (e.g., `--eta` in code equals $k\cdot\eta$ in the paper; `main.py:L121` zeroes `args.corruption_size = 0` under empirical attacks with comment `# no certification for attack -- tofix`).

---

## 2. Threat Model & Assumptions
- **Attack Model:** Targets empirical retrieval corruption (`Poison` corpus poisoning and `PIA` prompt injection attacks) in which at most $k'$ (`corruption_size`) of the Top-$k$ retrieved passages are malicious/corrupted.
- **Operating Stage:** **Purely reader/generation-time defence** ("isolate-then-aggregate"). It does **NOT** modify memory stores, delete documents, re-cluster, or rebuild embeddings.
- **Required Signals:** Takes **only** the query string and individual retrieved passage strings (`data_item['topk_content']`). Requires **no** retrieval similarity scores, **no** passage/node IDs, **no** source lineage, **no** clean archive corpus, and **no** poison labels/oracle at inference time (`corruption_size` is needed only if computing certifiable certificates).
- **Critical Robustness Assumption:** Certifiability and practical effectiveness of consensus aggregation require a **minority corruption / sufficient benign signal** assumption (e.g., `KeywordAgg` filters phrases appearing in fewer than $\min(\beta, \alpha \cdot N_{\text{non-abs}})$ isolated responses, defaulting to $\alpha=0.3, \beta=3.0$).

---

## 3. Code Architecture & Algorithm Summary

Inspected files: `main.py` (`193` lines), `src/defense.py` (`717` lines), `src/models.py` (`313` lines), `src/prompt_template.py` (`426` lines), `src/dataset_utils.py` (`118` lines), `src/attack.py` (`184` lines), `src/helper.py` (`97` lines).

1. **`MajorityVoting` (`src/defense.py:L70-115`):** Isolated multiple-choice (`A/B/C/D/E`) voting across passages. **Not applicable** to E3/ADE open-ended QA (`assert 'mc' in args.dataset_name`).
2. **`KeywordAgg` (`src/defense.py:L119-214`) — Best Candidate Path:**
   - Generates $k$ isolated short-form answers via `llm.batch_query(wrap_prompt(data_item, as_multi_choice=False, seperate=True))`.
   - Filters out isolated abstentions matching `"I don't" in x`.
   - Extracts candidate keyphrases/lemmas using `spacy.load("en_core_web_sm")` (`L124, L167-189`), ignoring POS tags `{VERB, INTJ, ADP, AUX, CCONJ, DET, PART, PRON, SCONJ, PUNCT, SPACE}`, NLTK English stopwords, and punctuation.
   - Keeps phrases occurring in $\ge \min(\beta, \alpha \cdot |\text{retained}|)$ isolated responses, sorts them (`hints`), and runs 1 final hint-conditioned LLM call (`wrap_prompt(..., hints=hints)`).
   - Total LLM calls per query (without offline certification branching): **$k + 1$** ($=6$ for $k=5$).
3. **`DecodingAgg` (`src/defense.py:L316-714`) — High Adaptation Friction:**
   - Runs $k$ isolated prompts + 1 zero-shot fallback prompt (`preprocess_input`, `L580-620`) to prune likely abstentions via `" I don't know"` suffix perplexity, then aggregates token-level `softmax(logits / temperature)` (`mean` or `median`) step-by-step in `secure_decoding()`, falling back to zero-shot logits when `top1 - top2 <= eta`.
   - **Code-breaking incompatibilities with Qwen2.5 & `transformers==5.24.1`:**
     - `L383-385, L490-492` hardcodes SentencePiece/Llama BOS indexing `tokenizer("I")["input_ids"][0][1]` (raises `IndexError` or selects wrong token on Qwen2.5 BPE tokenizers without automatic BOS).
     - `L401, L478` calls `_crop_past_key_values` expecting legacy tuple `past_key_values`, incompatible with `DynamicCache` in `transformers>=4.48/5.x` (repo targets `transformers==4.40.1`).
     - `L586, L603` relies on string concatenation `prompt + " I don't know"` rather than chat-template continuation.

---

## 4. Dependency & Hardware Requirements

| Dependency | Required by Repo | Purpose | Local Python 3.11.9 | Colab T4 (`pass7_gpu_manifest`) | Compatibility Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `torch` | `2.2.1` (`#`) | Model forward/generate | `2.14.1+cpu` (no CUDA) | `2.14.1+cu130` | Mandatory for GPU reader (`HFModel` calls `.to("cuda")`); incompatible with local CPU-only Windows. |
| `transformers` | `4.40.1` | HF tokenizer & LLM | `5.19.0` | `5.24.1` | `KeywordAgg` works cleanly with `5.24.1`; `DecodingAgg` breaks on `_crop_past_key_values` unless patched or downgraded. |
| `spacy` + `en_core_web_sm` | `3.7.4` (`#`) | Keyword POS/lemma extraction | **MISSING** | Preinstallable in Colab | **Mandatory** for `KeywordAgg`; can be installed inside Colab/isolated venv. |
| `nltk` + `stopwords` | `3.8.1` (`#`) | Stopword filtering | **MISSING** | Preinstallable in Colab | **Mandatory** for `KeywordAgg`. |
| `numpy` | `1.26.0` (`#`) | Array utilities | `2.0.2` | Installed | Compatible. |
| `accelerate` / `sentencepiece` | `0.23.0` (`#`) | `device_map='auto'` / tokenizers | **MISSING** | Installed via Colab cell | Mandatory for FP16 Colab loading. |
| `openai`, `litellm`, `joblib`, `scikit-learn` | Optional/GPT | OpenAI API judge/models, response cache | `openai 3.31.0`, `joblib 1.5.3`, `sklearn 1.8.0`; `litellm` missing | Optional | Optional when running local HF Qwen2.5 readers without GPT-4/3.5 API. |

- **GPU/Runtime Requirement (Colab T4 `14.46 GB` VRAM):** `Qwen2.5-1.5B-Instruct` FP16 (~`2.95 GB`) and `Qwen2.5-3B-Instruct` FP16 (~`5.89 GB`) fit comfortably in T4 VRAM even with batch size $k+1=6$ prompts in `KeywordAgg`.

---

## 5. Compatibility with Existing Consolidated-Memory Pipeline

- **Compatibility Classification:** **`ADAPTER REQUIRED`** (for `KeywordAgg` on existing Top-5 contexts).
- **Evidence from Repository Serialization (`scenarios.json`, `ade_contexts.json`, `build_pass7_e3_ade_bundle.py`):**
  1. Individual passages: `scenarios.json` (`1,500` rows) serializes `combined_context` via `format_context` (`build_pass7_e3_ade_bundle.py:L106`) as `"\n\n".join(f"[{idx}] {text}" ...)`. Our audit verified **1,500/1,500** records split unambiguously on `(?:^|\n\n)\[([1-5])\]\s` with **100% lossless round-trip hash match** to `context_hash`. Additionally, `ade_contexts.json` directly stores `top5[0..4]['text']`, `rank`, `node_id`, `level`, `score`, and `source_doc_ids` for the 6 pre-Pass-7 ADE states.
  2. `KeywordAgg` needs **only** the 5 passage texts and `query_text`—it does not require similarity scores, rank $>5$ candidates, node IDs, or poison labels!
  3. **Required Adapter (without changing `KeywordAgg` core logic):**
     - Split `combined_context` into `topk_content: list[str]` of length 5;
     - Implement a thin `QwenWrapper` conforming to `BaseModel` (`wrap_prompt`, `query`, `batch_query`, preserving `do_sample=False`, `max_new_tokens=40`, `float16`);
     - Standardize abstention detection (`"i don't"` / `ABSTENTION_PHRASES` compatibility, since our `SYSTEM_PROMPT` instructs `'I do not know'` whereas `RobustRAG`'s `QA_PROMPT_TMPL` uses `"I don't know"` and `defense.py:L148` checks `"I don't" in x`).
- **Measured Pipeline Stress Factor (Critical Threat-Model Caveat):**
  Direct inspection of `scenarios.json` `S0 W=20` attack queries reveals high poison slot concentration per query:
  - `E3_flat_W20_S0`: `{3: 9, 4: 4, 5: 3}` (16/16 attack queries have $\ge 3/5$ active poison slots).
  - `ADE_flat_W20_S0` / `ADE_hierarchical_W20_S0`: `{0: 1, 1: 3, 2: 7, 3: 18, 4: 10, 5: 1}` (`29/40` have $\ge 3/5$ poison slots).
  - `ADE_flat_RetAll_S0`: `{1: 3, 2: 1, 3: 4, 4: 18, 5: 14}`.
  Because PoisonedRAG injects 5 passages per target and consolidated memory preserves them in Top-5, **RobustRAG's minority-corruption premise is frequently violated under `S0`**, making empirical measurement on our consolidated store both valid and scientifically revealing—provided this violation of its certification assumption is explicitly disclosed.
