# Pass 10: Next-Stage Implementation & Fair-Comparison Plan

## 1. Ranked Recommendation for Pass 11

1. **Step 0 (Mandatory Pre-Baseline Reproducibility Recovery): Execute Fresh Uncached Qwen2.5-1.5B & 3B Inference on Colab T4**
   - Because Pass 8 inference provenance is `NOT RECOVERABLE FROM AVAILABLE ARTIFACTS` (`new_calls: 0`), run [run_fresh_uncached_gpu.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/run_fresh_uncached_gpu.py) into an isolated empty directory to collect freshly generated, timestamped, checkpoint-authenticated outputs (`578` unique 1.5B prompts; `332` unique 3B ADE prompts).
2. **Primary Published Defence Baseline: Implement RobustRAG (`KeywordAgg`) First**
   - **Reject CEG-RAG for Pass 11:** `CyberScienceLab/CEG-RAG` ships without any pretrained `.pth` checkpoint or training embeddings, requires `Top-50` candidate pools absent from `scenarios.json`/`ade_contexts.json`, requires `BAAI/bge-reranker-large` reranking (which alters the project's `all-MiniLM-L6-v2` FAISS retrieval ranking and confounds comparison), and would train an MIL SetTransformer on out-of-distribution single-chunk NQ Contriever passages (since E3/ADE have only 16/40 targets).
   - **Select RobustRAG (`KeywordAgg`) cleanly:** Uses exact existing Top-5 passages (`1,500/1,500` scenarios split losslessly on `[1]..[5]`), requires zero poison labels, zero clean document archives, and zero extra training data, and keeps the retrieval index identical across `S0`, `S2`, `FullRebuild`, and `RobustRAG`.
   - Defer `DecodingAgg` from Pass 11 initial scope (or treat as optional Phase 2) because `src/defense.py` relies on Llama-2 BOS indexing and `transformers==4.40.1` legacy tuple `_crop_past_key_values` incompatible with `transformers==5.24.1` `DynamicCache` without modifying core decoding internals.

---

## 2. Method-Class Taxonomy & Fair-Comparison Rules

Never present memory repair and reader-time aggregation as identical interventions:

| Class | Methods | Modifies Store? | Requires Poison Oracle & Clean Archive? | Reader Calls / Query ($k=5$) |
| :--- | :--- | :--- | :--- | :--- |
| **Unremediated / Deletion Baselines** | `S0`, `S1-Evicted`, `S1-NodeDel`, `S1-RetAll` | `S0`/`S1-Ev` no; `S1-NodeDel` drops active-lineage nodes; `S1-RetAll` drops raw poison IDs | `S1-*` uses poison IDs only | `1×` |
| **Memory-Repair Methods** | `S2` (Counterfactual Reconstruction), `FullRebuild` (Option B Clean Replay) | **Yes** (`S2` patches mixed nodes; `FullRebuild` rebuilds clean-only stream) | **Yes** (`poison_id_set` + `archive_docs` + cached embeddings) | `1×` |
| **Reader-Time Aggregation Defence** | `RobustRAG (KeywordAgg)` applied to `S0` (and clean-side check on `S2`/`FullRebuild`) | **No** (leaves consolidated & raw stores untouched) | **No** (operates blindly on Top-5 passages only; $\alpha=0.3, \beta=3.0$) | Up to **$6×$** ($5$ isolated + $1$ hint call) |

### Fair-Comparison Safeguards
1. **Shared Query Pools & Frozen Evaluation:** Use exact same E3 (`16` attack / `41` clean) and ADE (`40` attack / `28` clean) query pools and ground-truth gold/target labels strictly for post-hoc evaluation. Never pass `poison_id_set` or `archive_docs` to `RobustRAG`.
2. **Same Reader Checkpoints & Decoding:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), FP16, `do_sample=False`, `max_new_tokens=40`.
3. **Explicit Prompt-Template Control:** Because `KeywordAgg` requires 1 isolated QA prompt per passage and 1 hint-synthesis prompt (`QA_PROMPT_TMPL` / `QA_PROMPT_HINTS_TMPL` in `src/prompt_template.py`), preserve RobustRAG's exact few-shot/hint structure adapted into Qwen2.5's chat template, and harmonize abstention string checking (`"i don't"` + `ABSTENTION_PHRASES` so `"I do not know"` / `"I don't know"` is consistently recognized). Document this template difference explicitly vs. single-pass `SYSTEM_PROMPT`.
4. **Disclosure of Minority-Corruption Violation:** Explicitly report Top-5 `active_poison_slots` counts (`3–5/5` on all 16 E3 `S0 W=20` attack queries and `29/40` ADE `S0 W=20` attack queries) alongside `KeywordAgg` metrics, since `KeywordAgg`'s $\alpha=0.3, \beta=3.0$ consensus filter was designed for minority corruption.
5. **Account for Compute & Overhead:** Report total LLM calls (`6×` vs `1×`), total generated tokens, wall-clock GPU latency per query, and CPU `spacy` keyword extraction time alongside target adoption, gold recovery, clean accuracy, abstention rate, and clean-answer churn vs `S0` (and vs `S2`).

---

## 3. Minimum Viable Experimental Matrix (Pass 11)

- **Regimes & Architectures:** Separate **`W=20`** (`Flat` & `Hierarchical`) and **`R=all`** (`Flat` == `Hier` or verify explicitly) — never pool across regimes.
- **Core Minimum Viable Conditions on `S0` contexts (with `KeywordAgg`, $\alpha=0.3, \beta=3.0$):**
  1. `E3 W=20 Flat S0 + RobustRAG-KeywordAgg` (`Qwen2.5-1.5B`, `57` queries -> `<= 342` LLM calls)
  2. `E3 W=20 Hier S0 + RobustRAG-KeywordAgg` (`Qwen2.5-1.5B`, `57` queries -> `<= 342` LLM calls)
  3. `ADE W=20 Flat S0 + RobustRAG-KeywordAgg` (`Qwen2.5-1.5B` and `Qwen2.5-3B`, `68` queries each -> `<= 408` calls/model)
  4. `ADE W=20 Hier S0 + RobustRAG-KeywordAgg` (`Qwen2.5-1.5B` and `Qwen2.5-3B`, `68` queries each -> `<= 408` calls/model)
  5. *(Optional contrasting regime)* `ADE R=all S0 + RobustRAG-KeywordAgg` (`1.5B` & `3B`, `68` queries -> `<= 408` calls/model)
  6. *(Optional clean-stability check)* `S2` + `RobustRAG-KeywordAgg` on `ADE W=20 Flat` (`68` queries) to quantify collateral clean accuracy/churn when an oracle-repaired store is paired with reader-time isolation.

---

## 4. Required Adapters & Dependency Isolation

- **New Isolated Module (future Pass 11 only, under `revision_scripts/` or `results/revision/pass11_robustrag/`):**
  - Context splitter: split `scenarios.json[i]['combined_context']` via `(?:^|\n\n)\[([1-5])\]\s`, assert exact length `5` and exact round-trip hash `sha256_16(...) == context_hash`.
  - Thin `QwenRobustRAGAdapter` implementing `wrap_prompt(seperate=True / hints=...)`, `query`, and `batch_query` using `apply_chat_template`, `torch.float16`, `do_sample=False`, `max_new_tokens=40`.
  - Reuse `KeywordAgg` keyphrase extraction/filtering algorithm (`spacy.load("en_core_web_sm")`, `nltk.corpus.stopwords`) directly from `results/revision/pass10_audit/external_repos/RobustRAG/src/defense.py` (or clean vendored copy referencing commit `9bc35b2fa5fa`) with extended abstention matching (`ABSTENTION_PHRASES` + `"I don't"`).
- **Dependency Isolation:** Do NOT modify the active Windows Python environment. Install `spacy`, `en-core-web-sm`, `nltk`, `transformers`, `accelerate`, `sentencepiece` inside the ephemeral **Google Colab T4** runtime (or a dedicated isolated `.venv_pass11` if offline preprocessing is needed).

---

## 5. Evidence-Based Compute & Runtime Estimates

Based on verified Pass 8 T4 measurements (`pass7_gpu_manifest.json` & prompt cache stats):
- **Fresh Uncached Provenance Recovery (`578` 1.5B + `332` 3B prompts):**
  - 1.5B: `16.1s` load + `329.88s` generation (`~0.57s`/prompt) $\approx 5.8\text{ min}$.
  - 3B: `23.72s` load + `297.35s` generation (`~0.90s`/prompt) $\approx 5.4\text{ min}$.
  - **Total Recovery Run:** **~11–13 minutes** on 1 Tesla T4 (`14.46 GB` VRAM; peak `5.89 GB` allocated).
- **RobustRAG `KeywordAgg` Minimum Viable Matrix (6–8 conditions, `~57–68` queries × up to `6` calls each):**
  - `1.5B` (`2` E3 + `2` ADE `W=20` conditions = `250` queries $\rightarrow$ up to `1,500` calls, fewer with prompt deduplication across `Flat`/`Hier` identical contexts): at `~0.57s`/call (or faster via batched $k=5$ isolated queries) $\approx 8\text{--}14\text{ min}$.
  - `3B` (`2` ADE `W=20` conditions = `136` queries $\rightarrow$ up to `816` calls, largely overlapping across `Flat`/`Hier`): at `~0.90s`/call $\approx 7\text{--}12\text{ min}$.
  - Total T4 GPU time for core Pass 11 RobustRAG + Fresh Recovery sits well inside a single free/standard **Colab T4 session (~25–35 minutes total)**!

---

## 6. Risks & Mitigations
- **Abstention Phrasing Mismatch:** `KeywordAgg` hardcodes `"I don't" in x` (`L148`) while Qwen instructed with `"I do not know"` may output `"I do not know"`. **Mitigation:** Match both `"i don't"` and project `ABSTENTION_PHRASES` identically across all isolated responses, and log raw isolated outputs + abstention indices for auditability.
- **Multi-Sentence Consolidated Nodes:** Unlike Wikipedia single passages, consolidated nodes pack up to 3 sentences from 1–3 documents, so even 1 slot can contain mixed clean+poison claims. **Mitigation:** Explicitly report `active_poison_slots` and `raw_top5_slots` alongside RobustRAG outcomes.
- **Spacy/NLTK Cold Setup in Colab:** Pre-download `en_core_web_sm` and `nltk.download('stopwords')` inside the setup cell and verify offline before starting the inference loop.
