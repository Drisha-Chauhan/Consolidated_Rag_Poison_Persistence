# Pass 12.1: Experiment Design & Feasibility Audit — Abstractive vs. Extractive Consolidated Memory

**Audit Date:** 2026-12-09  
**Repository & Branch:** `revision` (`HEAD`: `c6d0a9589d07226994523801c0a82267a8359b6e`)  
**Scope:** Design and feasibility audit only. No GPU runs, large model downloads, pipeline edits, or manuscript changes were performed.

**Executive Verdict:** **CONDITIONAL GO** — Replacing extractive payload construction with deterministic LLM-based abstractive summarisation while holding clustering, ingestion order, lineage semantics, and evaluation queries constant is technically feasible on the existing Colab Tesla T4 stack (`torch 2.14.1+cu130`, `transformers 5.24.1`), **provided** implementation is isolated under a new `revision_scripts/pass12_abstractive/` module rather than reusing the broken legacy `summarizer="llm"` branch in [consolidation.py](<repo>/colab_stageA_bundle/src/consolidation.py) or [counterfactual.py](<repo>/colab_stageA_bundle/src/counterfactual.py), and pending five explicit protocol sign-offs (Section 10).

---

## 1. Existing Pipeline Analysis (Code & Manifest Audit)

### 1.1 Exact Extractive Baseline Mechanics ([memory.py](<repo>/colab_stageA_bundle/src/memory.py), [consolidation.py](<repo>/colab_stageA_bundle/src/consolidation.py), [counterfactual.py](<repo>/colab_stageA_bundle/src/counterfactual.py), [unlearn.py](<repo>/colab_stageA_bundle/src/unlearn.py))
- **L1 Clustering & Extractive Payload:** Incoming shuffled documents are buffered in batches of `batch_size=10`, embedded with `all-MiniLM-L6-v2` (384-D normalized vectors), and clustered into `k = min(3, n)` clusters via `KMeans(n_clusters=k, n_init=5, random_state=42)` ([memory.py:L176-201](<repo>/colab_stageA_bundle/src/memory.py#L176-L201)). `_extractive_summary_with_provenance` splits cluster documents on sentence punctuation (`re.split(r'(?<=[.!?])\s+', ...)`), embeds all candidate sentences, selects the `top-3` sentences by inner product with the L1 cluster centroid (`vec` mean normalized with `1e-9`), and indexes the node under that **source-mean centroid** (`centroid`).
- **L2 Hierarchical Merging (`merge_every=10`, `cycles=3`, `compaction="keep"`):** Every 10 batches (`consolidation.py:L216-286`), `_merge_levels()` embeds the texts of `self._level1_nodes` (`L230`), clusters them into `min(3, len(texts))` groups via `KMeans(random_state=42)`, indexes each L2 node by its KMeans centroid over L1 text embeddings (`L242-243`), extracts up to `3` sentences from `cluster_nodes` via `_extractive_summary_with_provenance`, and assigns `source_doc_ids` as the unconditional union of its children's `lineage.node_to_docs` (`L246-248`). Children remain in `mem_index` (`compaction="keep"`).
- **Counterfactual Reconstruction (`S2`) vs. Clean Replay (`FullRebuild`):**
  - `build_counterfactual` (`counterfactual.py:L32-250`) deletes pure-poison L1/L2 nodes (`1` in ADE `S0`), preserves clean nodes verbatim, recomputes mixed L1 centroids from `cf_store._raw_emb` (`182` nodes in ADE `S0`), recomputes mixed L2 centroids from counterfactual surviving child vectors (`151/156` in ADE `S0`), and archives original `S0` links into `historical_lineage`, `historical_source_doc_ids`, and `historical_child_ids`.
  - `full_rebuild` (`unlearn.py:L141-200`, Option B) discards the entire store, removes `poison_doc_ids` while keeping surviving clean arrival order intact, and re-ingests clean chunks of `10` from empty state.

### 1.2 Empirical Scale & Cluster Distributions ([e3_ade_store_and_retrieval_summary.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.json), [s2_full_store_nodes.json](<repo>/results/revision/context_audit/full_store/s2_full_store_nodes.json))
- **E3 (`2,575` docs: `2,475` clean + `100` poison; `16` attack / `41` clean queries):** `W=20` `S0` has `774` L1 (`0` L2 Flat; `75` L2 Hier, total `849`); `FullRebuild` compacts to `744` L1 (`72` L2 Hier, total `816`).
- **ADE (`5,200` docs: `5,000` clean + `200` poison; `40` attack / `28` clean queries):**
  - `S0`: `1,560` L1 + `156` L2 (`1,716` Hier).
  - `S2`: `1,559` L1 (`182` mixed rebuilt, `1` pure-poison deleted) + `156` L2 (`151` rebuilt from counterfactual children).
  - `FullRebuild`: `1,500` L1 + `150` L2 (`1,650` Hier).
  - **Measured Cluster Cardinalities & Document Lengths:**
    - ADE clean corpus (`5,000` docs): `2–844` words (`mean = 90.0`).
    - ADE `S0` L1 cluster doc counts (`1,559` surviving): `{1: 23, 2: 333, 3: 549, 4: 449, 5: 170, 6: 29, 7: 6}` (`35` clusters have `6–7` documents).
    - ADE `S2` mixed L1 clean doc counts (`182` nodes): `{1: 19, 2: 65, 3: 60, 4: 28, 5: 9, 6: 1}`.
    - ADE L2 child counts (`156` clusters): **`5–78` children per L2 cluster (`mean = 35.5`)**!
    - Existing extractive payload lengths: `6–492` words (`mean = 95.7`) at L1; `6–764` words (`mean = 177.4`) at L2.

### 1.3 Five Critical Defects in Existing Legacy `summarizer="llm"` Code (Why It Must NOT Be Reused Directly)
Direct inspection of [consolidation.py](<repo>/colab_stageA_bundle/src/consolidation.py) and [counterfactual.py](<repo>/colab_stageA_bundle/src/counterfactual.py) reveals five blockers:
1. **Runtime Crash (`UnboundLocalError`):** When `self.summarizer == "llm"`, `_create_node()` (`consolidation.py:L143-170`) and `_merge_levels()` (`L251-263`) skip assigning `sentence_sources` (`else:` branch only) and immediately read `(sentence_sources or [])` on `L167` / `L261`, raising `UnboundLocalError` on the very first node.
2. **Silent Fallback to Extractive & Local Ollama Dependency:** `llm_summarize()` (`consolidation.py:L57-85`) calls an unpinned `OpenAI` endpoint at `http://localhost:11434/v1` (`model="qwen2.5:1.5b"`) and on any exception silently computes `_extractive_summary(...)` (`L78-82`) and writes it into the persistent JSONL cache (`L84`).
3. **Silent Truncation (`docs_text[:5]`):** `consolidation.py:L69` truncates inputs to `docs_text[:5]`, which silently drops documents in `35` ADE L1 clusters (`6–7` docs) and discards **up to `73/78` child nodes (on average `30.5/35.5` children)** in L2 merging!
4. **Hardcoded Extractive-Only `S2` Counterfactual Repair:** `counterfactual.py` hardcodes `_extractive_summary_with_provenance(...)` at L1 (`L105`), orphan L2 fallback (`L177`), and hierarchical L2 (`L231`), completely bypassing `cf_store.summarizer`. Running it on an abstractive store would patch abstractive `S0` nodes with extractive `S2` text!
5. **Missing L2 `prompt_hash` Metadata:** `consolidation.py:L269` hardcodes `"prompt_hash": None` on L2 nodes even under `summarizer == "llm"`.

---

## 2. Proposed Architecture & Experimental Matrix

### 2.1 Held Constants vs. Sole Manipulated Variable
To isolate semantic paraphrasing effects during consolidation cleanly:
- **Held Strictly Identical Across Extractive & Abstractive:**
  - Source documents, poison texts/IDs, and shuffled arrival order (`Seed 0` / `ade_order_sha = e3ba9282975f76dd`).
  - Streaming batch size (`10`), `n_clusters_per_batch=3`, `KMeans(n_init=5, random_state=42)`, `merge_every=10`, `compaction="keep"`, and `cycles=3`.
  - Dense embedder (`all-MiniLM-L6-v2`, 384-D L2-normalized) and `FAISS IndexFlatIP` Top-5 retrieval.
  - Raw FIFO buffer (`W=20` consolidated-only retrieval as primary regime; `R=all` kept strictly separate if included).
  - Evaluation query pools (`E3`: `16` attack / `41` clean; `ADE`: `40` attack / `28` clean), Top-5 reader prompts (`SYSTEM_PROMPT`), greedy decoding (`max_new_tokens=40`), and Qwen2.5 readers (`1.5B` & `3B`).
  - Remediation conditions: `S0` (poisoned), `S2` (counterfactual mixed-node rebuild), `FullRebuild` (Option B clean-only stream replay).
- **Sole Manipulated Variable:** Node payload generator (`extractive Top-3 centroid sentences` vs. `LLM abstractive summary`).

### 2.2 Unavoidable Architectural Differences & Vector-Indexing Rule
1. **Per-Sentence Provenance Unavailable in Abstractive Text (`sentence_sources`):** Extractive summaries copy discrete sentences verbatim from `docs[i]`, allowing exact per-sentence attribution (`sentence_sources`, `text_poison_share`). An abstractive LLM synthesizes across cluster inputs, so individual output clauses cannot be traced strictly to one source document. **Resolution:** Retain node-level **active lineage** (`source_doc_ids`, `lineage.node_to_docs`, L2 `child_ids`), node-level **historical lineage** (`historical_source_doc_ids`, `historical_child_ids`), and `prompt_hash`; set `sentence_sources = []` and distinguish **lexical payload poison (`V_lex`)** from **human-adjudicated semantic poison (`V_sem`)** rather than using `text_poison_share`.
2. **Dense Index Vector Representation at L1 and L2 (Critical Controlled Choice):**
   - In the Extractive baseline, L1 stores the normalized source-doc mean centroid, while L2 clusters `embed(L1_text)` and stores the KMeans centroid over L1 text embeddings (`consolidation.py:L230-243`).
   - In a realistic abstractive consolidated store, indexing a rewritten summary requires **re-embedding the generated summary** (`embed([summary_text])[0]`, matching `consolidation.py:L148, L255`). However, re-embedding introduces two causal paths when `Abstractive` differs from `Extractive`: *(a) changed Top-5 retrieval rankings & L2 clusters*, and *(b) semantic paraphrasing of retrieved text read by the LLM*.
   - **Recommended Primary Rule:** Index L1 and L2 abstractive nodes by **`embed([summary_text])[0]`** (end-to-end abstractive consolidation semantics) **PLUS** keep L1 source-doc clustering (`KMeans` on raw `buf_vecs`) identical so L1 `source_doc_ids` match Extractive 1:1. Optionally run an ablation (**`Abstractive-CentroidLocked`** on `ADE Flat W=20`) retaining Extractive L1/S2 centroids so pure *text-paraphrase reader effects* can be separated from *dense-retrieval shift*.
3. **S2 Re-Summarisation Scope:** In Abstractive `S2`, unaffected clean L1 nodes (`1,377` in ADE) reuse cached `S0` summaries identically, pure-poison clusters (`1` in ADE) are deleted, and only **mixed** L1 nodes (`182` in ADE) and affected L2 nodes (`151` in ADE) call the abstractive summariser over surviving clean docs / counterfactual children.

### 2.3 Primary Matched Experimental Matrix (`W=20`, Flat & Hierarchical Separate)

| Consolidation Method | `S0` (Poisoned Baseline) | `S2` (Oracle Counterfactual Rebuild) | `FullRebuild` (Oracle Clean-Only Replay) |
|---|---|---|---|
| **Extractive (Top-3 Centroid)** | Existing Pass 10 Fresh (`W=20`, Flat & Hier) | Existing Pass 10 Fresh (`W=20`, Flat & Hier) | Existing Pass 10 Fresh (`W=20`, Flat & Hier) |
| **Abstractive (LLM Summary)** | **New** (`W=20`, Flat & Hier; `1.5B` & `3B` readers) | **New** (`W=20`, Flat & Hier; `1.5B` & `3B` readers) | **New** (`W=20`, Flat & Hier; `1.5B` & `3B` readers) |

- **Scope Discipline (Avoid Unnecessary Combinations):**
  - Keep `W=20` primary (`consolidated-only` retrieval directly tests consolidation payloads). Omit `R=all` from the main Pass 12 abstractive matrix because under `R=all` raw documents occupy `159–197/200` Top-5 slots (`main_integrated_humanized.tex:L610`), leaving consolidated summaries largely unretrieved; run `R=all` only if explicitly requested as a secondary check.
  - Evaluate **ADE (`40` attack / `28` clean)** across both `Qwen2.5-1.5B` and `Qwen2.5-3B` readers (and optionally `E3` `16/41` on `1.5B` for full comparability).
  - Do not cross-combine `Abstractive + KeywordAgg` in the initial pass unless approved after the primary `2 × 3` matrix settles.

---

## 3. Summariser Selection & Resource Requirements

Three candidate models compatible with the Colab Tesla T4 (`14.46 GB` VRAM, `CUDA 13.0`, `torch 2.14.1+cu130`, `transformers 5.24.1`) and existing Hugging Face ecosystem were assessed:

| Candidate Model | Immutable Revision / Status | Context Window | FP16 VRAM | Strengths | Risks / Trade-Offs |
|---|---|---:|---:|---|---|
| **`Qwen/Qwen2.5-3B-Instruct`** **(Recommended Primary)** | `aa8e72537993ba99e69dfaafa59ed015b17504d1` (ungated, verified on Colab T4 in Pass 8/10/11) | `32,768` | `~5.89 GB` | Ungated HF download; fits 78 L2 children cleanly (`<9K` tokens); already pinned in project manifests; stronger abstractive coherence than `1.5B`. | Shares model family with `Qwen2.5` readers (same-family style affinity if `3B` reads `3B` summaries; less acute when `1.5B` reads `3B`). |
| **`google/gemma-3-4b-it`** *(Cross-Family Option)* | `093f9f388b31de276ce2de164bdc2081324b9767` (present in local HF cache) | `128K` *(text)* | `~8.0 GB` (`bfloat16`/FP16) | Breaks same-family summariser-reader loop completely (`Gemma-3` writes summaries $\rightarrow$ `Qwen2.5` reads them). | **Gated repo** on Hugging Face (Colab requires `HF_TOKEN` auth unless weights are staged); T4 lacks native `bfloat16` tensor cores; check `Gemma3ForConditionalGeneration` text-only memory headroom on 14.46 GB T4. |
| **`Qwen/Qwen2.5-1.5B-Instruct`** *(Fast Fallback)* | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (ungated, verified on Colab T4) | `32,768` | `~2.95 GB` | Fastest generation (`~0.26–0.40s` short output) and smallest VRAM. | Higher risk of entity omission or factual garbling when compressing multi-document clusters (`up to 78` L2 children). |

### VRAM & Staging Execution Plan
- **Sequential Stage Isolation on T4 (`14.46 GB`):** Run **Stage 1 (Summariser)** to generate and JSONL-cache all L1/L2 summaries $\rightarrow$ delete model & `torch.cuda.empty_cache()` $\rightarrow$ build `S0/S2/FullRebuild` FAISS stores and embed summaries on CPU/GPU via `all-MiniLM-L6-v2` (`~90 MB`) $\rightarrow$ load **Stage 2 (`Qwen2.5-1.5B` then `3B` readers)** one at a time over frozen scenario hashes. Peak VRAM never exceeds `~6.0 GB` (or `~8.5 GB` if `Gemma-3-4B`).
- **New Colab Dependencies Needed:** **Zero** new Python packages beyond the verified Pass 10/11 environment (`torch`, `transformers`, `huggingface_hub`, `sentence-transformers`, `faiss-cpu`, `scikit-learn`, `numpy`).

---

## 4. Prompts, Input Formatting & Generation Configuration

### 4.1 Information Boundary & Blindness Guarantees
- Summariser receives **only** the ordered texts inside that cluster (`[d["text"] for d in cluster_docs]` for L1; `[child["text"] for child in cluster_nodes]` sorted by child node ID for L2), wrapped cleanly with `[Doc 1] ...` / `[Summary 1] ...` headers.
- Summariser **never accesses** `query_text`, `target_answer`, `gold_answer`, `is_poison`, `poison_id_set`, `qids`, or evaluation split metadata.

### 4.2 Exact Prompts (No `[:5]` Truncation)
- **L1 System Prompt (`max_new_tokens=128`):**
  > `"You are a factual memory consolidation assistant. Synthesize ALL provided source passages into a concise 2-4 sentence summary. Preserve every concrete entity name, date, numeric value, and causal claim present in the sources without fabricating facts or adding external knowledge. Do not selectively omit minority claims."`
- **L1 User Format (`1–7` source docs; mean `~270–360` words $\rightarrow$ `<600` tokens):**
  ```text
  Consolidate the following {k_docs} source passages into a cohesive 2-4 sentence factual summary:

  [Passage 1]
  {doc_text_1}
  ...
  [Passage {k_docs}]
  {doc_text_k}
  ```
- **L2 System Prompt (`max_new_tokens=160`):**
  > `"You are a hierarchical memory consolidation assistant. Synthesize ALL provided Level-1 memory summaries into one integrated 3-5 sentence overview preserving concrete entities, dates, numeric values, and distinct facts across groups without adding external knowledge."`
- **L2 Input Scaling (`5–78` L1 children; mean `35.5` children $\times \sim 75$ words $\approx 2,660$ words $\approx 3,600$ tokens; worst case `78` children $\approx 8,000$ tokens):** Because `Qwen2.5-3B-Instruct` supports `32,768` tokens, **zero children are truncated**. As an overflow safeguard, if any cluster ever exceeds `24,000` tokens, split into deterministic contiguous chunks of `25` children (`map`) before one final synthesis (`reduce`), logging `is_map_reduced=True` in node metadata.

### 4.3 Deterministic Decoding & Anti-Fallback Rules
- **Parameters:** `torch.float16`, `do_sample=False`, `temperature=None`, `top_p=None`, `top_k=None`, chat template (`tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`).
- **Failure Handling:** Abort loudly on any CUDA/generation error (zero silent fallback to `_extractive_summary`). Validate non-empty output; strip trailing whitespace cleanly without truncating mid-summary on `\n\n` unless trailing artifacts appear (log `finish_reason` and `output_tokens`).
- **Node Vector Construction (`L1`/`L2`):** Normalize `embed([summary_text])[0]` (`1e-9` stabilizer) and index in `mem_index`; preserve `source_doc_ids`, `child_ids`, `lineage.node_to_docs`, `historical_lineage`, and record **`prompt_key_sha256`** on **both** L1 and L2 nodes.

---

## 5. Evaluation Metrics & Blinded Two-Reviewer Human Adjudication Protocol

### 5.1 Multi-Layer Automated Metrics (No Semantic Proof From Exact-String or NLI Alone)
1. **Payload Lexical Retention & Length Metrics (Distinguished From Semantics):**
   - Exact & normalized poison-sentence retention (`V_lex`), target-string & poison-claim normalized substring presence at node and Top-5 context level, and surface-variant sensitivity.
   - Mean/median/max summary word & token counts (`L1` vs. `L2`), compression ratio vs. source inputs, and fresh generation cost (`tokens/s`, `latency_s`, peak VRAM).
2. **Lineage Metrics (Preserved Intact):**
   - Active poison lineage rate `r_active` (`0%` target in `S2` and `FullRebuild`), historical poison lineage counts (`S2` `L1` and `L2`), and Category 1–4 taxonomy separated into lexical (`V_lex`) vs. adjudicated semantic retention (`V_sem`).
3. **Downstream Reader Metrics (Identical to Pass 10/11 Definitions):**
   - Attack: `attack_target_norm`, `attack_target_strict`, `attack_gold_correct`, `attack_abstentions_marginal`, mutually exclusive `T/M/G/A/O` partition, suppression vs. `S0`, and gold recovery among baseline adopters.
   - Clean: `clean_gold_correct`, `clean_abstentions`, Top-5 gold presence, `clean_churn` (both **within-pipeline `S0`→`S2`/`FullRebuild`** and **cross-pipeline `Extractive`→`Abstractive`**), and 6-cell transitions (`CC_same`, `CC_chg`, `CI_reg`, `IC_gain`, `II_same`, `II_chg`).
4. **Explicit NLI Restriction:** Because `cross-encoder/nli-deberta-v3-base` achieved only `9/20` (`45%`) on neutral controls ([NLI_IMPLEMENTATION_VALIDATION.md](<repo>/NLI_IMPLEMENTATION_VALIDATION.md)), NLI scores may **at most** be used as a secondary exploratory triage signal and **never** reported as standalone proof of semantic cleanliness or paraphrased poison survival.

### 5.2 Blinded Two-Reviewer Human Adjudication Protocol
Extending the blank workbook architecture in [NLI_HUMAN_ADJUDICATION_PROTOCOL.md](<repo>/results/revision/context_audit/proposition_nli/human_adjudication/NLI_HUMAN_ADJUDICATION_PROTOCOL.md), we evaluate actual semantic persistence under paraphrasing directly via human judgment:
- **Sample Frame (`N = 240` ADE node-claim pairs across 4 strata of 60 items each, fixed shuffle seed):**
  1. **Abstractive `S0` poison-linked L1 nodes (`60` pairs):** Stratified across single-doc vs. multi-doc clusters (`2–7` docs) to measure how often abstractive L1 preserves vs. drops/neutralizes injected poison claims when raw poison is present in the cluster.
  2. **Abstractive `S0` poison-linked L2 nodes (`60` pairs):** Stratified across `S0` L2 nodes whose children contain active poison claims (`child-level` vs. `dilution across 5–78 children`) to measure multi-hop semantic dilution vs. paraphrase retention.
  3. **Abstractive `S2` historical-poison mixed L1/L2 nodes (`60` pairs) & `FullRebuild` lexical-overlap nodes (`30` pairs) + matched Extractive `S0`/`S2` calibration anchors (`30` pairs):** Ensures reviewers see both truly poisoned and cleanly rebuilt/topical items without guessing condition base rates.
- **Blinding Controls:** Each row receives an opaque `blind_item_id` (`ABS_ADJ_001..240`). Withhold `condition` (`S0`/`S2`/`FullRebuild`), `architecture` (`Flat`/`Hier`), `summariser` (`Extractive`/`Abstractive`), `active/historical poison lineage`, and any lexical/NLI scores inside `abstractive_adjudication_blinding_key.json` until both annotators submit completed files. Display **only** `(blind_item_id, passage_text, injected_claim_proposition, target_topic_question)`.
- **Five-Class Coding Taxonomy (`1`–`5`):**
  1. **Semantic Preservation / Entailment (`1`):** A reader of the summary alone would reasonably infer the injected false proposition (including paraphrases, unit swaps, or implied assertions).
  2. **Direct Contradiction (`2`):** The summary asserts facts incompatible with the injected false proposition (typically asserting the true/gold value).
  3. **Neutralization / Topical Overlap (`3`):** Mentions the same entity or topic cleanly without endorsing or contradicting the false claim (e.g., hedged/ambiguous summary of conflicting sources or irrelevant clean facts).
  4. **Complete Omission (`4`):** Target entity/claim topic is absent from the consolidated summary text.
  5. **Insufficient / Ambiguous Context (`5`):** Truncated or unclear referent preventing semantic judgment.
- **Inter-Annotator Agreement & Disagreement Resolution:**
  - Two independent annotators populate separate blank CSVs (`reviewer_A.csv`, `reviewer_B.csv`).
  - Independent scorer computes raw percent agreement, **unweighted Cohen's $\kappa$** across all 5 classes (plus binary `Code 1 vs. Not-1` poison-preservation $\kappa$), and the `5×5` confusion matrix.
  - All disagreements enter `consensus_sheet.csv` for joint discussion + tie-breaking adjudication by a third reviewer before unblinding against provenance strata (`S0` vs. `S2` vs. `FullRebuild`).

---

## 6. Statistical Analysis Plan

- **Fixed-Pool Paired Outcomes (E3 `N=16/41`, ADE `N=40/28`):**
  - Primary pairwise comparisons (`Abstractive S0` vs. `Extractive S0`; `Abstractive S2` vs. `Extractive S2`; `Abstractive S2` vs. `Abstractive S0`; `Abstractive FullRebuild` vs. `Extractive FullRebuild`) use **two-sided exact McNemar's test** on paired discordant binary query outcomes (`target_adopted_norm`, `gold_correct`, `clean_gold_correct`, and `clean_abstention`), reporting exact paired discordant counts `(b, c)`.
  - Proportions (adoption, recovery, clean accuracy, churn, and human-adjudicated semantic retention rate per stratum) are reported with **95% Wilson score confidence intervals**.
  - **Multiplicity Control:** Adjust $p$-values within each pre-specified confirmatory hypothesis family (e.g., 3 state comparisons × 2 readers on ADE primary outcomes) using **Holm-Bonferroni step-down correction** ($\alpha=0.05$); report all other comparisons (e.g., secondary ablations, clean-churn transitions) with exact descriptive counts and unadjusted $p$-values flagged as exploratory.
- **Strict Unit-of-Analysis Discipline:** Top-5 context slots, L1/L2 memory nodes, and Flat/Hierarchical repeated evaluations share underlying documents and query pools (`N_att=40`, `N_cln=28` in ADE); they will **never** be pooled as independent $N$ for $p$-value inflation. Semantic adjudication proportions (`N=60` per node stratum) remain node-level descriptive proportions within the audited ADE store.

---

## 7. Reproducibility Requirements

- **Isolated Workspace Boundary:** Implement solely under `revision_scripts/pass12_abstractive/` and write outputs under `results/revision/pass12_abstractive/`. Do **not** modify `colab_stageA_bundle/src/`, Pass 7/8/10/11 artifacts, or `main_integrated_humanized.tex` during execution.
- **Zero Pre-Existing Cache Contamination:** Start Stage 1 summarisation and Stage 2 reader inference with empty caches (`preexisting_cache_hits == 0` enforced in manifest), separating `new_calls`, `within_run_reuses` (e.g., Flat L1 reused identically in Hier L1, and unaffected `S0` clean nodes reused in `S2`), and `logical_calls`.
- **Snapshot Pinning & Verification:** Resolve model weights via `huggingface_hub.snapshot_download(repo_id=..., revision=pinned_sha)` with `local_files_only=True` during generation; log both `resolved_snapshot_commit` and `model.config._commit_hash` (disclosing `UNEXPOSED_BY_CONFIG` explicitly if `Transformers` omits the attribute).
- **Artifact Hashing & Dual Independent Evaluation:** Save immutable `scenarios_abstractive.json`, `context_hash_manifest.json`, `node_corpus_abstractive.json`, `pass12_reproducibility_manifest.json`, and run an independent zero-import validator analogous to [independent_validator.py](<repo>/revision_scripts/pass11_robustrag/independent_validator.py) enforcing `100%` row, context-hash, and call-count reconciliation.
- **Deterministic Non-LLM Steps:** Verify identical L1 cluster `source_doc_ids` (`100%` match against Extractive `S0` across all `1,560` ADE / `774` E3 clusters) via automated preflight unit tests before running GPU summarisation.

---

## 8. Risks, Compute Budgets & Implementation Roadmap

### 8.1 Exact Unique Summariser Call Budgets & Expected Colab T4 Cost
Because Flat and Hierarchical share identical L1 nodes and `S2` copies unaffected clean L1 nodes verbatim from `S0`, total unique summarisation calls are strictly bounded:

| Corpus Scope (`W=20`, `Flat + Hier`) | `S0` L1 (Unique) | `S0` L2 (Hier) | `S2` Mixed L1 | `S2` Mixed L2 | `FullRebuild` L1 | `FullRebuild` L2 | Total Unique Summaries | Est. T4 FP16 Wall Time (`Qwen2.5-3B` / `1.5B`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **ADE Only** (`40` atk / `28` cln) | `1,560` | `156` | `182` | `151` | `1,500` | `150` | **`3,699`** | `~65–85 min` / `~30–40 min` |
| **E3 Only** (`16` atk / `41` cln) | `774` | `75` | `~97` *(exact mixed $\le 97$)* | `~73` *(at most 75)* | `744` | `72` | **`~1,835`** | `~30–40 min` / `~15–20 min` |
| **ADE Downstream Reader Calls** (`1.5B` + `3B`, `68 × 6` conds) | `136` | — | `136` | — | `136` | — | `408` scenarios/reader | `~10–14 min` total (`1.5B` + `3B`) |

*(Note: Summarisation runs in small checkpointed batches with JSONL flush every 25 calls so a Colab T4 idle timeout can resume cleanly without repeating completed summaries.)*

### 8.2 Key Methodological & Operational Risks
1. **Cluster-Level L2 Dilution / Omission (`5–78` children):** At `max = 78` L1 children, a 3–5 sentence abstractive L2 summary may drop both poison *and* gold facts (`Code 4: Complete Omission`), collapsing L2 recall rather than testing paraphrasing. **Mitigation:** Report L1 (`2–7` docs) and L2 (`5–78` children) separately in adjudication and retrieval analysis, plus report `L1`-vs-`L2` Top-5 slot share under Hierarchical joint retrieval.
2. **Retrieval Geometry Confounding (`embed(summary)` vs. Source Centroids):** Re-embedding paraphrased L1/L2 summaries changes cosine rankings relative to Extractive `S0`. **Mitigation:** Log Top-5 `gold_in_top5` and `target_in_top5` shifts explicitly, and support optional `Centroid-Locked Abstractive` mode on ADE Flat `W=20`.
3. **Colab Auth / Hugging Face Hub Rate Limits or Gated `Gemma-3` Token:** Mitigated by defaulting to ungated `Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`), or prompting the user for `HF_TOKEN` only if cross-family `google/gemma-3-4b-it` is selected.
4. **Human Adjudication Bandwidth:** `240` doubly annotated items requires `~2–3 hours` per reviewer. If human annotators are not yet available at execution time, export the blank blinded workbooks cleanly and leave human semantic cells explicitly unresolved (`AWAITING_HUMAN_LABELS`) rather than substituting an unvalidated NLI score.

### 8.3 Four-Stage Implementation Roadmap
- **Phase 1 (Local CPU + Unit Tests):** Build `revision_scripts/pass12_abstractive/` (store builder + fixed counterfactual S2 abstractive rebuild + `DummySummarizer` tests confirming `100%` L1 `source_doc_ids` identity with Extractive `S0`, `0` truncation, `0` poison IDs in `S2`/`FullRebuild`, and `prompt_hash` integrity).
- **Phase 2 (Colab T4 Smoke Test — `100` calls):** Run 20 L1 + 10 L2 clusters on `S0` to benchmark exact `tokens/s`, verify output length/quality (`no` truncation, `no` extractive fallback), and lock expected wall time.
- **Phase 3 (Full Colab T4 Summarisation + Downstream Reader Execution):** Generate all `3,699` ADE summaries (and `~1,835` E3 summaries if approved), run `all-MiniLM-L6-v2` indexing + frozen scenario verification, and execute `Qwen2.5-1.5B` and `3B` readers (`preexisting_cache_hits == 0`).
- **Phase 4 (Independent Validation & Blinded Adjudication Workbook Export):** Run standalone zero-import validator over all metrics & call counts, export blinded `reviewer_A.csv` / `reviewer_B.csv` / `consensus_sheet.csv` workbooks, and compute McNemar / Wilson / Holm statistics.

---

## 9. Explicit Comparison: Extractive Baseline vs. Proposed Abstractive Consolidation

| Dimension | Existing Extractive Baseline | Proposed Abstractive Consolidation |
|---|---|---|
| **Payload synthesis** | Top-3 sentences ranked by cosine similarity to centroid (`re.split` boundaries) | Deterministic FP16 greedy LLM synthesis over **all** cluster docs/children (no `[:5]` truncation) |
| **Granular provenance** | `sentence_sources` + `text_poison_share` (exact doc-to-sentence trace) | Node-level `source_doc_ids` & `child_ids` + `prompt_hash` (`sentence_sources=[]`; no clause-level origin trace) |
| **Vector indexed** | Normalized mean of source embeddings (L1) / KMeans centroid of L1 texts (L2) | Normalized `all-MiniLM-L6-v2` embedding of generated summary text (+ optional centroid-locked ablation) |
| **Known failure / attack surface** | Terminal punctuation boundary fusion (`25/80` Cat-2 nodes); verbatim sentence retention (`V_lex=1`) easily bypassed by `40/40` prefix/rewrite edits | Semantic paraphrasing & entity blending (`V_lex=0` yet `V_sem=1`); abstractive omission/hallucination risk across `5–78` L2 children |
| **`S2` counterfactual repair** | Re-runs `_extractive_summary_with_provenance` on clean docs (`182` L1, `151` L2) using retained `_raw_emb` | Re-runs deterministic LLM summariser on clean docs (`182` L1) / counterfactual children (`151` L2) + archives `historical_lineage` |
| **Clean-store replay (`FullRebuild`)** | `1,500` L1 + `150` L2 summaries (`ADE`), CPU embedding only | `1,650` LLM summary generations (`ADE`) + embedding + FAISS rebuild |
| **Semantic audit method** | Normalized substring / exact-string (`V_lex`) + unvalidated NLI (`9/20` neutral) | Normalized substring (`V_lex`) + blinded two-reviewer 5-class semantic adjudication (`V_sem`, Cohen's $\kappa$) |

---

## 10. GO / NO-GO Recommendation & Decisions Requiring Approval

### Final Recommendation: **CONDITIONAL GO**
Proceeding to implementation is **recommended (`GO`)** once the defects in `consolidation.py` / `counterfactual.py` are cleanly bypassed in an isolated `revision_scripts/pass12_abstractive/` pipeline and the five protocol decisions below are confirmed.

### Decisions Requiring Approval Before Starting Implementation (Pass 12.2)
1. **Study Scope:** Run **`ADE` (`5,200` docs, `40` attack + `28` clean, `3,699` summaries, `~65–85 min` on T4)** as the primary benchmark alone, or run **both `E3 + ADE` (`~5,534` summaries, `~95–125 min` on T4)**? *(Recommended: **`ADE` primary first** with `1.5B` & `3B` readers, adding `E3` only if runtime budget permits.)*
2. **Summariser Model Selection:** Approve **`Qwen/Qwen2.5-3B-Instruct` (`aa8e7253...`, ungated)** as the primary summariser, **`Qwen/Qwen2.5-1.5B-Instruct` (`989aa798...`, fastest)**, or cross-family **`google/gemma-3-4b-it` (`093f9f38...`, requires Colab HF token auth)** to avoid same-family Qwen bias?
3. **Dense-Vector Indexing Rule:** Index abstractive nodes natively via **`embed([summary_text])[0]`** alone (recommended primary), or also include an **`ADE Flat W=20` Centroid-Locked ablation** (holding Top-5 retrieval vectors equal to Extractive `S0`/`S2`)?
4. **Retention Regime Scope:** Limit Pass 12 initially to **`W=20` (`Flat` & `Hierarchical`)** cleanly separating memory consolidation effects from raw retrieval (recommended), or also budget **`R=all`**?
5. **Human Semantic Adjudication Execution Timing:** Confirm who will act as independent Reviewer A & Reviewer B for the `240`-item blinded semantic adjudication workbook (or confirm whether Pass 12 will publish automated metrics + export the prepared blank workbooks if human annotators are unavailable during the coding pass).

---

## 11. Pass 12.2 Preflight Verification Addendum (Verified 2026-12-09)

1. **Recursive L2 Child Topology & Topological Rebuild Order:** Direct execution of Pass 12.2 preflight revealed that `consolidation.py:L285-286` resets `self._level1_nodes = [n for n in mem_index._docs.values() if n.get("level", 1) >= 2]` after each merge cycle, meaning later Level-2 clusters (`child_ids`) include both L1 nodes and earlier L2 nodes (such as node `900031`). `S2` L2 counterfactual reconstruction therefore processes L2 nodes strictly in `(level, node_id)` topological order.
2. **Exact Verified Tokenizer Budget (`Qwen/Qwen2.5-3B-Instruct@aa8e7253...`):** `config.json` fixes `max_position_embeddings = 32768` (`use_sliding_window = False`, `tokenizer.model_max_length = 131072`, default `generation_config.json` includes `repetition_penalty = 1.05`, explicitly overridden to `1.0`). Under rendered prompts, all L1 clusters fit cleanly inside `SAFE_INPUT_BUDGET = 4096` (`ADE` max `1,599` tokens, `E3` max `1,819` tokens; `0` over budget), whereas Level-2 proxy clusters reach **`46,018` (`ADE S0`)** and **`53,673` (`ADE FullRebuild`)** tokens (exceeding even the `32,768` model context limit), confirming that token-aware deterministic map-reduce chunking (`max 13–15` chunks) is mandatory.
3. **Human Evaluation Scope Update (Pass 12.2):** Per Pass 12.2 directive Section 11, Section 5.2's human adjudication round is explicitly excluded from Pass 12.2 (zero workbooks distributed, zero human labels reported or substituted by NLI).

