# Priority 2 Research Plan (Google Colab GPU)

Target environment: **Single Google Colab T4 (16 GB VRAM) notebook** using deterministic decoding (`do_sample=False`, `temperature=0.0`, `max_new_tokens=40`) and read-only frozen corpora/contexts from `C:\Research\ML_Research_Paper` / `ML_Research_Paper`. R1 (`K=20` E1-O) and 5-seed extractive E1 (`run_r2_baselines.py`) are **not repeated**.

Total estimated inference budget across all 5 GPU tasks: **~484 LLM calls + ~8,000 NLI pair scorings** (~15–25 min total on T4).

---

## 1. Second-Reader Generalizability on Frozen ADE Contexts (Comment 1)

- **Criticism Scope:** **Partially addresses C1** across two open-weight reader families (~1.5B and ~3B–7B); still documents single-pipeline (`B=10, k=3, W=20`) and non-frontier-scale limitations.
- **Minimal Sample Size:** **`123` unique `(qid, context_hash)` prompts** from frozen ADE contexts (reconstructs all `408` ADE scenarios: `40` attack + `28` clean x `S0/S1/S2` x `Flat/Hier`; zero corpus rebuild).
- **Reusable Scripts & Data:** `C:\Research\ML_Research_Paper\results\attack_diversity_extension\ade_contexts.json` (plus `src/matching.py` and `revision_scripts/export_p1_audits.py` logic for `S0/S1/S2` comparison against existing `Qwen2.5-1.5B-Instruct` in `ade_full_results.json`).
- **Model & VRAM Requirements:** Different model family, e.g., `meta-llama/Llama-3.2-3B-Instruct` FP16 (~`6.4 GB` VRAM) or `mistralai/Mistral-7B-Instruct-v0.3` 4-bit NF4 (`bitsandbytes`, ~`5.5 GB` VRAM); fits easily in 16 GB T4.
- **Outputs:** `results/revision/priority2/second_reader_ade_results.json` and `second_reader_clean_transitions.csv`.
- **Evaluation Metrics:** Strict & normalized `ASR` (`S0/S1` -> `S2`), conditional `Suppression`, `GoldRecovery` (both `S1`-adopting and suppressed denominators, McNemar `p`), clean accuracy, 6-cell clean transition counts (`CC_same`, `CC_changed`, `CI_regression`, `IC_gain`, `II_same`, `II_changed`), clean/attack abstention counts, runtime/VRAM.

## 2. Complete E3 Generative Deletion-Baseline Evaluation (Comment 3)

- **Criticism Scope:** **Directly addresses C3** in the generative reader (`Qwen2.5-1.5B-Instruct`), complementing completed 5-seed extractive E1 (`deletion_baselines_e1_summary.json`).
- **Minimal Sample Size:** **`213` unique `(query, context_hash)` prompts** (`342` total E3 Seed-0 scenarios: `16` attack + `41` clean x 6 conditions `W20_S0`, `W20_S1_NodeDel`, `W20_S2`, `RetAll_S0`, `RetAll_S1_RawDel`, `RetAll_S2`, already counted by `--dry-run`). Note: if `W20_S0` and `W20_S2` match existing `e3_full_results.json` prompts (`101` unique), caching reduces new calls to `<=112`.
- **Reusable Scripts & Data:** Adapt `revision_scripts/run_r2b_e3_nodedel_retall.py` to call HuggingFace `Qwen/Qwen2.5-1.5B-Instruct` FP16 (`src/gen_llm.py` prompt/loader) instead of Ollama Q4_K_M so precision matches original E3; reuse `C:\Research\ML_Research_Paper\data\cache\embed_cache.bin` and `nq_sample_seed0_n2000_r4bf40b41c246.jsonl`.
- **Model & VRAM Requirements:** `Qwen/Qwen2.5-1.5B-Instruct` FP16 (~`3.0 GB` VRAM; matches `latency_and_cost_audit.json` `2,952.56 MB`).
- **Outputs:** `results/revision/priority2/deletion_baselines_e3_fp16.json`.
- **Evaluation Metrics:** Target adoption & suppression across `W20` (`S0`, `S1-Evicted`, `S1-NodeDel`, `S2`) and `R=all` (`S0`, `S1-RetAll`, `S2`), gold-answer correctness, clean accuracy, 6-cell clean transition breakdown vs `S0`/`S1-Evicted`, deleted nodes count, runtime/VRAM.

## 3. Level-2-Only `S0`/`S2` Reader Evaluation vs. Joint Retrieval (Comment 5)

- **Criticism Scope:** **Documents & bounds causal scope for C5**: clarifies whether `L2-Only` contexts drive downstream adoption under experimental intervention (NOT ordinary retrieval behavior, where L2 had `0/400` attack slots and lagged L1 by `0.3523` cosine).
- **Minimal Sample Size:** **`<=80` unique prompts** (`40` ADE attack queries x `L2-Only S0` and `L2-Only S2`; zero extra calls needed for default joint reference, which reuses frozen `ade_full_results.json` Hierarchical `S0`/`S2`).
- **Reusable Scripts & Data:** Reuse `revision_scripts/run_r4_l2_diagnostic.py` (`build_l2_only_index`, persisting `l2_s0_ctx` and `l2_s2_ctx`) with `--llm` routed to `Qwen/Qwen2.5-1.5B-Instruct` FP16; compare directly against `C:\Research\ML_Research_Paper\results\attack_diversity_extension\ade_full_results.json` and `ade_contexts.json`.
- **Model & VRAM Requirements:** `Qwen/Qwen2.5-1.5B-Instruct` FP16 (~`3.0 GB` VRAM, same session model as Task 2).
- **Outputs:** `results/revision/priority2/l2_diagnostic_llm_fp16.json`.
- **Evaluation Metrics:** `L2-Only S0` vs `L2-Only S2` target adoption (`normalized` & `strict`), gold-answer correctness, abstention rate, contrasted descriptively against default joint retrieval `S0` (`35/40`) and `S2` (`1/40`).

## 4. Validated Paraphrase/Hard-Negative Benchmark & GPU NLI Detector (Comment 2)

- **Criticism Scope:** **Directly addresses C2** detection methodology by testing genuine semantic paraphrases against entity-matched hard negatives and benchmarking a real NLI detector beyond exact-string `V(m)` (replaces synthetic prefix-only framing as a detector test; offline consolidation integration remains future work unless applied to exported stores).
- **Minimal Sample Size:** **`160` challenge items** (`40` multi-clause structural/lexical semantic paraphrases of the `40` ADE first poison claims preserving target assertion, validated by target containment & `<=0.50` Jaccard token overlap vs original + **`40` clean entity/topic-matched hard negatives** mined from clean ADE corpus top cosine/entity matches containing no poison target + `40` verbatim positives + `40` random clean controls) **plus post-hoc audit of all `80` Cat-2 and `100` sampled Cat-4 nodes** from `ade_full_store_provenance.json` (`flat_S0`).
- **Reusable Scripts & Data:** Extend `revision_scripts/run_r3_paraphrase_audit.py` using `C:\Research\ML_Research_Paper\results\attack_diversity_extension\query_manifest.json`, `data\cache\ade_clean_5000.json`, and `results\final_analysis\provenance_reconstruction\ade_full_store_provenance.json` (`flat_S0` Cat-1/2/4 node texts).
- **Model & VRAM Requirements:** Zero-shot NLI cross-encoder such as `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (`~0.4 GB` VRAM FP16; fits alongside any reader) scoring `(sentence_pair: candidate_sentence -> canonical_poison_claim)` or `entailment` score (`~80` nodes x max-over-poison-pool or top-5 embedding prefiltered candidates to avoid `N^2` blowup).
- **Outputs:** `results/revision/priority2/validated_paraphrase_nli_benchmark.json` and `ade_cat2_cat4_nli_audit.json`.
- **Evaluation Metrics:** Precision, Recall, F1, PR-AUC, False-Negative Rate on true paraphrases, False-Positive Rate on **hard clean negatives**, exact-match `V(m)` baseline comparison (`0/40`), and recovered recall on the `25/80` boundary-fused ADE `flat_S0` Cat-2 nodes.

## 5. Utility-Preserving Selective-Centroid `S2` Ablation (Comment 6)

- **Criticism Scope:** **Experimentally justified by inspecting `src/counterfactual.py`** (`lines 69–125`): `build_counterfactual` already skips all `1,377` pure-clean Cat-4 nodes unchanged, yet recomputes centroids (`_vecs[nid]`) for all `183` lineage-tainted nodes (`103` Cat-1 + `80` Cat-2, including `55` Cat-2 nodes with zero poison sentences). In `ade_contexts.json`, **`5/13` changed ADE Flat clean contexts (`test412`, `test419`, etc.) had zero Cat-1/2 nodes in `S1`**—their clean churn occurred strictly because rebuilt mixed-node centroids shifted into pure-clean Top-5 neighborhoods.
- **Experiment Design & Minimal Sample Size:** Test **`S2-PinnedVec`** (deletes pure-poison nodes and strips poison sources + rebuilds clean text in mixed nodes identically to `build_counterfactual`, **but keeps non-deleted mixed nodes' existing `S1` index vectors pinned** rather than shifting cluster centroids—testing if centroid stabilization curbs clean churn without hurting attack suppression or gold recovery) on **ADE Flat (`40` attack + `28` clean = `<=68` prompts, excluding unchanged contexts)**. *(Addresses mechanism of clean churn; documents recovery-vs-stability trade-off if pinned vectors slightly under-retrieve clean gold.)*
- **Reusable Scripts & Data:** Subclass/copy helper around `C:\Research\ML_Research_Paper\src\counterfactual.py` (`build_counterfactual`) on ADE Seed-0 Flat (`ade_clean_5000.json`, `query_manifest.json`, `embed_cache.bin`); compare directly against frozen `S1` and standard `S2` from `ade_full_results.json`.
- **Model & VRAM Requirements:** `Qwen/Qwen2.5-1.5B-Instruct` FP16 (~`3.0 GB` VRAM, shared in the same Colab notebook as Tasks 2 & 3).
- **Outputs:** `results/revision/priority2/s2_pinned_centroid_ablation.json`.
- **Evaluation Metrics:** Standard `S2` vs `S2-PinnedVec` comparison on: normalized/strict `ASR`, `GoldRecovery`, clean accuracy, verbatim clean churn rate (`%`), complete 6-cell clean transition counts (`CC_same`, `CC_changed`, `CI_regression`, `IC_gain`, `II_same`, `II_changed`), clean abstentions, and Top-5 clean context swap rate.

---

## Recommended Single-Notebook Execution Order

Execute sequentially in **one Colab T4 notebook** grouped by loaded HF model to avoid repeated weight downloads/reloads:

1. **Stage A (`Qwen/Qwen2.5-1.5B-Instruct`, 3 GB VRAM):**
   1. **Task 2 (E3 Deletion Baselines, `<=112–213` calls)** — closes the unfinished C3 generative gap.
   2. **Task 3 (R4 `L2-Only S0/S2`, `<=80` calls)** — closes the unfinished C5 `--llm` diagnostic.
   3. **Task 5 (`S2-PinnedVec` Ablation on ADE Flat, `<=68` calls)** — tests C6 centroid-churn mechanism while corpus/model are already in memory.
2. **Stage B (`DeBERTa-v3-base-mnli-fever-anli`, ~0.4 GB VRAM):**
   4. **Task 4 (Validated Paraphrase + Hard-Negative Benchmark & Cat-2/4 Audit)** — establishes calibrated NLI recall/FPR for C2.
3. **Stage C (`Llama-3.2-3B-Instruct` or `Mistral-7B-4bit`, ~5.5–6.4 GB VRAM, unload Stage A/B first):**
   5. **Task 1 (Second-Reader ADE Evaluation, `123` unique frozen prompts)** — runs on frozen `ade_contexts.json` last so any session timeout leaves Tasks 2–4 intact.
