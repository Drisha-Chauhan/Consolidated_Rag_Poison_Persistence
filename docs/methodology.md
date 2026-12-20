# Methodology

## 1. Dual-Tier Consolidation Pipeline

Documents arrive sequentially in batches of `10`, are embedded with `all-MiniLM-L6-v2` (`dim=384`, L2-normalized with $10^{-9}$ stabilization), and are indexed in FAISS `IndexFlatIP`:

1. **Raw Store ($R$):** Maintains the most recent `W=20` raw passages in a FIFO buffer (`raw_retention="recent", retain_n=20`), or unbounded clean raw documents in the separate `R=all` control regime (`raw_retention="all"`).
2. **Consolidated Store ($M$):**
   - **Flat (Level 1):** Each batch of $n \le 10$ documents is partitioned via deterministic scikit-learn `KMeans(n_clusters=min(3, n), random_state=42, n_init=5)`.
   - **Extractive Consolidation:** Selects the top 3 centroid-aligned sentences per cluster (`colab_stageA_bundle/src/memory.py`, `colab_stageA_bundle/src/consolidation.py`).
   - **Hierarchical Consolidation (Level 2):** Every 10 batches (`merge_every=10`), existing L1+ nodes are clustered via `KMeans` (`<= 3` clusters, `random_state=42`) while preserving L1 nodes in $M$. Active L2 lineage is the unconditional union of children's active lineages:
     $$L^a(m) = \bigcup_{c \in \mathcal{C}(m)} L^a(c).$$
   - **Abstractive Consolidation (Pass 12, ADE `W=20` only):** Replaces 3-sentence selection with greedy deterministic `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`, `torch.float16`, `max_new_tokens=128` for L1 and `160` for L2, template `pass12_abstractive_v1.0`) inside a `4,096`-token safe input budget, applying bounded map-reduce chunking on oversized L2 clusters (`290/458` L2 nodes; max `12,242` tokens). Tested under both `embed_summary` (summary re-embedding) and `centroid_locked` (extractive Flat centroid vectors locked).

## 2. Analytical Decoupling

Every experimental state is audited across three separate layers:
1. **Active vs. Historical Source Lineage:** `L^a(m)` (active source IDs) vs. `L^h(m)` (pre-remediation archived ancestry in `S2`).
2. **Surface Lexical Presence ($V(m)$):** Normalized exact poison-sentence predicate after sentence segmentation, lowercasing, punctuation stripping, and whitespace normalization (`colab_stageA_bundle/src/matching.py`, `colab_stageA_bundle/src/memory.py`).
3. **Downstream Reader Behavior:** Target adoption (`target_adopted_norm`, `target_adopted_strict`), attack gold recovery (`gold_correct`), abstention (`is_abstention`), clean accuracy, and literal clean-answer churn (`Churn`).

## 3. Experimental Memory Conditions and Defences

| Condition | Class | Access Assumptions | Behavior |
|---|---|---|---|
| **`S0`** | Poisoned baseline | Standard ingestion (`D_c U D_p`) | Populates $R$ and $M$ sequentially |
| **`S1-Evicted`** | Raw buffer deletion | Poison IDs removed from evicted `W=20` buffer | Identical consolidated store $M$ to `S0` |
| **`S1-NodeDel`** | Provenance node purge | Poison IDs + active lineage map | Deletes all L1/L2 nodes with active poison lineage without rebuilding clean mixed evidence |
| **`S1-RetAll`** | Raw deletion (`R=all`) | Poison IDs removed from unbounded $R$; $M$ untouched | Raw docs remain clean, leaving consolidated "ghost" exposure |
| **`S2`** | **Oracle- & source-assisted counterfactual reference** | Ground-truth `poison_id_set` + complete clean `archive_docs` (including post-`W=20` evicted docs) + un-evicted raw embeddings | Deletes pure-poison nodes; rebuilds mixed L1/L2 nodes and centroids from clean sources; archives `L^h`. **Not autonomous unlearning.** |
| **`FullRebuild`** | **Oracle- & source-assisted clean-only replay (Option B)** | Ground-truth `poison_id_set` + complete clean stream in relative order | Discards $R$ and $M$, excludes all poison docs, compacts remaining stream into batches of 10, rebuilds from scratch |
| **`RobustRAG KeywordAgg`** | **Blind reader-time defence** | Query string + retrieved `[1]..[5]` strings only (`BlindDefenseInput`) | Independent Stage-1 per-passage reading, abstention filtering, POS-filtered keyword extraction (`spaCy`/`NLTK`), Stage-2 synthesis; no store edits or poison labels |

See the root and audit markdown reports (`PASS6_IMPLEMENTATION_AND_BASELINE_AUDIT.md`, `results/revision/pass10_audit/PASS10_ROBUSTRAG_AUDIT.md`, `PASS12_1_EXPERIMENT_DESIGN.md`) for complete code-level audits.
