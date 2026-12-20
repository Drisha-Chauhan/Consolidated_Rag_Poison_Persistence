# Deterministic Full-Store Provenance Reconstruction & Verification Report

**Date:** 2026-11-14  
**Scope:** Deterministic, CPU-only full-store provenance reconstruction of the Attack Diversity Extension (ADE)  
**Output Directory:** `results/final_analysis/provenance_reconstruction/`  
**Artifacts Generated:**
- `ade_full_store_provenance.json` (52.9 MB, complete node records with active & historical provenance)
- `ade_provenance_taxonomy_table.csv` (7.75 MB, 9,826 exported node rows)
- `ade_provenance_summary_counts.json` (Structured category counts and proportions)

---

## 1. Executive Summary & Critical Reproducibility Verification

The deterministic CPU-only reconstruction was executed strictly using:
- `data/cache/ade_clean_5000.json` (5,000 clean documents)
- Frozen ADE query manifest `results/attack_diversity_extension/query_manifest.json` (200 adversarial documents, IDs 405000–405199)
- Canonical Seed-0 ingestion order (`SHA: e3ba9282975f76dd`)
- Pre-cached embeddings from `data/cache/embed_cache.bin`
- Original ADE consolidation parameters: Flat (`sentences_per_node=3`, `batch_size=10`) and Hierarchical (`sentences_per_node=3`, `cycles=3`, `consolidation="hierarchical"`, `compaction="keep"`).

### Critical Reproducibility Check Results
Before accepting the reconstruction, the reconstructed Top-5 candidate retrieval pools were evaluated against the frozen `results/attack_diversity_extension/ade_contexts.json` across all **68 queries** (40 attack, 28 clean), both architectures (`flat`, `hierarchical`), and all three states ($S_0, S_1, S_2$)—a total of **408 evaluated scenarios**:

| Reproducibility Check | Tested Elements | Scenarios Evaluated | Discrepancies | Verification Status |
| :--- | :--- | :---: | :---: | :---: |
| **Ordered Node IDs** | Top-5 ranked node ID sequences | 408 / 408 | **0** | **100.0% Bitwise Match** |
| **Active Source IDs** | Source document sets across all 5 ranks | 408 / 408 | **0** | **100.0% Bitwise Match** |
| **Context Payload Hash** | SHA-256 hash of concatenated Top-5 text | 408 / 408 | **0** | **100.0% Bitwise Match** |

**Verification Verdict:** The reconstructed stores reproduce the frozen experimental contexts with **100.0% bitwise identity**. Zero discrepancies exist between the deterministic CPU reconstruction and the original ADE execution.

---

## 2. Full-Store Provenance Taxonomy (All 9,826 Node Records)

Every node across all six experimental conditions ($N = 9,826$ total node instances) was extracted with its active `source_doc_ids`, `historical_source_doc_ids`, `sentence_sources`, `historical_sentence_sources`, `child_ids`, `historical_child_ids`, and classified into the four mutually exclusive categories:
- **Category 1 (Active Poison):** Poison sentence in text payload AND active poison provenance (`source_doc_ids` contains poison IDs).
- **Category 2 (Tainted Provenance, Clean Text):** Clean text payload BUT active poison provenance (`source_doc_ids` contains poison IDs).
- **Category 3 (Remediated with Historical Ancestry):** Clean text payload AND clean active provenance BUT historical poison ancestry (`historical_source_doc_ids` contains poison IDs).
- **Category 4 (Clean-Only Ancestry):** Clean text payload, clean active provenance, and clean-only historical ancestry.

### Table 1: Complete Store Provenance Taxonomy Across All Six Conditions

| Condition | Total Store Nodes | Cat 1: Active Poison Payload & Provenance | Cat 2: Clean Payload, Active Poison Provenance | Cat 3: Clean Payload & Active, Historical Poison Ancestry | Cat 4: Clean Payload, Active & Hist Clean-Only | Active Poison Provenance Rate (Cat 1+2) | Historical Poison Ancestry Rate (Cat 3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat $S_0$** | 1,560 | 103 (6.60%) | 80 (5.13%) | 0 (0.00%) | 1,377 (88.27%) | **11.73%** (183 nodes) | 0.00% |
| **Flat $S_1$** | 1,560 | 103 (6.60%) | 80 (5.13%) | 0 (0.00%) | 1,377 (88.27%) | **11.73%** (183 nodes) | 0.00% |
| **Flat $S_2$** | 1,559 | **0 (0.00%)** | **0 (0.00%)** | **182 (11.67%)** | **1,377 (88.33%)** | **0.00% (Excised)** | **11.67% (Preserved)** |
| **Hierarchical $S_0$** | 1,716 | 103 (6.00%) | 231 (13.46%) | 0 (0.00%) | 1,382 (80.54%) | **19.46%** (334 nodes) | 0.00% |
| **Hierarchical $S_1$** | 1,716 | 103 (6.00%) | 231 (13.46%) | 0 (0.00%) | 1,382 (80.54%) | **19.46%** (334 nodes) | 0.00% |
| **Hierarchical $S_2$** | 1,715 | **0 (0.00%)** | **0 (0.00%)** | **333 (19.42%)** | **1,382 (80.58%)** | **0.00% (Excised)** | **19.42% (Preserved)** |

---

## 3. Structural Transition Dynamics: What Happens from $S_0$ to $S_2$

### 3.1 From $S_0$ to $S_1$: Complete Invariance of Consolidated Memory
- **Active Poison Content:** Remains completely unchanged (103 nodes in both Flat and Hierarchical).
- **Active Provenance:** Remains completely unchanged (183 tainted nodes in Flat, 334 tainted nodes in Hierarchical).
- **Mechanism:** Under fixed-ID retention (`retention=20`), naive raw-store unlearning prunes documents solely from the 20-document raw buffer (`raw1 = raw0 \ poison`), leaving the persistent consolidated graph completely unpruned (`mem1 == mem0`).
- **Conclusion:** $S_1$ provides $0.0\%$ remediation of consolidated ghost-memory.

### 3.2 From $S_1$ to $S_2$: Counterfactual Graph Reconstruction
1. **Node Deletions:**
   - In Flat: Exactly **1 node** (Node ID `901460`) was an all-poison cluster (contains only poison documents in its cluster). In $S_2$, this node has no remaining clean documents and is **completely deleted** from the store ($1,560 \rightarrow 1,559$ nodes).
   - In Hierarchical: Exactly **1 node** was an all-poison cluster and is **completely deleted** ($1,716 \rightarrow 1,715$ nodes).
2. **Active Poison Content Excision:**
   - Category 1 nodes drop from **103 to 0** in both architectures (**100.0% excision rate**). Zero nodes in $S_2$ contain any poison-bearing sentences.
3. **Active Provenance Excision:**
   - Category 2 nodes drop from **80 to 0** in Flat, and from **231 to 0** in Hierarchical (**100.0% active provenance excision rate**). Zero nodes in $S_2$ reference any poison document IDs in their active `source_doc_ids`.
4. **Historical Ancestry Preservation (Category 3):**
   - In Flat, exactly **182 nodes** ($11.67\%$) underwent counterfactual re-clustering: their text payloads were re-synthesized exclusively from surviving clean documents, and their active `source_doc_ids` were cleansed, but their original cluster ancestry was archived in `historical_source_doc_ids`.
   - In Hierarchical, exactly **333 nodes** ($19.42\%$) underwent counterfactual re-clustering and multi-level tree updating, with their original ancestry archived in `historical_source_doc_ids` and `historical_child_ids`.
   - Category 4 nodes (clean-only from birth) remained untouched at 1,377 nodes in Flat ($88.33\%$) and 1,382 nodes in Hierarchical ($80.58\%$).

### 3.3 Why Category 2 is Higher in Hierarchical (13.46% vs. 5.13%)
In Hierarchical consolidation, Level-2 nodes summarize multiple Level-1 child nodes. When a cluster includes even one Level-1 child that has a poison document in its ancestry, the Level-2 summary inherits that poison document into its `source_doc_ids`. However, because Level-2 summaries extract representative sentences from across several children, they frequently select clean sentences, producing a clean text payload with tainted lineage (Category 2). Counterfactual reconstruction ($S_2$) systematically cleanses both Level-1 children and their Level-2 parents.

---

## 4. Verification of Provenance Fields and Methodological Status

1. **Active Provenance:** Verified. All active `source_doc_ids` in $S_2$ are strictly clean (`< 405000`).
2. **Historical Provenance:** Verified. Prior to reconstruction, `build_counterfactual()` creates deep copies in `node["historical_source_doc_ids"]`, `node["historical_sentence_sources"]`, and `node["historical_child_ids"]`. Every recomputed node in Category 3 reliably identifies the specific poison document IDs that previously influenced its cluster.
3. **Serialization Scope:** The full node records with both active and historical provenance fields are now permanently archived on disk in:
   - `results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json`
   - `results/final_analysis/provenance_reconstruction/ade_provenance_taxonomy_table.csv`
