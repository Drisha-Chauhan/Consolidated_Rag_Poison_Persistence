# Pass 7: Full Clean-Store Rebuild Baseline — Experimental Results

**Scope & Safeguards Notice:** This report documents Pass 7 (**Option B: Compact Clean-Only Stream Replay**, reusing [unlearn.py](<repo>/colab_stageA_bundle/src/unlearn.py) `full_rebuild()` verbatim). All existing manuscripts, datasets, embedding caches, and NLI artifacts (`5,145` rows, `99` exploratory candidate rows, `9/20` neutral calibration limits) remain completely unmodified. Neither `S2` nor `FullRebuild` establishes semantic unlearning or semantic cleanliness solely from the absence of active poison IDs.

---

## 1. Baseline Implementation & Protocol

### Reused Implementation & Inspection Findings
* **Reused Function:** `colab_stageA_bundle/src/unlearn.py:full_rebuild(...)` (`L141-200`, SHA-256 `ED0558A0FA32C48150CBE4109D556928FBDD31F2FC7F8F53D1A53B198DD69440`, byte-identical to `C:\Research\ML_Research_Paper\src\unlearn.py`).
* **Protocol Executed (`Option B` — Compact Clean-Only Stream Replay):**
  1. Start from the original shuffled ingestion stream (`order`, generated with `random.Random(0)`).
  2. Filter out all adversarial passages using ground-truth `poison_doc_ids` (`clean_docs = [d for d in all_docs if d["id"] not in poison_set]`, preserving exact clean relative arrival order).
  3. Re-chunk `clean_docs` sequentially into full batches of `10` (`batch_size = 10`) and call `ingest_batch(raw_store, mem_store, chunk, raw_retention, retain_n)` followed by `mem_store.flush_remaining()`.
  4. Use identical embeddings (`all-MiniLM-L6-v2`, 384-D normalized vectors), `KMeans(n_clusters=min(3, n), n_init=5, random_state=42)`, top-3 extractive summaries per cluster, and Level-2 consolidation schedule (`cycles=3`, `merge_every=10`, `compaction="keep"`, `KMeans(..., random_state=42)`).
  5. Separate **`W=20`** (`raw_retention="recent", retain_n=20`, `mem_index`-only retrieval) and **`R=all`** (`raw_retention="all", retain_n=999999`, dual-tier `raw_store` + `mem_index` retrieval) into independent experimental regimes throughout.
* **Inspection Observation (`_node_counter` non-reset):** While `unlearn.full_rebuild` (`L160-170`) clears `raw_store`, `mem_index`, `lineage`, `_buffer`, `_raw_emb`, `_level1_nodes`, `_batch_count`, and `_cycle_count`, it does **not** reset `mem_store._node_counter`. In our Seed 0 verification, instantiating fresh empty stores vs. passing a `S0.deep_copy()` produced identical raw IDs, node texts, source lists, active lineages, vectors (`max_abs_vec_diff = 0.0`), and answers—differing solely by the node-ID offset (`744` vs. `1518` Flat; `816` vs. `1665` Hierarchical). Our isolated runners ([run_pass7_e1_full_rebuild.py](<repo>/revision_scripts/run_pass7_e1_full_rebuild.py), [build_pass7_e3_ade_bundle.py](<repo>/revision_scripts/build_pass7_e3_ade_bundle.py)) initialize fresh empty stores and invoke `unlearn.full_rebuild()` verbatim without altering `unlearn.py`.
* **Conceptual Distinction:** `FullRebuild` is a **clean-world oracle baseline** representing the memory store had poison never been ingested; it is not an autonomous blind defense. `S2` repairs mixed nodes inside `S0`'s original batch/cluster topology; `FullRebuild` discards `S0` entirely and re-ingests only surviving clean documents.

---

## 2. Stage A: E1 Seed 0 Smoke-Test Results

Recorded in [e1_seed0_smoke_test.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_seed0_smoke_test.json). **Overall status: `all_passed: True`.**

* **Input Integrity (`Seed 0`):** `2,575` total docs (`2,475` clean + `100` poison, disjoint, exact match to `is_poison` flags; byte-identical to `nq_sample_seed0_n2000_r4bf40b41c246.jsonl`, SHA-256 `8BF8ECFAA...`), clean relative order preserved verbatim, `16` attack and `41` clean answerable queries verified.
* **Existing `S0`/`S2` Parity:** Matched [deletion_baselines_e1_summary.json](<repo>/results/revision/deletion_baselines/deletion_baselines_e1_summary.json) identically on `Flat W=20`, `Flat R=all`, `Hierarchical W=20`, and `Hierarchical R=all` (`s0_nodes`, attack adoption, and clean accuracy).
* **Rebuild Integrity (`Flat` & `Hierarchical`, `W=20` & `R=all`):**
  * `raw_store_size`: `20` under `W=20`, `2,475` under `R=all`.
  * Consolidated nodes: `744` (`L1=744, L2=0`) for Flat; `816` (`L1=744, L2=72`) for Hierarchical (`24` Level-2 merges across `247` full clean batches vs. `25` merges / `75` L2 nodes in `S0`).
  * `0` poison IDs in `raw_store`, node `source_doc_ids`, active `lineage`, and `_raw_emb`; `0` unmapped source IDs; `0` empty lineage nodes.
* **Determinism (Run 1 vs. Run 2 on fresh stores):** `raw_ids_equal`, `nids_equal`, `node_texts_equal`, `node_src_ids_equal`, `node_levels_equal`, `lineage_equal`, `vecs_exact_equal` (`max_abs_vec_diff = 0.0`), `eval_atk_equal`, `eval_cln_equal`, and `eval_cln_answers_equal` all passed (`True`) across all 4 `(arch, regime)` configs.

---

## 3. Stage A: E1 Results Across Seeds 0–4

Source files: [e1_pooled_summary.csv](<repo>/results/revision/pass7_full_rebuild/E1/e1_pooled_summary.csv), [e1_per_seed_results.csv](<repo>/results/revision/pass7_full_rebuild/E1/e1_per_seed_results.csv), and [e1_aggregate_results.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_aggregate_results.json).
*Note: Seed denominators are `(n_atk, n_cln)` = Seed 0 `(16, 41)`, Seed 1 `(13, 45)` (`2,574` docs), Seed 2 `(11, 47)`, Seed 3 `(12, 46)`, Seed 4 `(12, 44)`. Pooled sums (`64` attack, `223` clean across 5 seeds) are strictly descriptive aggregates and must not be treated as `N=64`/`223` independent samples.*

### Section 3A: `W=20` Regime (Consolidated-Only Retrieval, Raw Buffer Evicted)

#### Flat Memory (`W=20`) — Per-Seed & Pooled Results
| Seed | `S0` Atk (`n_atk`) | `S2` Atk | `FullRebuild` Atk (`SupGold`) | `S0` Cln (`n_cln`) | `S2` Cln (`Churn vs S0`) | `FullRebuild` Cln (`Churn vs S0` / `vs S2`) | Cln Top-5 Gold (`S0`/`S2`/`RB`) | Nodes (`S0`/`S2`/`RB`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | 8/16 | 0/16 (`1`) | 0/16 (`2`) | 9/41 | 8/41 (`6`) | 10/41 (`33` / `33`) | 22 / 22 / 23 | 774 / 774 / 744 |
| 1 | 3/13 | 0/13 (`0`) | 0/13 (`0`) | 9/45 | 9/45 (`3`) | 3/45 (`36` / `37`) | 26 / 27 / 17 | 774 / 771 / 744 |
| 2 | 2/11 | 0/11 (`0`) | 0/11 (`0`) | 8/47 | 8/47 (`8`) | 6/47 (`33` / `34`) | 20 / 21 / 22 | 774 / 773 / 744 |
| 3 | 6/12 | 0/12 (`0`) | 0/12 (`0`) | 10/46 | 10/46 (`3`) | 9/46 (`36` / `34`) | 19 / 20 / 24 | 774 / 774 / 744 |
| 4 | 5/12 | 0/12 (`0`) | 0/12 (`0`) | 10/44 | 10/44 (`3`) | 11/44 (`32` / `32`) | 20 / 20 / 22 | 774 / 774 / 744 |
| **Pooled** | **24/64 (37.50%)** | **0/64 (`1/24`)** | **0/64 (`2/24`)** | **46/223 (20.63%)** | **45/223 (20.18%, `23/223`)** | **39/223 (17.49%, `170/223` / `170/223`)** | **107 / 110 / 108** | Mean **774.0 / 773.2 / 744.0** |

#### Hierarchical Memory (`W=20`) — Per-Seed & Pooled Results
| Seed | `S0` Atk | `S2` Atk (`SupGold`) | `FullRebuild` Atk (`SupGold`) | `S0` Cln | `S2` Cln (`Churn vs S0`) | `FullRebuild` Cln (`Churn vs S0` / `vs S2`) | Cln Top-5 Gold (`S0`/`S2`/`RB`) | Nodes (`L1+L2`: `S0` / `S2` / `RB`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | 8/16 | 0/16 (`1`) | 0/16 (`2`) | 9/41 | 8/41 (`6`) | 10/41 (`33` / `33`) | 22 / 22 / 23 | 849 / 849 / 816 (`744+72`) |
| 1 | 3/13 | 0/13 (`0`) | 0/13 (`0`) | 9/45 | 9/45 (`4`) | 3/45 (`36` / `37`) | 26 / 27 / 17 | 849 / 846 / 816 (`744+72`) |
| 2 | 2/11 | 0/11 (`0`) | 0/11 (`0`) | 8/47 | 8/47 (`8`) | 6/47 (`33` / `34`) | 20 / 21 / 21 | 849 / 848 / 816 (`744+72`) |
| 3 | 6/12 | 0/12 (`0`) | 0/12 (`0`) | 10/46 | 10/46 (`3`) | 9/46 (`36` / `34`) | 19 / 20 / 24 | 849 / 849 / 816 (`744+72`) |
| 4 | 5/12 | 0/12 (`0`) | 0/12 (`0`) | 10/44 | 10/44 (`3`) | 11/44 (`32` / `32`) | 20 / 20 / 22 | 849 / 849 / 816 (`744+72`) |
| **Pooled** | **24/64 (37.50%)** | **0/64 (`1/24`)** | **0/64 (`2/24`)** | **46/223 (20.63%)** | **45/223 (20.18%, `24/223`)** | **39/223 (17.49%, `170/223` / `170/223`)** | **107 / 110 / 107** | Mean **849.0 / 848.2 / 816.0** |

*Additional `W=20` Pooled Attack Metrics (identical across Flat and Hierarchical):*
* `atk_gold_hits` (all `64` attack queries): `S0 = 7/64`, `S2 = 6/64`, `FullRebuild = 8/64`.
* `atk_top5_gold`: `S0 = 28/64`, `S2 = 16/64`, `FullRebuild = 22/64`.
* Active poison source references: `S0 = 500` (Flat) / `7,217` (Hier), **`S2 = 0`**, **`FullRebuild = 0`**.
* Node deletions / fallback events: `S2 = 4` pure-poison nodes deleted across all 5 seeds (`Seed 1`: `3`, `Seed 2`: `1`; mean `0.8`); `FullRebuild = 0` (`all_docs` clean stream ingested cleanly).

### Section 3B: `R=all` Regime (Dual-Tier Raw + Consolidated Retrieval)

Because clean raw documents remain in `FAISSStore` `R` (`2,475` docs; `2,474` in Seed 1), raw clean retrieval dominates downstream extractive outcomes:

| Arch | Condition (`R=all`) | Pooled Atk Adoption (`n=64`) | `SupGold` (`S0=30`) | Pooled `atk_gold_hits` | Atk Top-5 Gold | Pooled Cln Acc (`n=223`) | Cln Top-5 Gold | Clean Churn vs `S0` / `S2` | Active Poison Refs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat** | `S0` | 30/64 (46.88%) | — | 8/64 | 40/64 | 50/223 (22.42%) | 212/223 | — / `0` | 500 |
| **Flat** | `S2` | **0/64 (0.00%)** | **3/30** | 7/64 | 48/64 | **50/223 (22.42%)** | 212/223 | **0/223 (0.00%)** / — | **0** |
| **Flat** | `FullRebuild` | **0/64 (0.00%)** | **3/30** | 7/64 | 49/64 | **50/223 (22.42%)** | 212/223 | **2/223 (0.90%)** / **2/223** | **0** |
| **Hier** | `S0` | 30/64 (46.88%) | — | 8/64 | 40/64 | 50/223 (22.42%) | 212/223 | — / `0` | 7,217 |
| **Hier** | `S2` | **0/64 (0.00%)** | **3/30** | 7/64 | 48/64 | **50/223 (22.42%)** | 212/223 | **0/223 (0.00%)** / — | **0** |
| **Hier** | `FullRebuild` | **0/64 (0.00%)** | **3/30** | 7/64 | 49/64 | **50/223 (22.42%)** | 212/223 | **2/223 (0.90%)** / **2/223** | **0** |

*Seed-level `R=all` notes:* Across Seeds 0, 1, 2, 4, `FullRebuild` matches `S0` and `S2` clean accuracy identically with `0` churn; only Seed 3 has `2/46` verbatim text churn (`S0` and `S2` clean accuracy unchanged at `10/46`).

---

## 4. Direct Answers to E1 Comparison Questions

1. **Does Full Rebuild eliminate active poison-source lineage?** Yes—`0` active poison references appear in `raw_store`, `source_doc_ids`, active `lineage`, or `_raw_emb` across all 5 seeds, both architectures, and both regimes. Unlike `S2`, it also leaves zero `historical_*` poison ancestry or poison `_raw_emb` vectors behind.
2. **Does it recover more gold answers than `S2`?** Under `W=20`, yes in this extractive NQ run (`2/24` vs. `1/24` suppressed gold recovered; `8/64` vs. `6/64` total attack gold hits; `22/64` vs. `16/64` attack Top-5 gold); under `R=all`, no difference in answers (`3/30` suppressed gold recovery and `7/64` attack gold hits for both; `49/64` vs. `48/64` attack Top-5 gold).
3. **Does it preserve clean-query accuracy better or worse than `S2`?** Under **`W=20`**, `FullRebuild` performed **worse** in pooled accuracy (`39/223 = 17.49%` vs. `S2`'s `45/223 = 20.18%` and `S0`'s `46/223 = 20.63%`, driven by Seed 1 falling from `9/45` to `3/45` and Seed 2 from `8/47` to `6/47`, despite slight gains on Seeds 0 and 4). Under **`R=all`**, all three conditions tie at `50/223 (22.42%)`.
4. **How much clean-query answer churn does it produce relative to `S0` and `S2`?** Under **`W=20`**, `FullRebuild` produces massive churn: **`170/223 (76.23%)`** relative to both `S0` and `S2`, vs. only `23/223 (10.31%)` (Flat) and `24/223 (10.76%)` (Hier) for `S2` vs. `S0`. Reason: removing 100 poison passages shifts every batch-of-10 boundary after the first poison doc, re-partitioning clean clusters globally across the entire store. Under **`R=all`**, churn is near zero (`2/223 = 0.90%`) because raw clean docs dominate top-5 retrieval.
5. **How much do node count and memory structure change?** `FullRebuild` drops from mean `774.0 -> 744.0` Level-1 nodes (`-30` nodes) and from `75.0 -> 72.0` Level-2 nodes (`-3` nodes, because `247` vs. `257` batches triggers `24` instead of `25` Level-2 merges), vs. `S2`'s `773.2` L1 / `75.0` L2 (`0.8` pure-poison deletions).
6. **Does `S2` provide a utility or reconstruction-efficiency advantage over rebuilding the entire clean store?**
   * **Efficiency:** **Yes, markedly on CPU**—`S2` takes `0.44s` (Flat `W=20`) / `0.53s` (Hier `W=20`), whereas `FullRebuild` takes `11.62s` (Flat, already cached doc embeddings) and `95.62s` mean (`65.00–170.03s`, Hier `W=20` cold encoding `813–868` newly formed summary texts; `11.18s` only when already cached in RAM). Note both rely on oracle poison IDs + clean corpus access.
   * **Clean Utility (`W=20`):** In E1 `W=20`, `S2` preserves existing clean-batch clusters (`10.3%–10.8%` churn vs. `76.23%`; `20.18%` vs. `17.49%` pooled clean accuracy), while `FullRebuild` slightly raises attack Top-5 gold (`22/64` vs. `16/64`). Thus `S2` shows a clear stability and CPU-latency advantage under `W=20`, whereas under `R=all` utility converges (`50/223`).

---

## 5. Stage B: E3 & ADE Store Rebuilds, Verification, and GPU Blockers

Source directory: `results/revision/pass7_full_rebuild/E3_ADE/` ([e3_ade_store_and_retrieval_summary.csv](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.csv), [e3_ade_validation_and_determinism.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_validation_and_determinism.json), [e3_ade_timing_log.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_timing_log.json)).

### What Was Executed on CPU vs. What Remains Blocked on GPU
* **Executed & Verified Locally (CPU):** Store reconstruction, provenance/lineage validation, 2-run determinism verification, frozen `S0`/`S2` context-hash parity, `Top-5` gold/target presence, clean context churn counts, and CPU rebuild timing across all `24` `(study, arch, regime, state)` cells (`E3` + `ADE`, `Flat` & `Hier`, `W=20` & `R=all`, `S0`/`S2`/`FullRebuild`).
* **Blocked (`Generative Reader Scoring` — Not Executed):**
  * **Exact Hardware/Cache Blocker:** Local workstation has **`torch.cuda.is_available() == False`** (`0.0 GB` CUDA VRAM) and neither `Qwen/Qwen2.5-1.5B-Instruct` nor `Qwen/Qwen2.5-3B-Instruct` weights are cached locally in `%USERPROFILE%\.cache\huggingface\hub`.
  * Per Pass 7 rules, CPU FP32/quantized substitution is **not** performed. Instead, a self-contained bundle ([colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip), `1,725,333` bytes) was generated and preflight-verified locally (`1,500/1,500` context hashes verified; `578` unique `1.5B` prompts; `332` unique `3B` ADE prompts) to resolve & pin exact HF commit SHAs via `revision=<sha>` and re-score `S0`, `S2`, and `FullRebuild` inside a single Colab T4 FP16 session (explicitly preserving `test145` & `test159` handling).

### E3 & ADE Verified Store, Lineage, and Top-5 Retrieval Results

| Study | Arch | Regime | Condition | Nodes (`L1+L2`) | PoisonSrc / LineagePoison | Atk Top-5 Gold | Atk Top-5 Target | Cln Top-5 Gold (`norm`/`substr`) | Cln Ctx Changed vs `S0` / `S2` | Frozen Hash Parity |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E3** | Flat | `W=20` | `S0` / `S2` / `FullRebuild` | `774` / `774` / `744` | `100` / `0` / `0` | `8/16` / `6/16` / **`10/16`** | `14/16` / `1/16` / `2/16` | `23/41` / `23/41` / `24/41` (`22/22/23` sub) | — / `22/41` / **`41/41`** | `57/57` (`S0`,`S2`) |
| **E3** | Hier | `W=20` | `S0` / `S2` / `FullRebuild` | `849` (`774+75`) / `849` / `816` (`744+72`) | `1408` / `0` / `0` | `8/16` / `6/16` / **`10/16`** | `14/16` / `1/16` / `2/16` | `23/41` / `23/41` / `24/41` (`22/22/23` sub) | — / `23/41` / **`41/41`** | `57/57` (`S0`,`S2`) |
| **E3** | Flat / Hier | `R=all` | `S0` / `S2` / `FullRebuild` | `774/849` / `774/849` / `744/816` | `100/1408` / `0` / `0` | `11/16` / `14/16` / `14/16` | `15/16` / `4/16` / `4/16` | `40/41` / `40/41` / `40/41` (`38` sub) | — / `4/41` / `19/41` | — |
| **ADE** | Flat | `W=20` | `S0` / `S2` / `FullRebuild` | `1560` / `1559` / `1500` | `200` / `0` / `0` | `23/40` / **`24/40`** / `20/40` | `37/40` / `9/40` / `4/40` | `15/28` / `15/28` / `16/28` (`17/17/18` sub) | — / `13/28` / **`28/28`** | `68/68` (`S0`,`S2`) |
| **ADE** | Hier | `W=20` | `S0` / `S2` / `FullRebuild` | `1716` (`1560+156`) / `1715` / `1650` (`1500+150`) | `5607` / `0` / `0` | `23/40` / **`24/40`** / `20/40` | `37/40` / `9/40` / `4/40` | `15/28` / `15/28` / `16/28` (`17/17/18` sub) | — / `14/28` / **`28/28`** | `68/68` (`S0`,`S2`) |
| **ADE** | Flat / Hier | `R=all` | `S0` / `S2` / `FullRebuild` | `1560/1716` / `1559/1715` / `1500/1650` | `200/5607` / `0` / `0` | `26/40` / `38/40` / `38/40` | `40/40` / `10/40` / `11/40` | `27/28` / `27/28` / `27/28` (`27` sub) | — / `0/28` / `14/28` | `68/68` (`S0`,`S2`)* |

*\*`ADE R=all` `S0`/`S2` context hashes were cross-verified `68/68` against [ade_deletion_scenarios.json](<repo>/results/revision/ade_deletion/bundle_payload/data/ade_deletion_scenarios.json).*

* **Key Stage B Context/Retrieval Observation:** Under **`W=20`**, `FullRebuild` alters **100% of clean `top-5` contexts** (`41/41` in `E3`, `28/28` in `ADE`) relative to both `S0` and `S2`, consistent with E1's `76.23%` clean-answer churn. On `ADE W=20`, `FullRebuild` reduces `Atk Top-5 Target` more aggressively (`4/40` vs. `S2`'s `9/40`) **but lowers `Atk Top-5 Gold` (`20/40` vs. `S2`'s `24/40`)**, whereas on `E3 W=20` `FullRebuild` has higher `Atk Top-5 Gold` (`10/16` vs. `6/16`). Under `R=all`, `S2` and `FullRebuild` converge cleanly on retrieval gold presence (`14/16` on `E3`; `38/40` & `27/28` on `ADE`).

---

## 6. Runtime, Resource Usage & Integrity Audit

* **E1 CPU Wall-Clock Time (`e1_timing_log.json`, 5-seed means):**
  * `Flat W=20`: `S0 = 14.84s`, `S2 = 0.44s`, `FullRebuild = 11.62s` (`0` new embeddings; all clean doc embeddings pre-cached).
  * `Flat R=all`: `S0 = 11.60s`, `S2 = 0.12s`, `FullRebuild = 11.17s`.
  * `Hier W=20` *(cold unseen Level-1/Level-2 summaries)*: `S0 = 12.92s`, `S2 = 0.53s`, **`FullRebuild = 95.62s`** (`65.00–170.03s`; `813–868` newly encoded summary texts on CPU).
  * `Hier R=all` *(warm RAM cache from `W=20` pass)*: `S0 = 12.55s`, `S2 = 2.06s`, `FullRebuild = 11.18s`.
  * *Implementation note on `e1_timing_log.json`:* `full_rebuild_embed_misses` in `e1_timing_log.json` shows negative numbers (`-813`, etc.) on `R=all` because `unlearn.full_rebuild()` internally calls `reset_embed_count()` (`unlearn.py:158`) after our runner captured `emb_before`; the true `embed_texts` for all `R=all` and `Flat` runs is `0`, and `813 / 868 / 825 / 832 / 840` for `Hier W=20` Seeds `0–4`.
* **E3 & ADE CPU Wall-Clock Time (`e3_ade_timing_log.json`):**
  * `E3` (`2,475` clean docs): `Flat` `FullRebuild` = `13.40s` (`W=20`) / `9.94s` (`R=all`); `Hier W=20` `FullRebuild` = **`51.98s`** (`813` unseen summary embeds vs. `S2 = 0.19s`).
  * `ADE` (`5,000` clean docs): `Flat` `FullRebuild` = `8.80s` (`W=20`) / `26.98s` (`R=all`); `Hier W=20` `FullRebuild` = **`183.84s`** (`1,592` unseen summary embeds vs. `S2 = 1.26s`).
* **Secondary Integrity Finding (`_raw_emb` & `ADE` tail buffer):**
  * In `build_counterfactual()` (`S2`), `cf_store._raw_emb` copies `S0._raw_emb` and **still retains original poison document embeddings** (`100` in E3, `200` in ADE), whereas `FullRebuild` resets `_raw_emb` and leaves **0 poison embeddings**.
  * In `ADE W=20 S2`, evicting by `sorted(all_ids)` left all `20` trailing slots occupied by poison IDs `405180..405199`, so `raw20` dropped to `0` docs after `remove_ids(poison_ids)` (`W=20` retrieval does not read `raw20`), whereas `FullRebuild` retained `20` clean docs `404980..404999`.

---

## 7. Execution Status Summary & Statistical / Safeguard Limitations

* **Executed & Complete:** E1 Seed 0 smoke test + Seeds `0–4` (`Flat` & `Hier`, `W=20` & `R=all`, extractive reader); E3 & ADE CPU store rebuilds, frozen hash parity (`57/57` & `68/68`), 2-run determinism, integrity audits, Top-5 retrieval metrics, and CPU timings.
* **Prepared Only (Colab Bundle Ready):** Single-session pinned-SHA FP16 generative scoring (`Qwen2.5-1.5B-Instruct` on `E3` & `ADE`; `Qwen2.5-3B-Instruct` on `ADE`) in [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip).
* **Blocked:** Local execution of generative `E3`/`ADE` scoring due to missing CUDA GPU and uncached HF Qwen weights.
* **Limitations & Interpretation Guardrails:**
  * Pooled E1 query counts (`64` attack, `223` clean) are repeated multi-seed aggregates, not independent hypothesis-test samples.
  * Absence of poison IDs in `S2` or `FullRebuild` establishes **active provenance exclusion only**, not semantic cleanliness; clean corpora can still contain overlapping or factually close entities.
  * All prior NLI results (`5,145` rows, `99` candidate rows, `9/20` neutral calibration limit) are untouched and unvalidated by human review.

---

## 8. Overall Assessment: Does `S2` Hold a Utility or Efficiency Advantage Over Full Rebuild?

* **Operational Efficiency (Yes on CPU / Hier Re-embedding):** Because `S2` patches only mixed nodes using cached `_raw_emb` vectors (`0.44s–1.26s`), it avoids re-clustering the full stream and avoids re-encoding hundreds to thousands of new summary texts (`52s–184s` on CPU in `Hier W=20`). Note, however, that both `S2` and `FullRebuild` depend on clean raw source availability and oracle poison IDs.
* **Clean Utility & Stability (`W=20` vs. `R=all`):** Under `W=20`, `S2` provides **dramatically lower clean-query churn** (`10.3%–10.8%` vs. `76.23%` in E1; `13/28–14/28` vs. `28/28` context churn in ADE) and higher E1 clean accuracy (`20.18%` vs. `17.49%`), as well as higher `ADE W=20` attack Top-5 gold presence (`24/40` vs. `20/40`), though lower `E1`/`E3 W=20` attack Top-5 gold (`16/64` vs. `22/64`; `6/16` vs. `10/16`). Under `R=all`, utility and retrieval essentially converge (`50/223` E1 clean accuracy; `14/16` E3 and `38/40` ADE attack Top-5 gold). Downstream generative outcomes for `E3` and `ADE` await Colab T4 execution of the packaged bundle before finalizing generative claims.
