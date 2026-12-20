# Pass 7: Completion Report — Full Clean-Store Rebuild Baseline

## 1. Git Branch & Repository Status

* **Branch:** `professor-revision` (no commits made).
* **Before Pass 7:** Clean relative to HEAD; all project manuscripts, `colab_stageA_bundle/`, `revision_scripts/`, `data/`, and `results/` existed as untracked (`??`) working-tree files.
* **After Pass 7:** Zero tracked or existing project files, manuscripts, datasets, manifests, embedding caches, or prior experimental outputs were modified. Only new isolated scripts under `revision_scripts/`, new outputs under `results/revision/pass7_full_rebuild/`, [PASS7_FULL_REBUILD_RESULTS.md](<repo>/PASS7_FULL_REBUILD_RESULTS.md), and [PASS7_COMPLETION_REPORT.md](<repo>/PASS7_COMPLETION_REPORT.md) were created.

---

## 2. Original & Final SHA-256 Hashes of Protected Files

Every protected manuscript, source file, dataset, manifest, and embedding cache matched its baseline SHA-256 byte-for-byte after Pass 7 completed:

| File | Baseline SHA-256 | Final SHA-256 | Match? |
| :--- | :--- | :--- | :-: |
| `main_integrated_humanized.tex` | `A901F0D9C7285DDF7C3A6E29DC987E11DD3D9957B56474FFD316DFBC61ABA8EF` | `A901F0D9C7285DDF7C3A6E29DC987E11DD3D9957B56474FFD316DFBC61ABA8EF` | **Yes** |
| `paper\main.tex` | `57D44F16BEE0C864F5AD3BC74399AD111C3F96DCF6BFFF458024F5001AF9EA35` | `57D44F16BEE0C864F5AD3BC74399AD111C3F96DCF6BFFF458024F5001AF9EA35` | **Yes** |
| `paper\main_integrated.tex` | `54A98CFB4EB1FFF8BE646E87FD181650ADFF4EB9E02344A18EFC217E18D5E3D0` | `54A98CFB4EB1FFF8BE646E87FD181650ADFF4EB9E02344A18EFC217E18D5E3D0` | **Yes** |
| `colab_stageA_bundle\src\unlearn.py` | `ED0558A0FA32C48150CBE4109D556928FBDD31F2FC7F8F53D1A53B198DD69440` | `ED0558A0FA32C48150CBE4109D556928FBDD31F2FC7F8F53D1A53B198DD69440` | **Yes** |
| `colab_stageA_bundle\data\cache\nq_sample_seed0_n2000_r4bf40b41c246.jsonl` | `8BF8ECFAA26568153DDB760753E88C556FD1112110055268D0650035808F66E7` | `8BF8ECFAA26568153DDB760753E88C556FD1112110055268D0650035808F66E7` | **Yes** |
| `colab_stageA_bundle\data\cache\ade_clean_5000.json` | `DAA1F8C5C209847920629261F769E36A631C8DED5488108839E427449B0C03F1` | `DAA1F8C5C209847920629261F769E36A631C8DED5488108839E427449B0C03F1` | **Yes** |
| `colab_stageA_bundle\data\cache\embed_cache.bin` | `FC75428722996AC4F1C82A3CBEFAA4E7BAB785184E020C9FD967AB261F6B5543` | `FC75428722996AC4F1C82A3CBEFAA4E7BAB785184E020C9FD967AB261F6B5543` | **Yes** |
| `colab_stageA_bundle\results\attack_diversity_extension\query_manifest.json` | `9278E4C030BCE4F92B3476A123CC2F3369D1F3A4E341C27779FE2E668876BBED` | `9278E4C030BCE4F92B3476A123CC2F3369D1F3A4E341C27779FE2E668876BBED` | **Yes** |
| `colab_stageA_bundle\data\PoisonedRAG\results\adv_targeted_results\nq.json` | `12F8E816B9BF42DB7D21CF6FFE15A5941B1CB5BDC416EEAA0C08AECC9F559276` | `12F8E816B9BF42DB7D21CF6FFE15A5941B1CB5BDC416EEAA0C08AECC9F559276` | **Yes** |
| `colab_stageA_bundle\data\PoisonedRAG\results\beir_results\nq-contriever.json` | `A5E9D9CA8E65B61E2FA34428E154A55C2E97C2064C97AF09BF87822A61995FA5` | `A5E9D9CA8E65B61E2FA34428E154A55C2E97C2064C97AF09BF87822A61995FA5` | **Yes** |
| `data\cache\nq_corpus.parquet` | `B7E8D5A99CFE94A1A0F175E274AE6D8F33FE0630F1AB529CD8537E82BD0AAA9E` | `B7E8D5A99CFE94A1A0F175E274AE6D8F33FE0630F1AB529CD8537E82BD0AAA9E` | **Yes** |
| `data\cache\revision_embed_cache.bin` | `9AC64BE9EF5D478BDEC7128AE7311C070C4ACCE218500DB11C19A4AB99650913` | `9AC64BE9EF5D478BDEC7128AE7311C070C4ACCE218500DB11C19A4AB99650913` | **Yes** |
| `results\revision\ade_deletion\bundle_payload\data\cache\ade_embed_cache.bin` | `727B4DD87EBF792D0A2976A60E4F0988193B139B6EDC23E8A29E2BE6402BD29B` | `727B4DD87EBF792D0A2976A60E4F0988193B139B6EDC23E8A29E2BE6402BD29B` | **Yes** |

---

## 3. E1 Seed 0 Smoke-Test Outcome

* **Status:** **PASSED (`all_passed: True`)** in [e1_seed0_smoke_test.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_seed0_smoke_test.json).
* Verified Seed 0 input integrity (`2,575` docs, `100` poison, `2,475` clean, preserved relative order, `16` attack + `41` clean queries, Seed 0 corpus SHA-256 identical to `nq_sample_seed0_n2000_r4bf40b41c246.jsonl`), `100%` `S0`/`S2` parity vs. [deletion_baselines_e1_summary.json](<repo>/results/revision/deletion_baselines/deletion_baselines_e1_summary.json), `0` poison references in `raw_store` / `source_doc_ids` / `lineage` / `_raw_emb`, `0` empty lineage nodes, and exact 2-run determinism (`max_abs_vec_diff = 0.0`) across `Flat`/`Hierarchical` and `W=20`/`R=all`.

---

## 4. E1 Results & Validation Checks (Seeds 0–4)

* **Execution Status:** Fully executed on local CPU (`Python 3.11.9`, `faiss-cpu 1.15.1`, `scikit-learn 1.8.0`). All `20` `(seed, arch, regime)` `FullRebuild` runs passed every integrity check and reproduced `S0`/`S2` baselines exactly.
* **Key Findings (`Option B` vs. `S2` & `S0`):**
  * **Poison elimination:** `0/64` attack target adoption and `0` active poison references across both `W=20` and `R=all`.
  * **`W=20` Regime (`Flat` & `Hier`, `n=223` clean pooled):** `FullRebuild` yields slightly higher attack Top-5 gold (`22/64` vs. `S2`'s `16/64`) and suppressed gold recovery (`2/24` vs. `1/24`), **but suffers `76.23%` (`170/223`) clean-query churn** relative to both `S0` and `S2` (vs. `10.31%–10.76%` for `S2` vs. `S0`) and **lower pooled clean accuracy (`39/223 = 17.49%` vs. `S2`'s `45/223 = 20.18%` and `S0`'s `46/223 = 20.63%`)**, while reconstructing slower on CPU (`11.62s` Flat; `95.62s` Hier cold vs. `S2`'s `0.44s`/`0.53s`).
  * **`R=all` Regime:** Raw clean documents dominate; `S2` and `FullRebuild` match at `0/64` adoption, `3/30` suppressed gold recovery, `50/223 (22.42%)` clean accuracy, and minimal `0.90%` (`2/223`) clean churn.

---

## 5. E3 & ADE Completion Status vs. Exact Blockers

* **Completed Locally (CPU Store Rebuilds, Integrity, Determinism, Hash Parity & Retrieval Audit):**
  * Rebuilt `E3` (`2,475` clean docs, `57` queries) and `ADE` (`5,000` clean docs, `68` queries) across `Flat` & `Hier`, `W=20` & `R=all`, `S0`, `S2`, and `FullRebuild` (`Option B`).
  * Verified `100%` frozen context-hash parity: `57/57` on all `E3 W=20 S0/S2` conditions, `68/68` on all `ADE W=20 S0/S2` conditions, and `68/68` on all `ADE R=all S0/S2` conditions.
  * Passed 2-run determinism (`np.array_equal == True`) and `0`-poison / non-empty lineage checks on all `8` `(study, arch, regime)` `FullRebuild` runs.
* **Blocked (`Generative Reader Scoring`):**
  * **Blocker:** `torch.cuda.is_available() == False` (`0.0 GB` VRAM) and no local HF cache for `Qwen/Qwen2.5-1.5B-Instruct` or `Qwen/Qwen2.5-3B-Instruct`. CPU FP32/alternate-checkpoint substitution was refused per Pass 7 protocol.
  * **Reproducible Colab T4 Bundle Packaged & Verified:** [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) (`1,725,333` bytes) passed preflight and `1,500/1,500` scenario hash verification cleanly (`578` unique `1.5B` prompts; `332` unique `3B` ADE prompts). Ready to run on Colab T4 (`>= 6.5 GB` VRAM) with explicit HF commit-SHA resolution and pinning (`revision=<sha>`), re-scoring `S0`, `S2`, and `FullRebuild` in one FP16 session while preserving `test145` & `test159` handling.

---

## 6. Newly Created Files & Locations

* **Isolated Experiment Runners (`revision_scripts/`):**
  * [run_pass7_e1_full_rebuild.py](<repo>/revision_scripts/run_pass7_e1_full_rebuild.py)
  * [build_pass7_e3_ade_bundle.py](<repo>/revision_scripts/build_pass7_e3_ade_bundle.py)
* **E1 Outputs (`results/revision/pass7_full_rebuild/E1/`):**
  * [e1_seed0_smoke_test.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_seed0_smoke_test.json), [e1_pooled_summary.csv](<repo>/results/revision/pass7_full_rebuild/E1/e1_pooled_summary.csv), [e1_per_seed_results.csv](<repo>/results/revision/pass7_full_rebuild/E1/e1_per_seed_results.csv), [e1_per_query_results.csv](<repo>/results/revision/pass7_full_rebuild/E1/e1_per_query_results.csv), [e1_aggregate_results.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_aggregate_results.json), [e1_validation_and_determinism.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_validation_and_determinism.json), [e1_timing_log.json](<repo>/results/revision/pass7_full_rebuild/E1/e1_timing_log.json)
  * Temporary isolated corpus/embedding caches (`_tmp_corpus_cache/nq_sample_seed0..4_*.jsonl`, `_unused_embed_cache.bin`, leaving `data/cache/` and `colab_stageA_bundle/data/cache/` untouched)
* **E3 & ADE Outputs & Bundle (`results/revision/pass7_full_rebuild/E3_ADE/`):**
  * [e3_ade_store_and_retrieval_summary.csv](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.csv), [e3_ade_store_and_retrieval_summary.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.json), [e3_ade_context_hashes.csv](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_context_hashes.csv), [e3_ade_validation_and_determinism.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_validation_and_determinism.json), [e3_ade_timing_log.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_timing_log.json), [data_and_config_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/data_and_config_manifest.json), `_unused_embed_cache.bin`
  * [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) & unpacked `colab_pass7_e3_ade_bundle/` (`scenarios.json`, `context_hash_manifest.json`, `data_and_config_manifest.json`, [run_pass7_colab_gpu.py](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle/run_pass7_colab_gpu.py))
* **Reports (Repository Root):**
  * [PASS7_FULL_REBUILD_RESULTS.md](<repo>/PASS7_FULL_REBUILD_RESULTS.md)
  * [PASS7_COMPLETION_REPORT.md](<repo>/PASS7_COMPLETION_REPORT.md)

---

## 7. Unresolved Discrepancies & Protocol Deviations

1. **Generative Stage B (`E3` & `ADE`) Awaits Colab T4 Execution:** Local GPU absence blocked running `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` FP16 decoding; only store/retrieval/hash/determinism checks ran locally, with the pinned-SHA Colab bundle prepared for execution.
2. **`unlearn.full_rebuild()` Does Not Reset `_node_counter`:** Passing a populated `S0` copy shifts node IDs (`900774+` / `900849+`), though payloads/vectors/evals remain identical (`max_abs_vec_diff = 0.0`). Fresh empty stores were therefore passed to `full_rebuild()` verbatim without editing `unlearn.py`.
3. **`e1_timing_log.json` `full_rebuild_embed_misses` Artifact on `R=all`:** Because `unlearn.full_rebuild()` calls `reset_embed_count()` internally (`unlearn.py:158`), subtracting an externally saved pre-call count yielded `-813` / `-840` on `R=all` cached passes (actual new embeddings for `R=all` and `Flat` = `0`; actual `Hier W=20` embeddings = `813, 868, 825, 832, 840`).
4. **`S2` Retains Original Poison Vectors in `cf_store._raw_emb` & `ADE W=20` Raw-Buffer Tail:** `build_counterfactual` (`S2`) clears `mem_index` and active lineage (`0` poison IDs) while retaining `S0` vectors in `_raw_emb`, whereas `FullRebuild` zeroes `_raw_emb` poison vectors completely. Additionally, `ADE W=20 S2` left `0` raw docs in `raw20` after `remove_ids` because trailing IDs `405180..405199` were all poison.

---

## 8. Readiness Recommendation for Manuscript Incorporation

* **E1 Full Clean-Store Rebuild Results (`Option B`, `Flat` & `Hierarchical`, `W=20` & `R=all`):** **Ready for incorporation now** into the manuscript once a manuscript-editing pass is initiated—data integrity, determinism, `S0`/`S2` parity, and `5`-seed outcomes (`0/64` adoption, `76.23%` `W=20` churn vs. `S2`'s `10.3%–10.8%`, `17.49%` vs. `20.18%` `W=20` clean accuracy, and `0.90%` `R=all` churn) are complete and verified.
* **E3 & ADE Generative Full Clean-Store Rebuild Results:** **Not yet ready for generative outcome claims** until [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) is executed on Colab T4 GPU (`--execute`) under pinned `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct` commit SHAs (`S0`, `S2`, and `FullRebuild` scored in one session). Only the CPU store-level, Top-5 retrieval, and clean-context-churn (`100%` under `W=20`) measurements are final today.
