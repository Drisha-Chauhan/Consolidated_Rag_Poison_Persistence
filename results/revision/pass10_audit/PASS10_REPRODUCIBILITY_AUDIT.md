# Pass 10: Pass 8 Cached-Inference Provenance & Reproducibility Audit

**Assigned Provenance Status:** `NOT RECOVERABLE FROM AVAILABLE ARTIFACTS`

> **Summary Verdict:** Primary evidence from [pass8_gpu_results.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass8_gpu_results.zip) and [pass7_gpu_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass7_gpu_manifest.json) establishes the environment of the final `05:54 UTC` Colab run (`Tesla T4`, `CUDA 13.0`, `torch 2.14.1+cu130`, `transformers 5.24.1`), confirms `new_calls: 0` for both `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-3B-Instruct`, and shows that all `2,316` scenario outputs came from pre-existing prompt caches. However, **no primary evidence in the repository or Downloads establishes when, in what session, or by which exact model checkpoint instance the cached outputs were originally generated.** Consequently, an isolated uncached GPU run is required for primary generation provenance and has been prepared (though not executed on GPU) under `results/revision/pass10_audit/fresh_uncached_recovery/`.

---

## 1. Inspected Artifacts

1. **Pass 8 GPU archive & extracted files (`results/revision/pass7_full_rebuild/E3_ADE/gpu_results/` & `<repo>`):**
   - `pass8_gpu_results.zip` (`SHA-256: D33950B8D6B19EBE29D77435C09C80A6E3E84D1F3F961A1529F78B314F2EE458`, `286,344` bytes)
   - `pass7_gpu_manifest.json` (`1,412` bytes)
   - `pass7_gpu_per_query.json` (`2,136,192` bytes, `2,316` rows)
   - `pass7_gpu_summary.csv` (`6,368` bytes, `36` condition rows)
   - `prompt_cache_qwen15b_989aa7980e4c.json` (`119,078` bytes, `578` entries)
   - `prompt_cache_qwen3b_aa8e72537993.json` (`70,503` bytes, `332` entries)
2. **Pass 7 / Pass 8 bundle & manifests (`results/revision/pass7_full_rebuild/E3_ADE/`):**
   - `colab_pass7_e3_ade_bundle/run_pass7_colab_gpu.py` (`322` lines)
   - `colab_pass7_e3_ade_bundle/scenarios.json` (`1,500` scenarios; `578` unique 1.5B prompts; `332` unique 3B ADE prompts)
   - `colab_pass7_e3_ade_bundle/context_hash_manifest.json`, `data_and_config_manifest.json`
   - `gpu_results/checkpoint_pin_manifest.json`, `gpu_results/context_hash_verification_report.json`, `gpu_results/preflight_and_environment_manifest.json`, `gpu_results/reproducibility_input_manifest.json`, `gpu_results/pass8_colab_t4_launcher.ipynb`, `gpu_results/test145_test159_logic_verification.json`
   - [PASS8_GENERATIVE_EVALUATION_RESULTS.md](<repo>/PASS8_GENERATIVE_EVALUATION_RESULTS.md)
3. **Prior Stage-A / second-reader archives (checked for earlier caches or logs):**
   - `results/revision/second_reader_3b/outputs_qwen3b_second_reader.zip` (dated `2026-12-07 11:00:48`, contains `qwen3b_prompt_cache.json` `35,339` bytes)
   - `results/revision/ade_deletion/outputs_ade_deletion.zip` (dated `2026-12-07 08:49:00`, contains `ade_deletion_prompt_cache.json` `40,312` bytes)
   - `<repo>` & `priority2_stageA_colab.ipynb`

---

## 2. Cache Implementation & Timestamp Forensic Analysis

### A. Code Execution Order (`run_pass7_colab_gpu.py`)
1. **Cache load (`L118-119`):** Opens `out_dir / f"prompt_cache_{tag}_{rev[:12]}.json"` if it already exists on disk.
2. **Model load & commit check (`L121-130`):** Calls `AutoTokenizer.from_pretrained(model_id, revision=rev)` and `AutoModelForCausalLM.from_pretrained(model_id, revision=rev, torch_dtype=torch.float16, device_map="auto")`, checks `_commit_hash == rev`, and records `load_s` (`16.1s` for 1.5B; `23.72s` for 3B).
3. **Cache key construction (`L153-156`):** Hashes `{model_id, revision, dtype: "float16", decoding, rendered_prompt}` via SHA-256. This key is **a deterministic configuration lookup identifier**, NOT a cryptographic signature of which checkpoint generated the value.
4. **Hit vs. Miss (`L158-171`):**
   - On **cache miss**, calls `model.generate(...)`, measures `latency_s` and `torch.cuda.memory_allocated(0)`, stores `{"answer": ans, "latency_s": lat, "gpu_allocated_mb": ...}`, and increments `new_calls += 1`.
   - On **cache hit** (`pkey in cache`), copies `entry = cache[pkey]` **verbatim** without calling `model.generate()` and without incrementing `new_calls`.
5. **Unconditional cache rewrite (`L188`):** Executes `cache_path.write_text(json.dumps(cache, indent=2))` even when `new_calls == 0`, updating the JSON file modification timestamp to the final run (`05:54:32` / `05:54:56 UTC`).

### B. Distinction Across Timestamp & Metadata Categories
| Evidence Category | Observed Value | What It Establishes | What It Does **NOT** Establish |
| :--- | :--- | :--- | :--- |
| ZIP directory entry `gpu_results/` | `2026-12-09 05:25:04 UTC` | When the `/content/gpu_results` directory inode was created before packaging `pass8_gpu_results.zip`. | Whether a prior run in that directory used the exact same script/flags, or whether caches were uploaded/copied from elsewhere. |
| ZIP file entries (`prompt_cache_*`, manifest, CSV, JSON) | `2026-12-09 05:54:32 UTC` (1.5B cache) & `05:54:56 UTC` (3B cache, manifest, JSON, CSV) | When the final `new_calls: 0` re-execution loaded both models (`load_s = 16.1s` & `23.72s`, notice the `24s` delta!) and rewrote the files. | When the cache values were originally generated. |
| Per-entry cache schema (`answer`, `latency_s`, `gpu_allocated_mb`) | 1.5B (`578` entries, `sum_lat=329.88s`, `VRAM=2952.53..2952.56 MB`); 3B (`332` entries, `sum_lat=297.35s`, `VRAM=5894.95..5894.98 MB`) | Under `run_pass7_colab_gpu.py`, `latency_s` and `gpu_allocated_mb` are only written on initial cache-miss creation and preserved unchanged when `cache_path` is rewritten on hit; VRAM footprints match FP16 1.5B (~2.95 GB) and 3B (~5.89 GB) weights. | Original generation timestamps, Colab session ID, GPU device string at generation time, or independent verification of the generating checkpoint. |
| `pass7_gpu_manifest.json` metadata | `Tesla T4`, `CUDA 13.0`, `new_calls: 0` for both models | Final execution environment loaded pinned commits and had 100% cache hits (`0` model generations). | That the final Tesla T4 session generated the `2,316` scenario outputs. |
| `pass8_colab_t4_launcher.ipynb` | Executed `null` cells in repo | Saved launcher template contains no saved Colab execution outputs (`outputs: []`). | Any Colab terminal stdout/logs from the `05:25`–`05:54 UTC` window. |

### C. Why Provenance Cannot Be Recovered
- Neither `prompt_cache_qwen15b_989aa7980e4c.json` nor `prompt_cache_qwen3b_aa8e72537993.json` stores per-entry generation timestamps, `_commit_hash`, GPU name, or framework versions.
- No Colab stdout log, notebook cell output, or intermediate checkpoint archive from `05:25`–`05:54 UTC` exists in `pass8_gpu_results.zip`, `Downloads`, or `results/`.
- While the `05:25:04 UTC` directory timestamp (~29 minutes before `05:54:56 UTC`) and retained T4-scale VRAM (`2.95 GB` / `5.89 GB`) / latency sums (`627.23s` total generation time + `39.8s` loads) are circumstantially consistent with an earlier run in that Colab session followed by an immediate re-run into the same `--out-dir`, **circumstantial consistency is not primary evidence**. Under strict provenance criteria, original generation events are **`NOT RECOVERABLE FROM AVAILABLE ARTIFACTS`**.

---

## 3. Clean Uncached Recovery Protocol & Prepared Assets

A fresh, completely uncached Colab T4 reproducibility recovery procedure is mandatory to obtain authenticated primary generations and timestamps.

### Prepared Read-Only Assets (Not Yet Executed)
- Runner: [run_fresh_uncached_gpu.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/run_fresh_uncached_gpu.py)
- Preflight Validator: [preflight_validate_fresh_recovery.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/preflight_validate_fresh_recovery.py)
- Colab Notebook: [fresh_uncached_colab_t4.ipynb](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/fresh_uncached_colab_t4.ipynb)
- Execution Guide: [FRESH_RECOVERY_EXECUTION_GUIDE.md](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/FRESH_RECOVERY_EXECUTION_GUIDE.md)

### Enforced Protocol Guarantees
1. **Isolated fresh `--out-dir`:** `ensure_clean_out_dir()` aborts if the target directory is non-empty; never reads `prompt_cache_*.json` from Pass 8 or disk.
2. **Hard assertions on genuine inference calls:** Asserts `new_calls == 578` for `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and `new_calls == 332` for `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), with `preexisting_cache_hits == 0` (reusing within-session deduplicated prompts across the `1,500` and `816` deterministic greedy scenario evaluations).
3. **Per-generation telemetry:** Records `generated_at_utc`, `loaded_commit_hash`, `prompt_tokens`, `output_tokens`, `latency_s`, `gpu_allocated_mb`, and `prompt_key_sha256` per generated entry.
4. **Independent summary verification:** Calls `compute_summaries(...)` independently on saved per-query records and asserts zero discrepancy, alongside SHA-256 input/output reproducibility manifests.
5. **Preflight check executed:** `preflight_validate_fresh_recovery.py` passed locally (`PREFLIGHT_OK`: `1,500` 1.5B scenarios, `816` 3B ADE scenarios, `578` / `332` unique prompts, `0` context-hash mismatches).

### Blocker to Immediate Execution in Pass 10
- **Hardware blocker:** Local Windows host runs `torch 2.14.1+cpu` (`cuda_available=False`, `0.0 GB` VRAM); CPU inference cannot substitute for FP16 GPU evaluation. Colab T4 access requires interactive browser authentication. Pass 8 files remain untouched and the manuscript's `new_calls=0` disclosure remains accurate until this fresh T4 run completes.
