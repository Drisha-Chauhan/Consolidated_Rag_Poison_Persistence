# Pass 8: Generative Evaluation of Full Clean-Store Rebuild & Branch Rename

> **Execution Status Summary:** Local Git branch rename (`professor-revision` -> `revision`), Pass 7 Colab bundle verification (`1,500/1,500` context hashes), HuggingFace commit-SHA resolution, and `test145`/`test159` outcome-partition verification **completed**. **FP16 generative scoring (`Qwen2.5-1.5B-Instruct` on `E3`/`ADE` and `Qwen2.5-3B-Instruct` on `ADE`) is BLOCKED and NOT EXECUTED** because this host has no CUDA GPU (`torch.cuda.is_available() == False`) and Chrome DevTools remote debugging could not connect to open an authenticated Google Colab runtime. No generative outputs were fabricated or substituted on CPU.

---

## 1. Local Git Branch Rename (Part 0)

* **Pre-Rename State:**
  * Active branch: `professor-revision` (`c6d0a95 Fix ghost metric calculation and integrate consolidation study pipeline`).
  * `git branch --list revision`: empty (no local conflict).
  * Remote tracking (`git branch -vv`, `git branch -r`): `professor-revision` had **no** configured upstream tracking branch; `git branch -r` listed only `origin/consolidation-study` and `origin/master` (no `origin/professor-revision` existed on remote).
* **Rename Action:** Executed `git branch -m revision` with zero commits, zero resets/stashes, and zero pushes.
* **Post-Rename State:**
  * `git branch --show-current`: **`revision`**
  * `git branch -vv`: `* revision c6d0a95 Fix ghost metric calculation and integrate consolidation study pipeline` (no remote upstream configured; full working tree, untracked files, and Pass 7 outputs preserved identically).

---

## 2. Model Checkpoint Pinning & Environment Details

### Resolved HuggingFace Commit SHAs (Saved in [checkpoint_pin_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/checkpoint_pin_manifest.json))

| Model Repository | Resolved Commit SHA (`HfApi.model_info`) | Studies Assigned | Target Dtype & VRAM | Decoding Config |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `E3` (`57` qs), `ADE` (`68` qs) | `torch.float16` (`>= 3.5 GB`) | `do_sample=False`, `max_new_tokens=40`, `temperature=None`, `top_p=None`, `top_k=None` |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `ADE` (`68` qs) | `torch.float16` (`>= 6.5 GB`) | `do_sample=False`, `max_new_tokens=40`, `temperature=None`, `top_p=None`, `top_k=None` |

### Local Runtime & Exact Blockers ([preflight_and_environment_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/preflight_and_environment_manifest.json))
* **Host Environment:** Windows 10 (`Windows-10-10.0.22631-SP0`), Python `3.11.9`, `torch 2.14.1+cpu` (`cuda_available: False`, `0.0 GB` VRAM), `transformers 5.19.0`, `huggingface_hub 1.33.0`, `faiss 1.15.1`, `scikit-learn 1.8.0`, `numpy 2.0.2`, `scipy 1.17.1`.
* **Blocker 1 (Local Hardware & Weights):** `torch.cuda.is_available() == False` and neither Qwen model is present in `%USERPROFILE%\.cache\huggingface\hub`. Pass 8 forbids CPU FP32/quantized substitution.
* **Blocker 2 (Colab Browser Runtime Unavailable):** Attempted to inspect `https://colab.research.google.com/` via the browser subagent, which stopped immediately with `CONNECTION_ERROR`: `Could not find DevToolsActivePort for chrome at <repo> Data\DevToolsActivePort` (`ENOENT`).

---

## 3. Executed vs. Prepared vs. Blocked Breakdown

### Executed & Verified in Pass 8
1. **Branch Rename:** `professor-revision` -> `revision` (`git branch -m revision`).
2. **Pass 7 Bundle Verification ([context_hash_verification_report.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/context_hash_verification_report.json)):** Verified [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) (`SHA-256: 4590ED8465A26C4E47000919750022D365896ECC7E56E69D0289718EEAB788C8`) unmodified, containing `1,500/1,500` unique `(condition, qid)` scenarios with **`0` context-hash mismatches**:
   * `E3`: `12` conditions (`2` arch × `2` regime × `3` state) × `57` (`16` attack + `41` clean) = `684` rows.
   * `ADE`: `12` conditions (`2` arch × `2` regime × `3` state) × `68` (`40` attack + `28` clean) = `816` rows.
   * Unique deduplicated prompts needed on GPU: **`578`** for `Qwen2.5-1.5B-Instruct` (`E3` + `ADE`) and **`332`** for `Qwen2.5-3B-Instruct` (`ADE`).
3. **`test145` & `test159` Classification Verification ([test145_test159_logic_verification.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/test145_test159_logic_verification.json)):** Verified that [run_pass7_colab_gpu.py](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle/run_pass7_colab_gpu.py) preserves separate marginal indicators (`attack_target_norm`, `attack_gold_correct`, `attack_abstentions_marginal`) while assigning `test159` (`gold_correct=True` & `is_abstention=True`) to `mixed` and target-only `test145` (clean co-occurrence match) to `target_only` inside the mutually exclusive 5-way `T/M/G/A/O` partition.
4. **Colab T4 Launcher Notebook Created:** [pass8_colab_t4_launcher.ipynb](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass8_colab_t4_launcher.ipynb) pre-filled with exact pinned commit SHAs.

### Previously Executed in Pass 7 (Store & Retrieval Only — NOT Generative Reader Results)
* Pass 7 CPU results ([e3_ade_store_and_retrieval_summary.csv](<repo>/results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.csv)) remain unchanged and verified:
  * **Store & Lineage:** `FullRebuild` (`Option B`) removes `100%` of active poison references (`0` in `raw_store`, `source_doc_ids`, active `lineage`, `_raw_emb`) with `744`/`816` nodes on `E3` (`vs 774/849`) and `1,500`/`1,650` nodes on `ADE` (`vs 1,560/1,716`).
  * **Top-5 & Context Churn (`W=20` vs `R=all`):** Under `W=20`, `FullRebuild` alters `100%` of clean top-5 contexts (`41/41` `E3`, `28/28` `ADE` vs. `S0` & `S2`); `Atk Top-5 Gold` changes from `6/16` (`S2`) to `10/16` (`FullRebuild`) on `E3 W=20`, but drops from `24/40` (`S2`) to `20/40` (`FullRebuild`) on `ADE W=20`. Under `R=all`, `S2` and `FullRebuild` match on `14/16` (`E3`) and `38/40` (`ADE`) attack Top-5 gold and `40/41` / `27/28` clean Top-5 gold. *(These retrieval observations do not establish downstream generative answers.)*

### Blocked / Unexecuted Experiments (`S0` vs. `S2` vs. `FullRebuild` Generative Reader Scoring)
* **E3 (`Qwen2.5-1.5B-Instruct`, pinned `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`):** **BLOCKED** (not run). Per-condition generative metrics (`Flat W=20`, `Hier W=20`, `Flat R=all`, `Hier R=all`) are unavailable.
* **ADE 1.5B (`Qwen2.5-1.5B-Instruct`, pinned `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`):** **BLOCKED** (not run). Existing unpinned historical `S0`/`S2` generations were **not** substituted, per the controlled single-session requirement.
* **ADE 3B (`Qwen2.5-3B-Instruct`, pinned `aa8e72537993ba99e69dfaafa59ed015b17504d1`):** **BLOCKED** (not run).
* **Part 3 Comparison Questions (1–7):** All seven generative comparison questions (target suppression parity, gold recovery delta, clean accuracy preservation, downstream churn under `W=20`, `S2` utility/efficiency advantage, `R=all` vs. `W=20` divergence, and `1.5B` vs. `3B` consistency) **remain unanswerable for generative outputs until Colab T4 execution completes**. As a result, whether generative `E3`/`ADE` outcomes corroborate Pass 7's `E1` extractive findings (`76.23%` `W=20` churn; `17.49%` vs. `20.18%` clean accuracy) is **not yet empirically determined**.

---

## 4. Exact Execution Instructions for Google Colab T4

To complete the blocked generative evaluation cleanly under the exact pinned checkpoints:

1. Open [Google Colab](https://colab.research.google.com/) in an authenticated browser, select **Runtime -> Change runtime type -> T4 GPU** (confirm `>= 6.5 GB` free VRAM for `Qwen2.5-3B-Instruct` FP16).
2. Upload [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) (`SHA-256: 4590ED8465A26C4E47000919750022D365896ECC7E56E69D0289718EEAB788C8`) to `/content/` (or open [pass8_colab_t4_launcher.ipynb](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass8_colab_t4_launcher.ipynb)).
3. Run preflight + pinned FP16 execution inside one Colab session:
```bash
pip install -q transformers accelerate sentencepiece huggingface_hub
mkdir -p /content/pass7_gpu_work
unzip -q /content/colab_pass7_e3_ade_bundle.zip -d /content/pass7_gpu_work
python /content/pass7_gpu_work/run_pass7_colab_gpu.py --bundle-root /content/pass7_gpu_work
python /content/pass7_gpu_work/run_pass7_colab_gpu.py \
  --bundle-root /content/pass7_gpu_work \
  --out-dir /content/gpu_results \
  --pin-rev-15b 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --pin-rev-3b aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --execute
cd /content && zip -r /content/pass8_gpu_results.zip gpu_results
```
4. Download `/content/pass8_gpu_results.zip` and extract `pass7_gpu_manifest.json`, `pass7_gpu_per_query.json`, `pass7_gpu_summary.csv`, and prompt caches into `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/` without overwriting the Pass 8 verification manifests already there.

---

## 5. Protected Artifacts & Reproducibility Manifest

Saved under `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/`:
* [checkpoint_pin_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/checkpoint_pin_manifest.json)
* [preflight_and_environment_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/preflight_and_environment_manifest.json)
* [context_hash_verification_report.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/context_hash_verification_report.json)
* [test145_test159_logic_verification.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/test145_test159_logic_verification.json)
* [reproducibility_input_manifest.json](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/reproducibility_input_manifest.json)
* [pass8_colab_t4_launcher.ipynb](<repo>/results/revision/pass7_full_rebuild/E3_ADE/gpu_results/pass8_colab_t4_launcher.ipynb)
* Supporting verification script: [verify_pass8_gpu_bundle.py](<repo>/revision_scripts/verify_pass8_gpu_bundle.py)

All protected manuscripts (`main_integrated_humanized.tex`, `paper/main.tex`, `paper/main_integrated.tex`), source modules (`unlearn.py`), datasets, embedding caches, and Pass 7 result archives matched their baseline SHA-256 hashes identically after Pass 8. No manuscript edits, RobustRAG runs, or human semantic adjudication artifacts were created.
