# Reproducibility Guide

## 1. Verified Execution Environments

- **Local CPU Environment (Verified):** Python `3.11.9`, `numpy 2.0.2`, `scikit-learn 1.8.0`, `sentence-transformers 6.1.0`, `faiss-cpu 1.15.1`, `pandas 2.2.3`, `torch 2.14.1`.
- **Google Colab Tesla T4 GPU Environment (Passes 8, 10, 11, 12):** `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Transformers 5.24.1`, `FP16`, ~15 GB T4 VRAM (Pass 12 peak GPU allocation: `6,362.8 MB` pilot / `6,362.2 MB` execute).

## 2. Deterministic Parameters

- Consolidation batch size: `10`; raw window (`W=20`): `20`; Hierarchical L2 merge cadence: `10` batches; clustering: `KMeans(n_clusters=min(3, n), n_init=5, random_state=42)`.
- Random seeds: `0..4` (E1), `0` (E1-O canonical, E3), permutations `0, 101, ..., 1919` (E1-O `K=20`).
- Hugging Face `model.config._commit_hash` caveated as `UNEXPOSED_BY_CONFIG` by Transformers in Passes 10–12; snapshot verification is enforced via `huggingface_hub.snapshot_download(repo_id=..., revision=<pinned_sha>)` and SHA-256 prompt/context manifests (`colab_stageA_bundle/BUNDLE_MANIFEST.json`, `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/`, `results/revision/second_reader_3b/prompt_and_generation_config.json`).

## 3. Reproducing Steps

1. **Acquire external datasets** into `data/PoisonedRAG/` and `data/cache/nq_corpus.parquet` per `data/README.md`.
2. **Run offline verification suite** (no GPU or datasets required):
   ```bash
   python test_defense_isolation.py
   python -m unittest discover -s tests -v
   python -m unittest revision_scripts.pass11_robustrag.test_keywordagg -v
   python -m unittest revision_scripts.pass12_abstractive.test_pass12_abstractive -v
   ```
3. **Run CPU E1 FullRebuild & revision audits** (requires `data/PoisonedRAG` + `nq_corpus.parquet`):
   ```bash
   python revision_scripts/run_pass7_e1_full_rebuild.py
   ```
4. **Run GPU evaluations on Colab Tesla T4**:
   - `results/revision/pass10_audit/fresh_uncached_recovery/fresh_uncached_colab_t4.ipynb` (Pass 10 uncached `1.5B` & `3B` reproduction)
   - `results/revision/pass11_robustrag/pass11_colab_t4.ipynb` (RobustRAG `KeywordAgg` + independent validator)
   - `results/pass12_abstractive/colab_bundle/pass12_colab_t4.ipynb` (Pass 12 ADE abstractive pilot + resumable Google Drive execution + independent validator)

## 4. Documented Caveats Preserved Across Reports

- **Pass 12 Checkpoint Resume:** In the final Pass 12 GPU run (`results/revision/pass_12_results/verified_summary/manifest.json`), summarizer generation resumed cleanly from Google Drive cache (`resumed_cache_hits=10,526`, `3,574` preloaded entries, `new_calls=237`, `within_run_cache_hits=99`), whereas both downstream readers (`1.5B` and `3B`) executed uncached (`preexisting_cache_entries_loaded=0`, `new_calls=378` each).
- **Human Semantic Adjudication:** The 99 exploratory NLI candidate rows, 515 $S_2$ historical nodes, and Pass 12 abstractive summaries have not yet undergone two-reviewer human adjudication.
- **Unexecuted Pass 12 Scope:** Only `ADE (W=20)` was executed under abstractive consolidation; `E3` and `R=all` remain unexecuted under abstraction.
