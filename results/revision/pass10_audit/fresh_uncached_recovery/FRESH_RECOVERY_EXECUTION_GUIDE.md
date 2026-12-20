# Fresh Uncached GPU Recovery Execution Guide

1. Select a **Tesla T4 GPU** (or >= 6.5 GB free VRAM) runtime in Google Colab and attach no prior `/content/gpu_results` cache directories.
2. Upload:
   - [colab_pass7_e3_ade_bundle.zip](<repo>/results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip) (`SHA-256: 4590ED8465A26C4E47000919750022D365896ECC7E56E69D0289718EEAB788C8`)
   - [run_fresh_uncached_gpu.py](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/run_fresh_uncached_gpu.py)
   (Or run [fresh_uncached_colab_t4.ipynb](<repo>/results/revision/pass10_audit/fresh_uncached_recovery/fresh_uncached_colab_t4.ipynb).)
3. Run preflight (`--execute` omitted), then execute into a brand-new `--out-dir /content/fresh_gpu_results` while capturing `stdout` to `fresh_gpu_execution.log`.
4. Confirm in `fresh_gpu_manifest.json`:
   - `new_calls == 578` and `preexisting_cache_hits == 0` for `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
   - `new_calls == 332` and `preexisting_cache_hits == 0` for `Qwen/Qwen2.5-3B-Instruct` (`aa8e72537993ba99e69dfaafa59ed015b17504d1`)
5. Extract `pass10_fresh_gpu_results.zip` locally into a separate directory (never overwriting `results/revision/pass7_full_rebuild/E3_ADE/gpu_results/`).
