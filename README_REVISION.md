# Reproduction Guide: Revision Experiments & Audits

Branch: `professor-revision` (from `consolidation-study` commit `c6d0a95`).

## Environment & Prerequisites

- Python `3.11` with `numpy`, `scipy`, `faiss-cpu`, `sentence-transformers` (offline cache mode).
- Read-only upstream codebase and caches in `C:\Research\ML_Research_Paper` (`embed_cache.bin`, NQ caches, `e3_full_results.json`, `ade_full_results.json`, `ade_full_store_provenance.json`, `five_seed_canonical_analysis.json`).
- **Important:** Execute embedding scripts sequentially with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so `revision_embed_cache.bin` is never accessed concurrently.

## Scripts & Commands

```powershell
# 0. Defense isolation static check
py -3.11 test_defense_isolation.py

# 1. Clean 6-cell transitions, attack failure taxonomy, GPU/CPU latencies, Cat-2 fusion audit
py -3.11 -u revision_scripts\export_p1_audits.py

# 2. Expanded E1-O ingestion-order test (K = 20 permutations)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
py -3.11 -u revision_scripts\run_r1_e1o_20orders.py

# 3. Stronger 5-seed E1 deletion baselines (S0, S1-Evicted, S1-NodeDel, S1-RetAll, S2)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
py -3.11 -u revision_scripts\run_r2_baselines.py

# 4. E3 generative deletion-baseline context diff check (--dry-run; omit flag if Ollama GPU available)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
py -3.11 -u revision_scripts\run_r2b_e3_nodedel_retall.py --dry-run

# 5. Paraphrase challenge audit & auxiliary MiniLM cosine threshold check
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
py -3.11 -u revision_scripts\run_r3_paraphrase_audit.py

# 6. Controlled Level-2 retrieval diagnostic on ADE Hierarchical S0/S2 (pass --llm for Ollama eval)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
py -3.11 -u revision_scripts\run_r4_l2_diagnostic.py
```

Clean-abstention and STOP-1 summary export was written to `results/revision/audits/clean_abstention_and_stop1_audit.json`.
