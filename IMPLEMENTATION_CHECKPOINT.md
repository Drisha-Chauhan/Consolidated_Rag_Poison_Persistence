# Implementation Checkpoint

Branch: `professor-revision` (branched from `consolidation-study` commit `c6d0a95`).
Baseline defense-isolation check: `py -3.11 test_defense_isolation.py` -> `PASS: No defense reads evaluation-only fields.`

## Recovered Previous Work

1. **Workspace & Upstream Artifacts (`C:\Research\ML_Research_Paper` read-only):**
   - `results/f8d2f86a/` (Flat, cycles=1, Seed 0, `raw_retention="all"`) and `results/daa9db73/` (Hier, cycles=3, Seed 0, `raw_retention="all"`).
   - Upstream results reused read-only: `e1_canonical/five_seed_canonical_analysis.json`, `e3/full/e3_full_results.json`, `attack_diversity_extension/{ade_full_results.json, query_manifest.json}`, `final_analysis/provenance_reconstruction/ade_full_store_provenance.json`, `data/cache/embed_cache.bin`, and `data/cache/nq_sample_seed{0..4}*.jsonl`.

2. **Completed Scripts & Outputs (`revision_scripts/`, `results/revision/`):**
   - `revision_scripts/export_p1_audits.py` -> `results/revision/audits/{clean_transition_matrix.csv, clean_transition_matrix.json, attack_outcome_breakdown.json, latency_and_cost_audit.json, cat2_boundary_audit.json}`.
   - `revision_scripts/run_r1_e1o_20orders.py` -> `results/revision/e1_o_20orders/{e1_o_20orders_summary.json, e1_o_20orders_per_query.json}` (completed, exit 0).
   - `revision_scripts/run_r2_baselines.py` (`task-313`) -> `results/revision/deletion_baselines/deletion_baselines_e1_summary.json` (completed across all 5 seeds, exit 0).
   - `revision_scripts/run_r2b_e3_nodedel_retall.py --dry-run` (`task-436`) -> context-shift diff counts on E3 (exit 0); Ollama generation skipped on CPU.
   - `revision_scripts/run_r3_paraphrase_audit.py` -> `results/revision/paraphrase_audit/paraphrase_challenge_results.json` (completed, exit 0).
   - `revision_scripts/run_r4_l2_diagnostic.py` (`task-314`) -> `results/revision/l2_diagnostic/l2_diagnostic_results.json` (retrieval diagnostic completed, exit 0; `--llm` skipped on CPU).
   - Additive clean-abstention & STOP-1 audit -> `results/revision/audits/clean_abstention_and_stop1_audit.json`.

3. **Hardware / Environment Blockers Recorded:**
   - Local environment is CPU-only (`cuda: False`); Hugging Face hub cache is empty; Ollama hosts only `qwen2.5:1.5b` (`986 MB`, Q4_K_M), taking `13.26s` for a single short prompt on CPU.
   - Consequently, second-reader evaluation, E3 generative `S1-NodeDel`/`S1-RetAll` (`213` unique prompts), and Level-2-only generative `--llm` (`<=80` prompts) were not run on CPU.
