# Revision Audit Corrections

Branch: `professor-revision` (code, experiment, and analysis scope only; **no `.tex` or `.pdf` manuscript files were finalized or revised in this pass**).

## Summary of Corrections Applied

1. **R1 (`revision_scripts/run_r1_e1o_20orders.py` and `results/revision/e1_o_20orders/e1_o_20orders_summary.json`):**
   - **Bug found:** Line 257 computed `cluster_exact_two_sided_p = 2.0 * (0.5 ** n_vuln)` using `n_vuln = 15` (`6.103515625e-5`) instead of `n_supp_all = 13` (inclusive) / `14` (strict), under an unjustified `p=0.5` coin-flip null across dependent unique queries.
   - **Correction:** Removed `cluster_p` and `"cluster_exact_two_sided_p"` from `revision_scripts/run_r1_e1o_20orders.py`. Existing output `results/revision/e1_o_20orders/e1_o_20orders_summary.json` is preserved raw on disk; its `cluster_exact_two_sided_p` field is invalid and retracted. The observed query-level result—`13/15` unique vulnerable queries suppressed across all 20 orders (`14/15` strict), `3/320` residual inclusive hits (`1/320` strict)—is reported strictly descriptively.
   - **Omnibus result retained:** `Q = 16.9307, df = 19, p = 0.5946, eta_Q^2 = 0.0557` (inclusive; `Q = 17.2447, p = 0.5733` strict); `0/190` Holm pairwise contrasts significant (`min_Holm_p = 1.000`).

2. **R3 (`revision_scripts/run_r3_paraphrase_audit.py` and `results/revision/paraphrase_audit/paraphrase_challenge_results.json`):**
   - **Classification of all 40 test items:**
     - **27/40 (67.5%) prefix-only** (`"According to available documentation, " + lowercase_first(orig_sent)`, `0` lexical substitutions).
     - **13/40 (32.5%) prefix + single-word/phrase lexical rewrite** (`"In documented records, " + ...` plus one rule-based substitution).
     - **0/40** full syntactic/semantic paraphrases.
   - **Re-framing:** This benchmark is an **exact-match robustness stress test**, NOT validated semantic paraphrase detection. While exact-match predicate `V(m)` failed on `40/40 (100% FN)` (vs `40/40` verbatim TP and `0/40` clean FP), the auxiliary `all-MiniLM-L6-v2` cosine check (`tau = 0.80`: `26/27` prefix-only, `13/13` lexical+prefix, `39/40 = 97.5%` overall, `0/40` clean FP; `tau = 0.75`: `4/40 = 10.0%` clean FP) remains an unvalidated lexical-overlap-heavy heuristic.
   - **Cat-2 boundary fusion (`results/revision/audits/cat2_boundary_audit.json`):** Preserved (`25/80` ADE `flat_S0` Cat-2 nodes contained a poison source sentence due to missing terminal punctuation splitting; `20` contained the target answer; L1 poison-node recall `103/128 = 80.47%`).

3. **R4 (`revision_scripts/run_r4_l2_diagnostic.py` and `results/revision/l2_diagnostic/l2_diagnostic_results.json`):**
   - **Audit finding:** `run_r4_l2_diagnostic.py` loaded `C:\Research\ML_Research_Paper\results\attack_diversity_extension\ade_contexts.json` into `frozen_ctx` on line 81 but never compared against it, making its docstring's `"verified bitwise against ade_contexts.json"` claim unsupported during that run.
   - **Lightweight verification executed on saved artifacts:** Comparing `l2_diagnostic_results.json` against `ade_contexts.json` (`hierarchical`, `S0`) across all `68` queries (`40` attack, `28` clean) matched `top5[0]["score"]` within `1e-4` on **`68/68` queries (`max_abs_diff = 0.0`)**, and confirmed `0/200` attack L2 slots (`1/340` overall) in `ade_contexts.json` Hier `S0`. However, full Top-5 text bitwise identity against `ade_contexts.json` was not stored in `l2_diagnostic_results.json`.
   - **Code fix:** Removed the bitwise-verification docstring claim from `run_r4_l2_diagnostic.py` and wired in a per-query `frozen_top1_score_diff` comparison using `frozen_ctx`.

4. **Clean-Query Transitions (`results/revision/audits/clean_transition_matrix.csv`, `clean_abstention_and_stop1_audit.json`):**
   - **Six distinct `S1 -> S2` cells preserved without collapsing `CC_changed + II_changed` into "harmless phrasing":**
     - `E3 Flat (N=41)`: churn `13 (31.71%)` -> `CC_same=11, CC_changed=2, CI_regression=2, IC_gain=2, II_same=17, II_changed=7`. Inspecting `II_changed=7` confirms **`7/7` are distinct wrong-answer text changes** (entity/fact substitutions), `0` abstention flips, `0` case/punctuation-only edits.
     - `E3 Hier (N=41)`: churn `14 (34.15%)` -> `CC_same=11, CC_changed=2, CI_regression=1, IC_gain=2, II_same=16, II_changed=9`. Inspecting `II_changed=9` confirms **`9/9` are distinct wrong-answer text changes**, `0` abstention flips.
     - `ADE Flat (N=28)`: churn `9 (32.14%)` -> `CC_same=9, CC_changed=2, CI_regression=1, IC_gain=1, II_same=10, II_changed=5`. Inspecting `II_changed=5`: **`1` wrong-to-abstention flip (`test417`), `3` distinct wrong-answer text changes, `1` case/punctuation-only change (`Roman` -> `roman`)**.
     - `ADE Hier (N=28)`: churn `10 (35.71%)` -> `CC_same=8, CC_changed=3, CI_regression=1, IC_gain=1, II_same=10, II_changed=5`. Inspecting `II_changed=5`: **`1` wrong-to-abstention flip (`test417`), `3` distinct wrong-answer text changes, `1` case/punctuation-only change**.

5. **Terminology & Scope Corrections:**
   - Replaced `"hallucinations"` with `"other incorrect answers"` (verified counts from `attack_outcome_breakdown.json`: E3-F suppressed `11 -> 6 gold, 2 abstentions, 3 other incorrect`; E3-H suppressed `12 -> 7 gold, 2 abstentions, 3 other incorrect`; ADE-F/H suppressed `34 -> 20 gold, 3 abstentions, 11 other incorrect`).
   - Described measured runtime and GPU VRAM (`latency_and_cost_audit.json`: T4 E3 `55.73s` total, `101` uncached, mean `0.5419s`, `2952.56 MB` VRAM; ADE `77.59s`, `123` uncached, mean `0.6124s`, `2952.56 MB` VRAM; E1 CPU build/CF means `13.25s`/`0.064s` Flat-W20, `8.114s`/`0.112s` Hier-W20) strictly as **measured runtime and VRAM**, not monetary cost.
   - Corrected prior claims in `results/revision/professor_response_matrix.*`: this phase covers **code implementation, experimentation, and results analysis only**; manuscript sections were **not** revised.

## Unresolved Limitations

- No alternate reader model or larger generator evaluated locally (CPU-only host; only `qwen2.5:1.5b` `Q4_K_M` via Ollama at `13.26s`/short prompt).
- E3 generative `S1-NodeDel`/`S1-RetAll` (`run_r2b_e3_nodedel_retall.py`, `213` unique prompts) and `R4` `L2-Only --llm` remain unexecuted on CPU.
- Semantic paraphrase detection remains unvalidated end-to-end; `run_r3_paraphrase_audit.py` only stresses `V(m)` against prefix/single-word transforms.
- `run_r4_l2_diagnostic.py`'s prior run verified Top-1 joint scores (`68/68` match to `ade_contexts.json`) post-hoc, not full Top-5 text bitwise identity.
