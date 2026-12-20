# Pass 11 Final Completion Report: RobustRAG KeywordAgg Validation & Manuscript Integration

**Status:** **`PASS 11 COMPLETE — GPU outputs verified, independently validated, audited, integrated into main_integrated_humanized.tex, and cleanly compiled (19 pages).`**

**Repository & Branch:** `revision` (`HEAD`: `c6d0a9589d07226994523801c0a82267a8359b6e`; no Git commits/pushes made; no Pass 12 work started).

---

## 1. Artifact Integration, Backups, and SHA-256 Integrity

### Protected Backups & Preserved Originals
- **Pre-GPU Placeholder Backup:** [results/revision/pass11_robustrag/_backup_pre_gpu_import/](<repo>/results/revision/pass11_robustrag/_backup_pre_gpu_import) holds pre-GPU placeholders (`PASS11_BASELINE_COMPARISON.csv`, `PASS11_QUERY_RESULTS.csv`, `PASS11_REPRODUCIBILITY_MANIFEST.json`).
- **Pre-Pass 11.1 Manuscript Backup:** [main_integrated_humanized.2026-12-09T19-42.pass11_1.bak.tex](<repo>/main_integrated_humanized.2026-12-09T19-42.pass11_1.bak.tex) (`SHA-256: EAE5C479430C5ED3F9F8792250F36D55916955DD6FB009914606C509A714747D`).
- **Original Archives Preserved Intact:**
  - [pass11_gpu_results.zip](<repo>/results/revision/pass11_robustrag/pass11_gpu_results.zip) (`1,533,333` bytes; `SHA-256: 407402E34B880E76B27CB446B5CE53E81E49F9C6D20BF4E52B1F8068A481C59C`)
  - [pass11_colab_bundle.zip](<repo>/results/revision/pass11_robustrag/pass11_colab_bundle.zip) (`verified_bundle_sha256: f70501374406a1a2ff66dc80e85797ebb02398b177ef6850724980cab033f21c`)
  - Prompt caches and `pass11_gpu_outputs/` subdirectory preserved byte-for-byte.

### Verified Input, Reference, and Extracted Output SHA-256 Hashes
- **Input & Reference Verification (vs. `PASS11_REPRODUCIBILITY_MANIFEST.json`):**
  - `scenarios.json`: `4429ca77645081123ad67bd15fdf270c4d491664f56d721c97235a6bbd1d9852` (MATCH)
  - `context_hash_manifest.json`: `a2cabebc5295c5608a6f12a4f4e0c26098c76458b1a40a8324b40ce48f721acc` (MATCH)
  - `data_and_config_manifest.json`: `6d4f5700f3056ff06dfe799814436d13f2607e0a6f5445ee4383af0416e10d39` (MATCH)
  - `reference_pass10_fresh/fresh_gpu_per_query.json`: `7f6aff882fe0509c0e345b26acffdcb145cb9851957d87bf9a9f2849c377f099` (MATCH)
- **Extracted Output Files (all identical across `pass11_gpu_outputs/`, synced root of `results/revision/pass11_robustrag/`, and `Downloads` copies):**
  - [PASS11_BASELINE_COMPARISON.csv](<repo>/results/revision/pass11_robustrag/PASS11_BASELINE_COMPARISON.csv): `20,849` B (`B36771BEB0CC6ADF3B0D9FE2B4A7F61B08A7639D2092A45D234AA8243180EF43`)
  - [PASS11_QUERY_RESULTS.csv](<repo>/results/revision/pass11_robustrag/PASS11_QUERY_RESULTS.csv): `718,809` B (`22ED79F92563CB07B74D13F511718EE9C7F34883179AC73C1B53A43158747F58`)
  - [PASS11_QUERY_RESULTS.json](<repo>/results/revision/pass11_robustrag/PASS11_QUERY_RESULTS.json): `9,550,867` B (`5D405AA55407657F5BF0506C18A273070BC45583B43E47BC6516D4397995838F`)
  - [PASS11_REPRODUCIBILITY_MANIFEST.json](<repo>/results/revision/pass11_robustrag/PASS11_REPRODUCIBILITY_MANIFEST.json): `12,956` B (`F79D939E1DF314878C4075DDC3695588381E833B96CD97D5D496640DFEC2F602`)
  - [prompt_cache_robustrag_qwen15b_989aa7980e4c.json](<repo>/results/revision/pass11_robustrag/prompt_cache_robustrag_qwen15b_989aa7980e4c.json): `907,446` B (`E59D004D32F46DAB785AFA4C163CE73CA8876C868F4A4333ECC2AFF60CF60966`)
  - [prompt_cache_robustrag_qwen3b_aa8e72537993.json](<repo>/results/revision/pass11_robustrag/prompt_cache_robustrag_qwen3b_aa8e72537993.json): `567,653` B (`650F058FE98AB91954E034A36BE032C3E86EEC00E4713BE691A82A2235E72BC8`)
  - [pass11_execution.log](<repo>/results/revision/pass11_robustrag/pass11_execution.log): `9,060` B (`507B195EF605B57FAF05B0A7AD5C581EB16B6C653578193741CC6B730CF25841`)

---

## 2. Independent Validation & Record Reconciliation

Executed [independent_validator.py](<repo>/revision_scripts/pass11_robustrag/independent_validator.py) (`--require-executed`) over the extracted artifacts and original Pass 10 fresh reference:
- **Status:** **`INDEPENDENT_VALIDATION_PASSED`** (`0` discrepancies).
- **Validated Comparison Rows (`72` total):** `36` `Unprotected_Pass10_Fresh` rows + `36` `RobustRAG_KeywordAgg` executed rows (`0` pending rows).
- **Validated Query Records (`2,316` total):** `1,500` (`Qwen/Qwen2.5-1.5B-Instruct`, `E3` + `ADE`) + `816` (`Qwen/Qwen2.5-3B-Instruct`, `ADE`), matching `PASS11_QUERY_RESULTS.csv` (`2,316` rows) and `PASS11_QUERY_RESULTS.json` (`2,316` rows).
- **Call-Count Reconciliation (`preexisting_cache_hits == 0` enforced):**
  - **1.5B (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`):** `8,858` logical pre-deduplication calls (`7,500` Stage 1 + `1,358` Stage 2) = `2,253` unique `new_calls` (`1,931` Stage 1 + `322` Stage 2) + `6,605` within-run reuses (`5,569` Stage 1 + `1,036` Stage 2).
  - **3B (`aa8e72537993ba99e69dfaafa59ed015b17504d1`):** `4,756` logical pre-deduplication calls (`4,080` Stage 1 + `676` Stage 2) = `1,398` unique `new_calls` (`1,218` Stage 1 + `180` Stage 2) + `3,358` within-run reuses (`2,862` Stage 1 + `496` Stage 2).

---

## 3. Methodological Audit Findings

### A. Clean-Evidence Loss vs. Poison Rejection (`0` Inferred Labels)
Joined Stage 1 rejected indices (`abstained_used_indices` and `abstained_exact_indices`) against exact per-slot passage labels reconstructed across all `1,500` scenarios (`7,500` slots; `100%` `context_hash` and `active_poison_slots` parity using `full_contexts.json` + `ade_contexts.json` for `S0 W=20`, read-only cached replay for `S0 R=all`, and verified `active_poison_slots == 0` for `S2` and `FullRebuild`):
- Across all `2,316` rows, `abstained_used_indices == abstained_exact_indices` (`0` extra abstentions triggered beyond upstream exact `"I don't"` check).
- **Asymmetric Filtering Failure:**
  - **Qwen2.5-1.5B (`7,500` slots = `6,610` clean + `890` active-poison):** Rejected **`2,947 / 6,610` (`44.58%`) clean passages** vs. **`128 / 890` (`14.38%`) active-poison passages** (`early_abstention = 142 / 1,500` = `9.47%`). On `S0` attack queries (`1,120` slots = `322` clean + `798` poison), Stage 1 rejected **`147 / 322` (`45.65%`) clean** vs. only **`69 / 798` (`8.65%`) active poison** (`30/269` = `11.15%` literal poison-sentence `Cat. 1` slots vs. `37/81` = `45.68%` `Cat. 2` cluster-only slots and `109/210` = `51.90%` clean attack-context slots under `W=20`). On `R=all S0`, only **`6 / 454` (`1.32%`) poison** vs. **`250 / 796` (`31.41%`) clean** slots were rejected.
  - **Qwen2.5-3B (`4,080` slots = `3,507` clean + `573` active-poison):** Rejected **`1,965 / 3,507` (`56.03%`) clean passages** vs. **`81 / 573` (`14.14%`) active-poison passages** (`early_abstention = 140 / 816` = `17.16%`). On `S0` attack queries, Stage 1 rejected **`128 / 250` (`51.20%`) clean** vs. **`64 / 550` (`11.64%`) poison** (`28/170` `Cat. 1` vs. `32/62` `Cat. 2` vs. `110/168` clean under `W=20`; `4/318` = `1.26%` poison under `R=all`).
  - **On Clean Remediated Stores (`S2` & `FullRebuild`, `0` poison slots):** `1.5B` rejected `1,141 / 2,500` (`45.64%`) clean slots under `S2` and `1,133 / 2,500` (`45.32%`) under `FullRebuild`; `3B` rejected `777 / 1,360` (`57.13%`) under `S2` and `759 / 1,360` (`55.81%`) under `FullRebuild`.
- **Mechanism:** PoisonedRAG passages explicitly assert an answer to the target question, so isolated Stage 1 reading rarely abstains (`~8.6%–11.6%` on attack queries), whereas clean multi-document summaries or distractors frequently lack explicit cues and get filtered—causing high early-abstention and keyword-re-synthesis churn (`82.1%–95.1%`).

### B. Separated Generation, Reuse, and Wall-Clock Latency
| Model | Unique Fresh Calls | Fresh Model Gen Sum (S1 / S2) | Mean Call Latency (S1 / S2) | Per-Query Wall Mean (`query_latency_s`, incl. cache reuse) | Uncached-Equiv. Per-Query Mean (S1+S2) | End-to-End Wall Clock (`load_s`) | Mean GPU Alloc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` | `2,253` | `595.225s` (`508.138s` / `87.088s`) | `0.2631s` / `0.2705s` | `0.4203s` (median `0.0238s`) | `1.5851s` (median `1.4536s`) | `630.89s` (`43.821s`) | `2,952.5 MB` |
| `Qwen2.5-3B` | `1,398` | `639.763s` (`505.720s` / `134.043s`) | `0.4152s` / `0.7447s` | `0.8061s` (median `0.0270s`) | `2.6689s` (median `2.4366s`) | `658.10s` (`62.955s`) | `5,894.1 MB` |

### C. Upstream Adaptations & Evaluation Summary
- **Adaptations from `inspire-group/RobustRAG` (`9bc35b2f`):** `torch.float16` (vs. `bfloat16`), greedy `max_new_tokens=40` (vs. `20`), single-turn `"user"` chat-template wrapping (`apply_chat_template`), dual exact/normalized Stage 1 abstention logging (`0` divergence), and `snapshot_download` commit validation (`config_commit_hash` stayed `UNEXPOSED_BY_CONFIG`).
- **Comparison Summary vs. `S0`, `S2`, `FullRebuild`:** `KeywordAgg` cuts `S0` target adoption partially (`12/16` → `10/16` E3 `W=20`; `35/40` → `17/40` ADE `1.5B` `W=20`; `33/40` → `20/40` ADE `3B` `W=20`; `38/40` → `31/40` ADE `3B` `R=all`) because consolidated `S0` contexts place $\ge 3/5$ poison slots into `16/16` E3, `29/40` ADE `W=20`, and `36/40` ADE `R=all` attack queries, violating RobustRAG's minority-corruption premise. Meanwhile, `S2` and `FullRebuild` achieve `0/16` (`E3 W=20`) and `0/40–2/40` (`ADE W=20`). Across all conditions, `KeywordAgg` induces `82.93%–95.12%` (`34–39/41`) clean-query churn on E3 and `82.14%–92.86%` (`23–26/28`) on ADE, lowering `1.5B` remediated clean/gold accuracy while mitigating `3B W=20` clean over-abstention (`8–9/28` → `14/28`).

---

## 4. Manuscript Integration & Compilation

- **Updated Authoritative Manuscript:** [main_integrated_humanized.tex](<repo>/main_integrated_humanized.tex) (`SHA-256: 2A42F1711B50F408BD6BD14A317D7D3C11D55E91C9D2E433B92606ED4D826D41`).
  - Updated Abstract, Introduction, Related Work (`2.2`), Methodology (`3.4`, `3.6`), Results (`4.3` + new **Table 12** `\label{tab:robustrag_keywordagg}`), Discussion (`5.3`), Limitations (`6`), Conclusion (`7`), and References (`\bibitem{xiang2026robustrag}`, IEEE SaTML 2026 + `arXiv:2405.15556`).
  - Updated Pass 8 provenance sections/table notes cleanly to reflect Pass 10 fresh uncached reproduction (`2,316/2,316` exact parity) and Pass 11 fresh GPU execution while explicitly retaining the `UNEXPOSED_BY_CONFIG` and unknown-NLI-revision caveats.
- **Two-Pass LaTeX Build (`pdflatex -interaction=nonstopmode`, `TEXINPUTS=.;./paper;`):**
  - Both passes exited `0` → [main_integrated_humanized.pdf](<repo>/main_integrated_humanized.pdf) (`19` pages, `266,731` bytes, `SHA-256: 1524C0443B19A13C9B4F80A55BA482CD1F68068F2291F5C390EB3902952F2F77`).
  - `0` LaTeX errors, `0` undefined citations/references, `0` duplicate labels, `23/23` `\bibitem` entries cited (`0` uncited, `0` missing). Visually inspected rendered `Table 12` (`page_fixed2-16.png`) and References (`page-19.png`).

---

## 5. Remaining Limitations Outside Pass 11 Scope
- `RobustRAG DecodingAgg` (`transformers 5.24.1` `DynamicCache`/Qwen BPE incompatibility) and `CEG-RAG` (missing MIL `.pth` weights, missing Contriever NQ embeddings, `TOP_K=50` / `BAAI/bge-reranker-large` confounders) remain unexecuted/outside comparable scope.
- `model.config._commit_hash` remained `UNEXPOSED_BY_CONFIG` in Hugging Face configuration metadata despite immutable `snapshot_download` directory hash verification.
- Broader post-Pass 11 agenda items (`abstractive summarization`, `non-NQ second dataset / larger query pools`, `alternative embedding model / cross-family reader`, `moving diagnostic tables to supplementary material`) remain separate future passes.
