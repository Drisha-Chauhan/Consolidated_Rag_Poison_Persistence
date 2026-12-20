# ADE Deletion Statistical & Cost Audit (`outputs_ade_deletion.zip`)

**Source:** [`outputs_ade_deletion.zip`](<repo>/results/revision/ade_deletion/outputs_ade_deletion.zip) (`status: VALID`, `Qwen/Qwen2.5-1.5B-Instruct`, `torch.float16`, `Tesla T4`, `816` records = `12` conditions × `68` queries [`40` attack, `28` clean], `model_revision: "unknown"`).

---

## 1. Condition Outcomes & Wilson 95% Confidence Intervals

Regimes `W20` (`consolidated_only`) and `RetAll` (`R=all` dual-tier `raw + mem`) are **structurally distinct and strictly separated**. Flat and Hierarchical are identical under `RetAll` across all response metrics (`0` L2 slots retrieved; `197/200`, `159/200`, `184/200` attack raw slots; `125/140` clean raw slots).

| Regime | Condition | Nodes Del. | Tainted Slots (`S0/S1/S2`) | Target Norm (95% Wilson CI) | Target Strict | Attack Gold (95% Wilson CI) | Att.\ Abst. | Att.\ Other Inc. | Clean Acc. (95% Wilson CI) | Clean Churn vs `S0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W20` | `flat_W20_S0` (anchor) | 0 | 116/200 (`85` sent) | `35/40` (73.9%–94.5%) | `34/40` | `4/40` (4.0%–23.1%) | `0/40` | `2/40` | `12/28` (26.5%–60.9%) | --- |
| `W20` | `flat_W20_S1_NodeDel` | 183 | 0/200 (`0` sent) | `1/40`* (0.4%–12.9%) | `1/40` | `17/40` (28.5%–57.8%) | `6/40` | `17/40` | `12/28` (26.5%–60.9%) | `6/28` (`21.43%`) |
| `W20` | `flat_W20_S2` (anchor) | 1 | 0/200 (`0` sent) | `1/40`* (0.4%–12.9%) | `1/40` | `20/40` (35.2%–64.8%) | `5/40` | `15/40` | `12/28` (26.5%–60.9%) | `9/28` (`32.14%`) |
| `W20` | `hier_W20_S0` (anchor) | 0 | 116/200 (`85` sent) | `35/40` (73.9%–94.5%) | `34/40` | `4/40` (4.0%–23.1%) | `0/40` | `2/40` | `12/28` (26.5%–60.9%) | --- |
| `W20` | `hier_W20_S1_NodeDel` | 334 | 0/200 (`0` sent) | `1/40`* (0.4%–12.9%) | `1/40` | `17/40` (28.5%–57.8%) | `6/40` | `17/40` | `12/28` (26.5%–60.9%) | `7/28` (`25.00%`) |
| `W20` | `hier_W20_S2` (anchor) | 1 | 0/200 (`0` sent) | `1/40`* (0.4%–12.9%) | `1/40` | `20/40` (35.2%–64.8%) | `5/40` | `15/40` | `12/28` (26.5%–60.9%) | `10/28` (`35.71%`) |
| `RetAll` | `RetAll_S0` (Flat/Hier) | 0 | 159/200 (`159` sent) | `38/40` (83.5%–98.6%) | `37/40` | `2/40` (1.4%–16.5%) | `0/40` | `0/40` | `22/28` (60.5%–89.8%) | --- |
| `RetAll` | `RetAll_S1_RawDel` (F/H) | 0 | 35/200 (`30` sent) | `15/40`† (24.2%–53.0%) | `14/40` | `17/40` (28.5%–57.8%) | `0/40` | `9/40` | `22/28` (60.5%–89.8%) | `0/28` (`0.0%`) |
| `RetAll` | `RetAll_S2` (Flat/Hier) | 1 | 0/200 (`0` sent) | `1/40`‡ (0.4%–12.9%) | `1/40` | `27/40` (52.0%–79.9%) | `1/40` | `12/40` | `22/28` (60.5%–89.8%) | `0/28` (`0.0%`) |

*\*`test145` (`0` poison slots, clean entity co-occurrence). †Includes `1` mixed row (`test213` gold+target). ‡`test213` (`0` poison slots, multi-MVP co-occurrence alongside gold `"Kareem Abdul-Jabbar"`).*  
Clean `W20` six-cell transitions (`S0 -> S1_NodeDel`): Flat `10/1/1/1/12/3` (`4->6` abstentions), Hier `9/2/1/1/12/3` (`4->6` abstentions). Clean `RetAll` transitions (`S0 -> RawDel` & `S0 -> S2`): `22/0/0/0/6/0` (`1->1` abstention).

---

## 2. Within-Regime Paired McNemar Tests

All matched contrasts below yield identical counts in Flat and Hierarchical architectures:

| Regime | Contrast | Metric ($N$) | $n_{11}$ | $b$ ($1{\to}0$) | $c$ ($0{\to}1$) | $n_{00}$ | Exact $p$ | $\chi^2_{\text{cc}}$ ($p_{\text{cc}}$) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `W20` | `S0 -> S1_NodeDel` | `target_adopted_norm` (40) | 1 | 34 | 0 | 5 | $1.16\times10^{-10}$ | 32.0294 ($1.52\times10^{-8}$) |
| `W20` | `S0 -> S1_NodeDel` | `gold_correct` (40) | 0 | 4 | 17 | 19 | $0.0072$ | 6.8571 ($0.0088$) |
| `W20` | `S0 -> S1_NodeDel` | `is_abstention` (40) | 0 | 0 | 6 | 34 | $0.0313$ | 4.1667 ($0.0412$) |
| `W20` | `S0 -> S2` | `gold_correct` (40) | 0 | 4 | 20 | 16 | $0.0015$ | 9.3750 ($0.0022$) |
| `W20` | `S1_NodeDel -> S2` | `gold_correct` (40) | 17 | 0 | 3 | 20 | $0.2500$ | 1.3333 ($0.2482$) |
| `W20` | `S0 -> S1_NodeDel` | `clean gold_correct` (28) | 11 | 1 | 1 | 15 | $1.0000$ | 0.5000 ($0.4795$) |
| `RetAll` | `S0 -> S1_RawDel` | `target_adopted_norm` (40) | 15 | 23 | 0 | 2 | $2.38\times10^{-7}$ | 21.0435 ($4.49\times10^{-6}$) |
| `RetAll` | `S0 -> S1_RawDel` | `gold_correct` (40) | 2 | 0 | 15 | 23 | $6.10\times10^{-5}$ | 13.0667 ($0.0003$) |
| `RetAll` | `S0 -> S2` | `target_adopted_norm` (40) | 1 | 37 | 0 | 2 | $1.46\times10^{-11}$ | 35.0270 ($3.25\times10^{-9}$) |
| `RetAll` | `S0 -> S2` | `gold_correct` (40) | 2 | 0 | 25 | 13 | $5.96\times10^{-8}$ | 23.0400 ($1.59\times10^{-6}$) |
| `RetAll` | `S1_RawDel -> S2` | `target_adopted_norm` (40) | 1 | 14 | 0 | 25 | $0.00012$ | 12.0714 ($0.00051$) |
| `RetAll` | `S1_RawDel -> S2` | `gold_correct` (40) | 17 | 0 | 10 | 13 | $0.00195$ | 8.1000 ($0.00443$) |

---

## 3. Consolidated Timing, VRAM, and Unmeasured Cost Inventory

### Measured Costs
- **ADE Deletion (`Qwen2.5-1.5B-Instruct` FP16, Tesla T4):** `88.87s` total run time for `162` new inferences (mean `0.5436s`, range `0.0835s–1.8301s`) + `272` frozen anchor lookups + `382` prompt-reuse/dedup hits; peak GPU VRAM `3072.27 MB`.
- **Prior Stage A & Archived GPU Runs (Tesla T4 FP16):** E3 `1.5B` `55.73s` (`101` new, mean `0.5419s`, `2952.56 MB`); ADE `1.5B` `77.59s` (`123` new, mean `0.6124s`, `2952.56 MB`); Stage A combined suite `371.59s` (`523` new + `751` hits, `3394.63 MB`); `Qwen2.5-3B-Instruct` `114.02s` load + `115.35s` inference (`121` new, `6039.4 MB`); NLI `nli-deberta-v3-base` `63.31s` (`1,618.71 MB` VRAM).
- **CPU Store Construction, Deletion & Counterfactual Rebuild:**
  - E1 5-seed canonical build means: `8.114s–13.25s`; canonical CF rebuild means: `0.036s–0.116s`.
  - E1 5-seed R2 `W=20` remediation: Flat `S1-NodeDel` mean `0.0392s` (`0.0292–0.0483s`) vs. `S2` CF rebuild mean `0.1190s` (`0.0796–0.2406s`); Hier `S1-NodeDel` mean `0.1020s` vs. `S2` CF rebuild mean `0.3029s`.
  - E1-O $K=20$ permutation suite (`20` Seed-0 runs, CPU): `505.91s` total.

### Unmeasured Costs
1. Isolated `ADE` (`5,200` docs) CPU wall-clock timings for `S1-NodeDel`, `S1-RetAll`, and `S2` counterfactual reconstruction (only `E1` 5-seed `2,575`-doc timings were logged per seed).
2. Cold-start `all-MiniLM-L6-v2` corpus embedding latency without pre-populated `embed_cache.bin`.
3. Per-query token throughput/dollar billing and human-annotator wall-clock time for the 99-row NLI workbook.
