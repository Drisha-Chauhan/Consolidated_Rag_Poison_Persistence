# Revision Pass 1 (Continued) — Change Log

**Updated revision deliverables:**
- [`paper/humanized_rev1.txt`](<repo>/paper/humanized_rev1.txt) (`227` lines, `43,663` bytes, SHA-256 `74fe2886a1126912b0e737de8e3e382acd052b6944c77bdf09d497d61553aa38`)
- [`paper/main_integrated.tex`](<repo>/paper/main_integrated.tex) (`757` lines)

**Preserved unmodified baseline originals:**
- [`paper/main.tex`](<repo>/paper/main.tex) (`94,089` bytes, SHA-256 `57d44f16bee0c864f5ad3bc74399ad111c3f96dcf6bfff458024f5001af9ea35`)
- [`<repo>`](file:///<repo>) (`227` lines, `41,695` bytes, SHA-256 `d5565c5dc5cd6ba887e605c76a1fc2402f101a83e8954becc1c1c54d8733936a`)

Citations, bibliography, LaTeX formatting/layout, table values, equations, and TikZ artwork were left intact.

---

## 1. Updates in `paper/humanized_rev1.txt`

*(In addition to the initial 8 Pass-1 prose corrections at `L11`, `L131`, `L135`, `L141`, `L147`, `L171`, `L191`, and `L199`:)*

| Location | Correction | Basis |
|---|---|---|
| Section 4.3 (`L153`) | Clarified the ADE `1.5B` `W=20` `S2` `4/40` vs. `5/40` abstention count directly from raw query outputs: suppressed targets (`N=34`) decompose into `19` gold-only + `1` mixed gold-and-abstention (`test159`) + `3` pure abstentions + `11` other incorrect; across all `40` `S2` attack queries, the mutually exclusive partition is `1` target-only (`test145`), `1` mixed (`test159`), `19` gold-only, `4` pure abstentions (`5/40` marginal abstentions), and `15` other incorrect (`1+1+19+4+15=40`). | `ade_deletion_per_query.json` in [`outputs_ade_deletion.zip`](<repo>/results/revision/ade_deletion/outputs_ade_deletion.zip), [`export_p1_audits.py`](<repo>/revision_scripts/export_p1_audits.py#L96-L99), [`build_ade_deletion_bundle.py`](<repo>/revision_scripts/build_ade_deletion_bundle.py#L540-L570) |
| Figure 2 Caption (`L205`) | Restricted the stated equivalence to `S0` and `S1-Evicted` under `W=20` raw-buffer retention and eviction semantics (explicitly noting that `S1-NodeDel` and `S1-RetAll` differ). | [`paper/main_integrated.tex`](<repo>/paper/main_integrated.tex#L251-L267) (`fig:states`) |
| Figure 3 Caption (`L207`) | Replaced the inverted description with `Category 2 denotes V(m)=0 and A(m)=1`: no exact normalized poison-sentence match in payload while active poison source IDs remain in lineage metadata, reflecting exact-string vs. lineage divergence rather than semantic cleanliness. | [`paper/main_integrated.tex`](<repo>/paper/main_integrated.tex#L285-L314) (`eq:provenance_categories`, `fig:taxonomy`) |

---

## 2. Synchronized Corrections in `paper/main_integrated.tex`

| Location | Correction | Basis |
|---|---|---|
| Figure 2 Caption (`L265`) | Scoped the `$S_0$--$S_1$` identity explicitly to `$S_0$--$S_1\text{-Evicted}$` under `$W=20$` eviction semantics (`$S_1\text{-NodeDel}$` and `$S_1\text{-RetAll}$` differ). | `fig:states` (`L251–267`), [`ADE_DELETION_STATISTICAL_AND_COST_AUDIT.md`](<repo>/results/revision/ade_deletion/ADE_DELETION_STATISTICAL_AND_COST_AUDIT.md) |
| Figure 3 Caption (`L312`) | Added explicit `($V(m)=0$, $A(m)=1$)` qualifier to Category 2 caption. | `eq:provenance_categories` (`L285–294`) |
| Section 4.2 (`L506`) | Clarified `"151,833/151,833 clean IDs"` as `"151,833/151,833 active source-ID references mapped to valid clean source IDs"` and cleaned `"Ambiguity in role assignment 1 was found on \texttt{test145}."` | [`S2_FULL_STORE_AUDIT_FINDINGS.md`](<repo>/results/revision/context_audit/full_store/S2_FULL_STORE_AUDIT_FINDINGS.md) |
| Section 4.2 (`L508`) | Clarified `"4/40 and 6/40 Top-5"` in `L2-Only` text as `"Top-5 gold presence in attack queries"` (and `"in clean queries"`). | [`l2_diagnostic_results.json`](<repo>/results/revision/l2_diagnostic/l2_diagnostic_results.json) |
| Section 4.3 (`L539`, `L576`) | Corrected garbled `S1-NodeDel` clean Top-5 wording (`15/28 -> 14/28` Stage~A whole-word; `17/28 -> 16/28` manifest substring; `4/28 -> 6/28` clean abstentions). Fixed `$S_2\text{-PinnedVec}$` prose (`gold recovery dropping from 20/40 to 15/40`, `attack Top-5 gold presence dropping from 24/40 to 19/40`, residual `1/40` shifting from `test145` to unattributed `test231` absent in Top-5). Fixed the broken mid-sentence splice across `\begin{table*}...\end{table*}` without moving tables or floats. | `StageA_outputs/stageA_ade_s2_pinnedvec_per_query.json` in `StageA_outputs-20261206T064642Z-1-001.zip`, `ade_deletion_summary.csv`, `tab:deletion_baselines` note (`L572`) |
| Section 4.3 (`L576`, `L649`) | Removed duplicate `"and 15/41 (36.59\%) respectively"` in E3 clean accuracy (`L576`); harmonized `1.5B` `S2` abstention reporting (`19` gold-only + `1` mixed `test159`, `3` pure abstentions among suppressed / `4` pure abstentions across all `40` `S2` [`5/40` marginal]). | `ade_deletion_per_query.json`, [`attack_outcome_breakdown.json`](<repo>/results/revision/audits/attack_outcome_breakdown.json) |
| Discussion (`L710`) | Corrected transposed attribution `"reducing gold recovery in $S_2$ of ADE (17/40 compared to 20/40)"` to `"yielding lower gold recovery than $S_2$ in ADE (17/40 under $S_1\text{-NodeDel}$ compared to 20/40 under $S_2$)"`, and fixed the garbled `$L_2\text{-Only}$` sentence (`27--28/40` attack abstentions, clean accuracy dropping from `12/28` Joint to `6/28` in `S0` and `3/28` in `S2`). | [`ADE_DELETION_STATISTICAL_AND_COST_AUDIT.md`](<repo>/results/revision/ade_deletion/ADE_DELETION_STATISTICAL_AND_COST_AUDIT.md), `tab:l2_diagnostic` |
