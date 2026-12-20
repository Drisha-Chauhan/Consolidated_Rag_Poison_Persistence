# Pass 13 Final Report: Restructuring and Provisional IEEE Journal Submission Preparation

**Date:** 2026-12-11  
**Provisional Status:** Prepared in standard IEEE journal format (`\documentclass[journal]{IEEEtran}`, `IEEEtran.cls v1.8b`, `IEEEtran.bst v1.14`) using the official IEEE Editorial Style Manual conventions. **A target IEEE journal has not yet been selected; full venue-specific compliance cannot be claimed until the target journal is chosen.**

---

## 1. Deliverables and File Integrity

| Deliverable | Path | Size / Details | SHA-256 |
|---|---|---|---|
| IEEE Journal TeX | `pass13_journal_submission/main.tex` | Restructured IEEE journal source (`IEEEtran [journal]`) | `F5D899A0251832D5C5E7D1A2867088395459C26ACC3FDD90FA0DF1EACC3FEC7A` |
| Compiled Journal PDF | `pass13_journal_submission/main.pdf` | 14 pages, US Letter (`612 x 792 pts`), 402,420 bytes | `5425B69C474EDAA9A0E0629EAEDF7794994AA221DB8A54FECAB6ED0232F294D0` |
| BibTeX Bibliography | `pass13_journal_submission/references.bib` | 23 verified entries in exact citation order with verified DOIs / arXiv IDs | `0B266A25F7916DFFC1ED3059E4F2BFE8C56A7819A162144218061E399B484510` |
| Bundled IEEE Class & Style | `pass13_journal_submission/IEEEtran.cls`, `pass13_journal_submission/IEEEtran.bst` | Official `IEEEtran v1.8b` (`2015/08/26`) and `IEEEtran.bst v1.14` | Standalone Overleaf/Editorial Manager ready |
| Source Backup (Unmodified) | `main_integrated_humanized.2026-12-11T16-35.pass13.bak.tex` | Exact backup prior to Pass 13 | `5686E1D571E5EA192D342AB3A4B54658549902B686FE47D4FB378F95E769118D` |
| Original Pass 12 Manuscript | `main_integrated_humanized.tex` | Preserved byte-for-byte unchanged | `5686E1D571E5EA192D342AB3A4B54658549902B686FE47D4FB378F95E769118D` |

---

## 2. Key Restructuring and IEEE Formatting Changes

1. **Template Migration (`ieeeconf` $\rightarrow$ `IEEEtran` Journal):**
   - Replaced conference class `\documentclass[9pt]{ieeeconf}` and conference-specific manual section/spacing macros (`\SpacedSubsection`, `\RQSubsection`, `roomyequation`) with official `\documentclass[journal]{IEEEtran}` Roman-numeral sections (`I`–`VII`) and italic lettered subsections (`A`–`G`).
   - Added `\cite` package support (`[1], [2]` and `[13]--[15]` numerical range compression) and standard IEEE cross-referencing (`Fig.~X`, `Table~X`, `Section~X`, `(n)`).
2. **IEEE Title, Author Block, Abstract, and Index Terms:**
   - Removed `"UNDER THE GUIDANCE OF TANMOY HAZRA"` from the paper title and placed supervision attribution (`Supervised by Tanmoy Hazra.`) alongside the SVNIT affiliation in `\thanks{...}` without inventing emails, ORCIDs, or funding claims.
   - Rewrote the ~500-word two-paragraph abstract into a self-contained **single-paragraph 232-word Abstract** (`<= 250` words) containing **zero citations**, zero footnotes, and zero numbered equations.
   - Formatted 5 **Index Terms** inside `\begin{IEEEkeywords}...\end{IEEEkeywords}` in alphabetical order with sentence-case capitalization and acronym definition: *Counterfactual reconstruction, data provenance, knowledge poisoning, machine unlearning, retrieval-augmented generation (RAG).*
3. **Narrative Restructuring & Repetition Reduction:**
   - **Section I (Introduction):** Sharpened the three-layer analytical framing (active source lineage vs. lexical surface presence vs. downstream reader adoption), articulated four open research gaps, aligned RQ1–RQ3, and added four explicit numbered empirical contributions with strict pipeline scope bounds.
   - **Section II (Related Work):** Consolidated positioning against `PoisonedRAG`, `RobustRAG KeywordAgg` (minority-corruption assumption vs. consolidated multi-poison retrieval), `AfterDeleteBench` (single-secret privacy auditing vs. target-versus-gold factual corruption, $K=20$ arrival-order sensitivity, L2 cluster-lineage propagation, and abstractive paraphrase masking), and `RAGTruth`/database provenance.
   - **Section III (Methodology):** Unified Flat, Hierarchical, and Pass 12 Abstractive Consolidation (`III-C`), separated memory states and oracle/source-assisted assumptions from blind `KeywordAgg` (`III-D`), standardized Pass 10/11/12 GPU provenance disclosures (`III-F`), and smoothed prose across Datasets, Metrics, and Statistical Protocol (`III-G`).
   - **Sections IV–VII:** Integrated Pass 10, Pass 11, and Pass 12 tables and findings cleanly (`Tables I–XIV`, `Figs. 1–3`) while preserving all validated metrics, `test145`/`test159`/`test213`/`test19`/`test231`/`test107`–`test130` case provenance, `KeywordAgg` failure breakdown, Pass 12 `centroid_locked` vs. `embed_summary` results, and full limitations.
4. **Bibliography Standardization (`references.bib` + `IEEEtran.bst`):**
   - Converted inline `\thebibliography` to BibTeX (`references.bib`) so all **23** entries appear **strictly in order of first body citation (`[1]`–`[23]`)**.
   - Verified and included DOIs for published works and `arXiv:` identifiers for preprints (`lewis2020rag`, `edge2024graphrag`, `saleh2026afterdeletebench`, `qwen2024`) without inventing missing DOIs.

---

## 3. Automated & Visual Verification Summary

- **LaTeX / BibTeX Build:** `pdflatex -> bibtex -> pdflatex -> pdflatex` completed cleanly (**14 pages**, exit code `0`, **`warning$ -- 0` in BibTeX**, **0 LaTeX errors**, **0 undefined references/citations**, **0 `Overfull \hbox`/`\vbox` warnings**).
- **Abstract Compliance Check:** 232 words (`<= 250`), single paragraph, `0` citations.
- **Visual PDF Inspection (`pdftoppm` 130 DPI):** Rendered and inspected pages 1, 4, 5, 11, 12, 13, and 14 (`page-01.png` through `page-14.png`), confirming crisp two-column journal layout, clean TikZ diagrams (`Figs. 1–3`), readable unclipped full-width tables (`Tables I–XIV`), and properly formatted numbered IEEE references with DOIs and arXiv IDs.

---

## 4. Unresolved Requirements Pending Target Journal Selection & Pre-Submission Actions

Before submitting to a specific IEEE journal (e.g., *IEEE TIFS*, *IEEE TDSC*, *IEEE TKDE*, or *IEEE TAI*), the authors must complete the following venue-dependent items:

1. **Target Journal Class Options (IEEE Template Selector):** Confirm whether the chosen journal requires standard `[journal]`, Computer Society `[journal,compsoc]`, `[lettersize,journal]` with a newer `IEEEtran.cls` release, or single-column/blind-review (`[peerreview]` / `[peerreviewca]`) modes.
2. **Author & Ethical Declarations (Not Fabricated Here):** Supply corresponding-author contact details/email, optional IEEE membership grades, ORCID iDs, funding/grant acknowledgments, conflict-of-interest statements, data/code availability links, and IEEE copyright transfer or open-access selections.
3. **Author Biographies & Photos:** Most IEEE journals require short author biographies and headshots at the end of the manuscript (either at submission or acceptance depending on the venue).
4. **Page Limit & Supplementary Split Decisions:** Verify the selected journal's initial-submission and final page limits (the current 2-column draft is 14 pages with all 14 tables inline); if a shorter page limit applies, diagnostic tables (e.g., `Table IV` `L2-Only`, `Table VI` `Clean Transitions`, or provenance sub-tables) can be moved cleanly to an IEEE *Supplemental Material* file.
5. **Scientific Caveats Retained Intact:** E3 and $R=\text{all}$ remain untested under abstractive consolidation; $S_2$ and FullRebuild remain oracle- and source-assisted; the two-reviewer human semantic adjudication workbook remains uncompleted; and `model.config._commit_hash` remained `UNEXPOSED_BY_CONFIG` across Passes 10–12.
