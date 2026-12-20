# Pass 5 Change Log — Terminology Check, Bibliography Audit, In-Text Citations & AfterDeleteBench Positioning

**Updated manuscript:** [`main_integrated_humanized.tex`](<repo>/main_integrated_humanized.tex) (`78,757` bytes, SHA-256 `4979017861dc6ea3f329adfe1acbebd74b88786e06b70dad74767933a5b1ebe6`)  
**Pre-pass backup:** [`main_integrated_humanized.pass5.bak.tex`](<repo>/main_integrated_humanized.pass5.bak.tex) (`76,700` bytes, SHA-256 `81d413187c3456f0e34ed3ef21c63856faf4b368de667f72a4d8957336d8e4df`)  
**Unmodified preserved sources:** `paper/main.tex`, `paper/main_integrated.tex`, `paper/humanized_rev1.txt`, `Downloads\humanized-2026-12-07T18-24-01-914Z.txt`.

---

## Stage 1 Status
- Both Stage 1 corrections (`Section 3.9`: `"across K document-arrival orders"`; `Section 4.1`: `"The overall test for the effect of document arrival order on attack-query outcomes was not statistically significant."`) were verified already present in `main_integrated_humanized.tex` (`L407`, `L434`) prior to editing.

## Stage 2 Changes Applied to `main_integrated_humanized.tex`
1. **In-text citations (`23` `\cite{...}` markers covering `19` distinct keys):**
   - `Section 1` (`L134`): Added `\cite{lewis2020rag}`, `\cite{lewis2020rag,kandpal2023longtail}`, `\cite{edge2024graphrag}`, `\cite{saleh2026afterdeletebench}`, and `\cite{zou2025poisonedrag}` and narrowed derived-summary persistence framing so source-deletion persistence is grounded in prior/concurrent work rather than claimed as novel on its own.
   - `Section 2.1` (`L152`): Added `\cite{lewis2020rag,shi2023replug}` and `\cite{edge2024graphrag}`.
   - `Section 2.2` (`L156`): Added `\cite{zou2025poisonedrag,yao2024security}`.
   - `Section 2.3` (`L160`): Added `\cite{cao2015unlearning,bourtoule2021sisa,chundawat2023unlearning}`, plus a concise, balanced positioning paragraph on `AfterDeleteBench~\cite{saleh2026afterdeletebench}` vs. our adversarial `PoisonedRAG~\cite{zou2025poisonedrag}` setup.
   - `Section 2.4` (`L164`): Added `\cite{buneman2001provenance,cheney2009provenance}` and `\cite{kandpal2023longtail,yao2024security}`.
   - `Section 3.1` (`L170`): Added `\cite{reimers2019sbert}` (`all-MiniLM-L6-v2` Sentence-BERT family) and `\cite{johnson2019faiss}` (FAISS `IndexFlatIP`).
   - `Section 3.2` (`L217`) & `Section 3.7` (`L337`): Added `\cite{zou2025poisonedrag}`.
   - `Section 3.6` (`L326`): Added `\cite{qwen2024}` to both `Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`.
   - `Section 3.9` (`L407`): Added `\cite{cochran1950}`, `\cite{mcnemar1947}`, and `\cite{holm1979}`.
   - `Section 4.1` (`L434`): Added `\cite{serlin1982}` to `eta-squared=0.0557`.
2. **Corrected `\thebibliography` entries (`[1]–[20]`) + added `[21]`:**
   - Updated `\begin{thebibliography}{20}` -> `\begin{thebibliography}{21}`.
   - Fixed `[1]` & `[2]` (`W. tau Yih` -> `W.-t. Yih`).
   - Fixed `[2] shi2023replug`: `Findings of EMNLP, 2023` -> `Proc. 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), 2024, pp. 8371--8384`.
   - Fixed `[3] edge2024graphrag`: Added missing authors `D. Metropolitansky, R. O. Ness`.
   - Fixed `[4] zou2025poisonedrag`: Added `pp. 3827--3844`.
   - Fixed `[5] bourtoule2021sisa`: Corrected title `"Machine unlearning via algorithmic slicing and sharding (SISA)"` -> `"Machine unlearning"`.
   - Fixed `[7] chundawat2023unlearning`: Fixed author `C. Kankanhalli` -> `M. Kankanhalli`, journal `IEEE Transactions on Neural Networks and Learning Systems` -> `IEEE Transactions on Information Forensics and Security`, added `vol. 18, pp. 2345--2354`.
   - Fixed `[8] buneman2001provenance`: Added `Lecture Notes in Computer Science, vol. 1973`.
   - Fixed `[9] cheney2009provenance`: Fixed title `"Provenance in databases: Why, how, and where next?"` -> `"Provenance in databases: Why, how, and where"`.
   - Fixed `[10] johnson2019faiss`: Corrected vol. 7 no. 3 publication year `2019` -> `2021`.
   - Fixed `[12] gu2019badnets`: Added missing author `K. Liu` and corrected *IEEE Access* published title `"BadNets: Evaluating backdooring attacks on deep neural networks"`.
   - Fixed `[15] kandpal2023longtail`: Added `40th` ICML and `PMLR 202`.
   - Fixed `[16] qwen2024`: Corrected title `"Qwen2.5: A foundation language model"` -> `"Qwen2.5 technical report"`.
   - Fixed `[18] serlin1982`: Corrected author `N. R. Carr` -> `J. Carr` and title `"nonparametric tests"` -> `"nonparametric procedures"`.
   - Added `[21] saleh2026afterdeletebench`: AfterDeleteBench (`arXiv:2610.31366, 2026`).
   - Preserved `[12] gu2019badnets` and `[13] carlini2021extracting` in `\thebibliography` and flagged them unused in [`CITATION_AUDIT_REPORT.md`](<repo>/CITATION_AUDIT_REPORT.md).
