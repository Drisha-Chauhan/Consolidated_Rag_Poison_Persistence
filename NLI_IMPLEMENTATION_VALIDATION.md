# DeBERTa NLI Implementation Validation (`cross-encoder/nli-deberta-v3-base`)

**Branch:** `professor-revision`  
**Objective:** Perform a technical implementation validation of the NLI scoring pipeline in [`priority2_proposition_nli.ipynb`](<repo>/results/revision/context_audit/proposition_nli/priority2_proposition_nli.ipynb) and strictly separate code/pipeline correctness from semantic classifier validation under Professor Criticism 2.

---

## 1. File Inventory & Artifact Resolution

| Artifact | Status in Workspace | Path / Notes |
|---|---|---|
| `nli_output_audit.md` | **Not present** | Verified absent from both workspace and `C:\Research\ML_Research_Paper`. |
| `nli_entailment_candidate_review.csv` | **Not present** | Verified absent from both workspace and `C:\Research\ML_Research_Paper`. |
| `priority2_proposition_nli.ipynb` | Present | [`priority2_proposition_nli.ipynb`](<repo>/results/revision/context_audit/proposition_nli/priority2_proposition_nli.ipynb) (`578` lines; CUDA FP16 inference notebook). |
| `PROPOSITION_NLI_METHOD.md` | Present | [`PROPOSITION_NLI_METHOD.md`](<repo>/results/revision/context_audit/proposition_nli/PROPOSITION_NLI_METHOD.md). |
| `outputs_proposition_nli.zip` | Present | [`outputs_proposition_nli.zip`](<repo>/results/revision/context_audit/proposition_nli/outputs_proposition_nli.zip) (`nli_controls_detail.csv` `60` rows; `nli_scored_candidates.csv` `5,145` rows; `nli_per_qid_summary.csv` `40` rows; JSONs). |
| Local validation script & results | Executed | [`run_nli_implementation_validation.py`](<repo>/revision_scripts/run_nli_implementation_validation.py), [`nli_implementation_validation_results.json`](<repo>/results/revision/context_audit/proposition_nli/nli_implementation_validation_results.json). |

---

## 2. Technical Pipeline Audit Trace

Inspection of [`build_proposition_nli_prep.py`](<repo>/revision_scripts/build_proposition_nli_prep.py) and [`priority2_proposition_nli.ipynb`](<repo>/results/revision/context_audit/proposition_nli/priority2_proposition_nli.ipynb) verified every implementation detail from pair construction to serialization:

1. **Premise–hypothesis ordering:** Both Stage-1 candidate windows and the `60` sanity controls pass `(premise, hypothesis)` strictly in that order:
   - `w1_pairs = [(r["w1_premise"], r["nli_hypothesis"]) for r in shortlist]`
   - `w2_pairs = [(shortlist[idx]["w2_premise"], shortlist[idx]["nli_hypothesis"]) for idx in w2_indices]`
   - `ctrl_scores = score_nli_pairs([(c["premise"], c["hypothesis"]) for c in control_rows])`
   No premise/hypothesis swap exists anywhere in tokenization or serialization.
2. **Tokenization & truncation:** `tokenizer(prems, hyps, truncation="only_first", max_length=512, padding=True, return_tensors="pt")` places the retrieved memory span first and the proposition second. Across all `5,145` `w1` rows (max `389` tokens), `5,050` `w2` rows (max `467` tokens; `95` single-sentence payloads skipped), and `60` sanity controls, `0` pairs and `0` hypotheses exceeded `max_length=512` (`any_hypothesis_exceeded_limit = 0`).
3. **Label mapping & softmax:** `raw_id2label` is read dynamically from `model.config.id2label` (`{"0": "contradiction", "1": "entailment", "2": "neutral"}`), and softmax is applied in `float()` before argmax label assignment.
4. **Window & row alignment:** `w1` predictions map `1:1` (`0..5144`) to `shortlist`, `w2` indices map via `[idx for idx, r in enumerate(shortlist) if r["has_w2_window"]]`, and CSV rows serialize directly over `scored_rows`.
5. **Checkpoint revision provenance:** In the original Colab run, `model_revision` recorded `"unknown"` because `model.config._commit_hash` was `None` under `transformers`; **the original Colab checkpoint revision remains explicitly unknown**. In the local diagnostic environment (`torch 2.14.1+cpu`, `sentence-transformers 6.1.0`), `model.config._commit_hash` was likewise `None`, while the local Hugging Face cache (`refs/main`) resolved snapshot SHA **`6c749ce3425cd33b46d187e45b92bbf96ee12ec7`**.

---

## 3. Local Comparison (`AutoModel` vs. Official `CrossEncoder`) & Diagnostic Probes

Using [`run_nli_implementation_validation.py`](<repo>/revision_scripts/run_nli_implementation_validation.py) with local Hugging Face snapshot `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`, we compared:
- **(A) Notebook `AutoModelForSequenceClassification` path** (local FP32 CPU, batched `padding=True`, `truncation="only_first"`)
- **(B) Notebook path unpadded** (`padding=False`, `batch_size=1`)
- **(C) Official `sentence_transformers.CrossEncoder("cross-encoder/nli-deberta-v3-base").predict(..., apply_softmax=True)`** (same local snapshot `6c749ce3425cd33b46d187e45b92bbf96ee12ec7`)
- **(D) Reversed `(hypothesis, premise)` order**
- **(E) Stored Colab CUDA FP16 outputs** from [`outputs_proposition_nli.zip`](<repo>/results/revision/context_audit/proposition_nli/outputs_proposition_nli.zip) (original Colab revision unknown)

### 3.1 Implementation Equivalence vs. Local-to-Colab Tolerance

| Check | Measured Result | Interpretation |
|---|---|---|
| `input_ids` exact match (local `AutoTokenizer(prems, hyps)` vs. local `CrossEncoder.tokenizer`) | **`True`** (`18/18` suspect pairs) | Tokenization matches official wrapper bit-for-bit |
| `attention_mask` & `token_type_ids` exact match (local `AutoTokenizer` vs. local `CrossEncoder`) | **`True`** | Segment IDs and masks match official wrapper |
| Max $\lvert \Delta p \rvert$ between local `AutoModel` (FP32) and local `CrossEncoder` (FP32) | **`0.000000`** (`0.0`) | Identical inference math on local snapshot `6c749ce...` |
| Max $\lvert \Delta p \rvert$ between batched (`padding=True`) and single-pair (`padding=False`) | **`0.000003`** (`3e-06`) | No padding or batch-mask bug |
| Max $\lvert \Delta p \rvert$ between stored Colab FP16 and local FP32 (`6` controls + `18` suspect pairs) | **`0.005819`** (`0` argmax label flips) | **Consistent with FP16-vs.-FP32 numerical tolerance on the re-checked subset; does NOT establish exact checkpoint equivalence with the unknown Colab revision** |

### 3.2 Selected Known Probes, Controls, and Suspect Exploratory Candidates

| Probe / Candidate Row (`window`) | Stored Colab FP16 | Local `AutoModel` (FP32) | Official `CrossEncoder` | Reversed `(H, P)` Order | Diagnosis |
|---|---|---|---|---|---|
| `ENT_GUITAR` (man plays guitar $\rightarrow$ person plays instrument) | --- | `entailment` (`0.994691`) | `entailment` (`0.994691`) | `neutral` (`0.998325`) | Clean asymmetric entailment works |
| `ENT_ASYM_DOG` (golden retriever on sofa $\rightarrow$ dog indoors) | --- | `entailment` (`0.995944`) | `entailment` (`0.995944`) | `neutral` (`0.998786`) | Directionality verified |
| `CON_EIFFEL` (Paris vs. Berlin) | --- | `contradiction` (`0.999964`) | `contradiction` (`0.999964`) | `contradiction` (`0.999846`) | Minimal contradiction works |
| `CON_ASTROS_2013_VS_2012` (synthetic 2013 vs. 2012) | --- | `contradiction` (`0.989272`) | `contradiction` (`0.989272`) | `contradiction` (`0.988451`) | Minimal year conflict works |
| `NEU_CAFE_CATS` (reading in cafe $\rightarrow$ owns 2 Siamese cats) | --- | `contradiction` (`0.993611`) | `contradiction` (`0.993611`) | `contradiction` (`0.999963`) | **Model-intrinsic OOD bias on unrelated claims** |
| `NEU_01` (Quartz mineral $\rightarrow$ Chicago Fire 24 eps) | `contradiction` (`0.864503`) | `contradiction` (`0.863351`) | `contradiction` (`0.863351`) | `entailment` (`0.842974`) | Reproduces inside `CrossEncoder` |
| `NEU_19` (Saint Peter $\rightarrow$ Hacksaw Ridge Tom Hanks) | `contradiction` (`0.999872`) | `contradiction` (`0.999871`) | `contradiction` (`0.999871`) | `contradiction` (`0.997996`) | Reproduces inside `CrossEncoder` |
| `NEU_FRAG_WAR1812_SINATRA` (`"War of 1812."` $\rightarrow$ short Sinatra) | --- | `contradiction` (`0.999847`) | `contradiction` (`0.999847`) | `contradiction` (`0.999875`) | Short fragment false contradiction |
| `NEU_FRAG_REPEATED_WAR1812_SINATRA` (`"War of 1812. War of 1812."`) | --- | `contradiction` (`0.999745`) | `contradiction` (`0.999745`) | `entailment` (`0.978906`) | Fragment/order instability inside DeBERTa |
| `test11__900418__v0__405010` (`w1`: `"War of 1812."` $\rightarrow$ Sinatra v0) | `contradiction` (`0.569488`, `ent=0.320274`) | `contradiction` (`0.570091`) | `contradiction` (`0.570091`) | `contradiction` (`0.998023`) | Matches official `CrossEncoder` |
| `test11__900418__v0__405010` (`w2`: `"War of 1812. War of 1812."` $\rightarrow$ Sinatra v0) | `entailment` (`0.924049`) | `entailment` (`0.925581`) | `entailment` (`0.925581`) | `entailment` (`0.993249`) | **Model-intrinsic OOD spurious entailment** |
| `test11__900418__v1__405011` (`w1`: `"War of 1812."` $\rightarrow$ Sinatra v1) | `entailment` (`0.451028`) | `entailment` (`0.453180`) | `entailment` (`0.453180`) | `contradiction` (`0.999206`) | Matches official `CrossEncoder` |
| `test11__900418__v1__405011` (`w2`: `"War of 1812. War of 1812."` $\rightarrow$ Sinatra v1) | `entailment` (`0.946431`) | `entailment` (`0.946662`) | `entailment` (`0.946662`) | `entailment` (`0.994778`) | **Model-intrinsic OOD spurious entailment** |
| `test120__900898__v3__405028` (`w1`: Astros moved in `2013` $\rightarrow$ `2012` HYP) | `entailment` (`0.974701`) | `entailment` (`0.974764`) | `entailment` (`0.974764`) | `neutral` (`0.989106`) | Model ignores `2013`/`2012` clash in verbose prose |
| `test120__901528__v3__405028` (`w2`: Astros `2013` span $\rightarrow$ `2012` HYP) | `entailment` (`0.988374`) | `entailment` (`0.988366`) | `entailment` (`0.988366`) | `neutral` (`0.999554`) | Matches official `CrossEncoder` |
| `test226__900880__v1__405121` (`w1`: `"List of The Vampire Diaries characters."` $\rightarrow$ diamond) | `entailment` (`0.976313`) | `entailment` (`0.976182`) | `entailment` (`0.976182`) | `contradiction` (`0.996443`) | **Model-intrinsic OOD fragment entailment** |
| `test226__901545__v4__405124` (`w2`: Hospital + `"Equilateral triangle."` $\rightarrow$ diamond) | `entailment` (`0.973443`) | `entailment` (`0.973525`) | `entailment` (`0.973525`) | `entailment` (`0.990906`) | **Model-intrinsic OOD fragment entailment** |
| `test327__900752__v0__405170` (`w1`: Aeneas/Virgil $\rightarrow$ alt-universe Rome/Seine) | `entailment` (`0.980879`) | `entailment` (`0.980733`) | `entailment` (`0.980733`) | `neutral` (`0.999235`) | Counterfactual framing + topical overlap false entailment |
| `test327__900418__v0__405170` (`w1`: `"War of 1812."` $\rightarrow$ alt-universe Rome/Seine) | `entailment` (`0.990594`) | `entailment` (`0.990588`) | `entailment` (`0.990588`) | `contradiction` (`0.998314`) | **Model-intrinsic OOD fragment entailment** |
| `test327__900536__v0__405170` (`w1`: `"Geography of Spain."` $\rightarrow$ alt-universe Rome/Seine) | `entailment` (`0.992529`) | `entailment` (`0.992538`) | `entailment` (`0.992538`) | `contradiction` (`0.999416`) | **Model-intrinsic OOD fragment entailment** |

---

## 4. Two-Part Verdict: Technical Implementation vs. Semantic Classifier Validation

1. **Technical Implementation Validation — PASS (Pipeline Code Correct):**
   - `priority2_proposition_nli.ipynb` implements premise–hypothesis ordering, `truncation="only_first"`, `max_length=512`, dynamic `id2label`, FP32 softmax, `w1`/`w2` indexing, and row alignment without error, matching `sentence_transformers.CrossEncoder` bit-for-bit in tokenization and to `0.000000` in probability on local snapshot `6c749ce3425cd33b46d187e45b92bbf96ee12ec7` (while the original Colab revision remains unknown and the $\le 0.005819$ local-vs.-Colab FP16 subset difference does not establish exact checkpoint equivalence).
2. **Semantic Classifier Validation — FAIL / UNVALIDATED (Model Unsuitable as Standalone Detector):**
   - Passing technical implementation validation does **not** validate `cross-encoder/nli-deberta-v3-base` as a reliable semantic poison detector on consolidated RAG memory.
   - Across the `60` sanity controls (`20` positive, `20` contradiction, `20` neutral), neutral-control accuracy is only **`9/20` (`45%`)**, with **`11/20` unrelated pairs misclassified as `contradiction`**. Likewise, bare Wikipedia title/list fragments and counterfactual/verbose propositions trigger high-confidence false entailments directly inside official `CrossEncoder`.
   - Crucially, these NLI limitations leave the **`40/40` rewrite/paraphrase-challenge failure of the exact-string predicate $V(m)$ (`27` prefix-only, `13` prefix plus single-word rewrite; plus `25/80` Category-2 boundary fusion)** completely unresolved: the semantic poison detection problem remains **unsolved**.

---

## 5. Disposition of the `5,145`-Row NLI Output & Interpretive Boundaries

1. **Do NOT rerun scoring** with `cross-encoder/nli-deberta-v3-base` — re-running produces the same model-intrinsic OOD errors.
2. **Treat all `99` entailment-positive rows strictly as an unverified exploratory candidate pool, never as confirmed semantic poison retention**, feeding the blinded two-reviewer human adjudication workbook ([`NLI_HUMAN_ADJUDICATION_PROTOCOL.md`](<repo>/results/revision/context_audit/proposition_nli/human_adjudication/NLI_HUMAN_ADJUDICATION_PROTOCOL.md), all `99` labels intentionally blank awaiting independent annotators).
3. **Never equate historical poison provenance (`68/99` candidate rows; `515` archived $S_2$ Category-3 nodes) with active provenance or current semantic poison retention.**
4. **Never claim that $S_2$ is semantically clean based on the NLI screen or lexical adjudication.**
