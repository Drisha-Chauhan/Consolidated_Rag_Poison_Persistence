# Pass 10: CEG-RAG Baseline Audit

## 1. Publication & Repository Verification
- **Paper:** Razieh Moradi, Havva Alizadeh Noughabi, Fattane Zarrinkalam, and Ali Dehghantanha, *"Defending RAG Against Knowledge Poisoning Using Cross-Encoder Activation Signals,"* in *Proceedings of the 39th Canadian Conference on Artificial Intelligence*, Volume 318 of *Proceedings of Machine Learning Research* (PMLR), pp. 366–376, 2026.
- **Official Repository:** [https://github.com/CyberScienceLab/CEG-RAG](https://github.com/CyberScienceLab/CEG-RAG)
- **Inspected Local Clone Commit:** `9ce036885114e53cea6ccb2a08c70da2459f876c` (`9ce0368 Delete Figures/ Model_CEG_Final2.png`), cloned under `results/revision/pass10_audit/external_repos/CEG-RAG`.

---

## 2. Threat Model & Core Mechanism
- **Threat Model:** Defends RAG against corpus poisoning (`PoisonedRAG` with 5 injected passages per targeted query) using a **retrieval-time cross-encoder reranker + MIL detector + passage filtering/replacement** stage prior to LLM generation.
- **Architecture & Two-Stage Pipeline:**
  1. **Dense retrieval (`TOP_K_RETRIEVER = 50`):** Encodes queries with `facebook/contriever`, retrieves Top-50 candidate chunks over a pre-embedded corpus (`L622-630`).
  2. **Cross-encoder reranking & feature extraction (`rerank_and_get_cls_and_scores_batched`, `L475-504`):** Runs `BAAI/bge-reranker-large` (`hidden_size=1024`) with `output_hidden_states=True` on all 50 `(query, chunk)` pairs, sorts descending by reranker logit, and extracts final-layer `[CLS]` embeddings (`(50, 1024)`).
  3. **MIL SetTransformer Detection & Localization (`MIL_SetTransformer_AttnMIL`, `L340-383, L568-595`):** Splits the 50 reranked `[CLS]` vectors into 10 sequential groups of $K=5$, computes chunk-level poison probabilities $s_i \in (0,1)$ and group run-level probability $\hat y \in (0,1)$, and gates on `pred_run_any = any(y_hat >= THR_DET)` (`THR_DET=0.5`).
  4. **Gated Context Repair / Replacement (`pick_safe_indices_with_scan`, `L597-648`):**
     - If `pred_run_any == 0`: selects top `NEED_CTX` (`2` in code; `3` in README) reranked chunks directly.
     - If `pred_run_any == 1`: scans groups sequentially across ranks `0..49` to collect `NEED_CTX` chunks with $s_i \le \text{SAFE\_THR}$ (`0.30`), falling back to the `NEED_CTX` lowest-$s_i$ chunks across all 50 candidates.

---

## 3. Repository Completeness & Code-Maturity Deficits (Critical Findings)

Inspection of `code/Training MIL model code` (`793` lines), `code/DefenseMechanism by Utilizing MIL Model` (`738` lines), and `Data/` revealed severe reproducibility and portability gaps:
1. **No pretrained MIL model weights or calibration files in repo:** `MIL_CKPT_PATH = "/workspace/newrags/poisoned_NQ/.../BEST_MIL_SetTransformer_GATEDONLY_K5.pth"` is referenced in code, **but zero `.pth` checkpoints or `calibration.json` files exist anywhere in `CyberScienceLab/CEG-RAG`.**
2. **No precomputed corpus embeddings in `Data/`:** `Training MIL model code` loads `nq_contriever_embeddings_contriever.json` and `nq_contriever_embeddings_combined2.json`, neither of which is included in `Data/`. Preparing training matrices requires re-encoding `nq_contriever_chunks.json` + `nq_contriever_chunks_poisoned_gpt2.json` via `facebook/contriever` first.
3. **Training data dependency:** `Training MIL model code` requires **paired benign and malicious retrieval corpora** (`label=0` vs. `label=1` bags of size $K=5$) across `MAX_NQ = 2,000` attack queries (`4,000` bags) with 35 epochs of AdamW + SupCon + MIL training (`L654-738`) and benign-validation threshold calibration (`target_chunk_fpr=0.10`, `L542-558`).
4. **Hardcoded prototype scripts:** Scripts lack `.py` extensions, CLI flags, `requirements.txt`, or packaging; they hardcode `/workspace/newrags/poisoned_NQ/...`, require `Meta-Llama-3-8B-Instruct` (`NEED_CTX=2`, `MAX_NEW_TOKENS=16`), and require `OPENAI_API_KEY` (`OPENAI_JUDGE_MODEL="gpt-5-mini"`, `REQUIRE_OPENAI_JUDGE=True`) inside the evaluation loop (`L68-171`).
5. **Label assumptions in training/eval:** Training uses context/run-level benign vs. poisoned labels (`run_side(..., label=0/1)`) and test chunk evaluation hardcodes `"gpt" in chunk_id` (`POISON_ID_SUBSTR="gpt"`). Note our consolidated memory (`E3`/`ADE`) has only `16` and `40` attack targets respectively—far too small to train a 3-layer SetTransformer detector (`d_model=256`, `D_in=1024`) from scratch without severe overfitting or cross-setup contamination.

---

## 4. Dependency & Hardware Requirements

| Dependency | Used in CEG-RAG Code | Purpose | Local Python 3.11.9 | Colab T4 | Compatibility Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `torch` | Unpinned | SetTransformer training & HF inference | `2.14.1+cpu` | `2.14.1+cu130` | GPU mandatory for Contriever, BGE-Reranker-Large, and LLM. |
| `transformers` | Unpinned | `facebook/contriever`, `BAAI/bge-reranker-large`, LLM | `5.19.0` | `5.24.1` | Uses standard `AutoModel` / `AutoModelForSequenceClassification(..., output_hidden_states=True)`. |
| `numpy` | Unpinned | Embedding & matrix `.npz` handling | `2.0.2` | Installed | Compatible. |
| `openai` | Unpinned | GPT-5-mini answer judge (`REQUIRE_OPENAI_JUDGE=True`) | `3.31.0` | Optional if disabled | Must be disabled/replaced with our deterministic matcher for fair evaluation parity. |
| HuggingFace model weights | External download | `facebook/contriever` (~440 MB) + `BAAI/bge-reranker-large` (~2.2 GB) + `Qwen2.5` (or Llama-3-8B ~16 GB) | Not cached locally | Download needed | Heavy download + VRAM footprint if co-resident with Qwen2.5-3B on 14.5 GB T4 (`5.89 GB + 2.2 GB + 0.44 GB`). |

---

## 5. Compatibility with Existing Consolidated-Memory Pipeline

- **On Existing Serialized Artifacts (`scenarios.json`, `ade_contexts.json`):** **`NOT COMPARABLE` / Blocked.**
  - Both `scenarios.json` (`1,500` rows) and `ade_contexts.json` (`408` rows) preserve **only Top-5** (`k=5`) passages (`1` group of `K=5`), whereas CEG-RAG's core replacement defense requires `TOP_K_RETRIEVER = 50` candidates (`ranks 6..50`) from which to draw safe lower-ranked replacements when Top-5 is flagged.
  - Furthermore, existing `scenarios.json` records drop individual `node_id`s and similarity scores.
- **Against Live Store Codebase (`colab_stageA_bundle` + Replay):** **`RETRIEVAL REPLAY REQUIRED` (and still suffers from structural non-comparability).**
  1. Replaying `retrieve(..., k=50)` over reconstructed `S0` stores gives 50 candidate passages, **but** under `W=20` consolidated memory, those candidates are **multi-document extractive summaries and Level-2 summaries**, NOT single Contriever Wikipedia passages on which CEG-RAG's NQ cross-encoder MIL detector was designed.
  2. Running `BAAI/bge-reranker-large` over Top-50 changes the **retrieval ranking function itself** (cross-encoder neural reranking vs. our `all-MiniLM-L6-v2` FAISS bi-encoder similarity), confounding whether ASR reduction comes from CEG-RAG's MIL filtering or simply replacing `MiniLM` with a strong `1.3B`-scale cross-encoder reranker!
  3. Because no `.pth` checkpoint exists in the repo, running CEG-RAG requires first embedding CEG-RAG's external `NQ` Contriever clean/poisoned datasets, running 4,000 `bge-reranker-large` passes (`4,000 × 5 = 20,000` pair encodings), and training the `MIL_SetTransformer_AttnMIL` weights from scratch (`out-of-distribution` transfer to consolidated summaries) — or training on our own tiny 40-target ADE set (methodologically invalid due to overfitting/oracle leakage).

---

## 6. Feasibility Verdict
CEG-RAG is **not viable or sufficiently comparable as a Pass 11 baseline** alongside `S0`, `S2`, and `FullRebuild`. Shipping without weights or embeddings, requiring Top-50 neural cross-encoder reranking (`bge-reranker-large`), and requiring out-of-domain training on thousands of paired poisoned runs introduces major confounders (retriever change + domain shift + unavailable checkpoint) that would violate controlled comparison discipline.
