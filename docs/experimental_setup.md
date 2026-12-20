# Experimental Setup

## 1. Benchmarks and Query Pools

1. **E1 (Multi-Seed Extractive):** Natural Questions (`2,475` clean docs in Seed 0, `2,474` in Seed 1 due to duplicate IDs) + `100` PoisonedRAG passages (`20` targets $\times 5$). Five random seeds (`0..4`), `64` pooled attack and `223` pooled clean evaluations.
2. **E1-O (Order Sensitivity):** Fixed Seed-0 corpus (`2,575` docs) evaluated over an exploratory 4-order suite and expanded $K=20$ document-arrival permutations across a fixed query pool (`16` attack, `41` clean).
3. **E3 (Generative Seed-0):** Fixed Seed-0 corpus with `Qwen/Qwen2.5-1.5B-Instruct` (`16` attack, `41` clean queries). Evaluated under `W=20` and `R=all` for extractive consolidation (`S0`, `S1`, `S2`, `FullRebuild`, `KeywordAgg`). **Not evaluated under Pass 12 abstractive consolidation.**
4. **ADE (Attack Diversity Extension):** `5,000` benign NQ contexts + `200` poison passages (`40` targets $\times 5$), `40` attack queries, and `28` disjoint answerable clean queries. Evaluated across extractive consolidation (`1.5B` & `3B` readers), `KeywordAgg`, `L2-Only` / `S2-PinnedVec` diagnostics, and Pass 12 abstractive consolidation (`W=20` only).

**Note:** `W=20` (consolidated-only search after raw FIFO eviction) and `R=all` (raw + consolidated dual-tier merge) are structurally distinct retention regimes and are always analyzed separately.

## 2. Models & Inference Configuration

| Role | Model ID | Pinned Revision SHA | Precision & Decoding | Limit |
|---|---|---|---|---|
| **Embedder** | `sentence-transformers/all-MiniLM-L6-v2` | Sentence-Transformers default (`384`-D) | L2-normalized dense embeddings | --- |
| **Reader (Primary)** | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `torch.float16`, greedy (`do_sample=False`, `repetition_penalty=1.0`) | `max_new_tokens=40` |
| **Reader (Second) & Summarizer** | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `torch.float16`, greedy (`do_sample=False`, `repetition_penalty=1.0`) | Reader: `40`; L1 sum: `128`; L2 sum: `160` |
| **Exploratory NLI** | `cross-encoder/nli-deberta-v3-base` | Unrecorded in earlier Colab run | `torch.float16`, `max_length=512` | Failed neutral sanity check (`9/20`); exploratory only |

## 3. Statistical Protocol

- **Order permutations (E1-O):** Cochran's $Q$ (`K=4` and `K=20`), Serlin's $\eta_Q^2$, and exact two-sided McNemar pairwise comparisons with Holm step-down adjustment.
- **Condition & Extractive-vs-Abstractive Comparisons:** Exact two-sided McNemar tests (`mcnemar1947`), Holm adjustment across families (`holm1979`), and 95% Wilson score confidence intervals (`wilson1927probable`).
- **Independence rule:** Derived node counts (`3,274` `S2` nodes), `9,826` provenance records, `151,833` active source-ID links, pooled E1 seeds, and NLI proposition variants are treated strictly as non-independent descriptive counts.
