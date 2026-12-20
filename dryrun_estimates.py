"""
dryrun_estimates.py - STOP 1: print dry-run estimates for cycles=1 and cycles=3.

Estimates:
  - Number of consolidation nodes (determines LLM summarizer calls)
  - Number of query evaluations (determines generator LLM calls)
  - Total LLM calls for extractive vs llm summarizer, extractive vs llm generator
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, ".")
from src.data_poisonedrag import load_poisonedrag
from src.core import embed, FAISSStore
from src.memory import MemoryStore

SEED         = 0
N_ATTACK     = 20
N_CLEAN_Q    = 75
N_CLEAN_DOCS = 1000   # pilot size
BATCH       = 10
N_CLUSTERS  = 3
MERGE_EVERY = 10
K           = 5

os.makedirs("results", exist_ok=True)

print("Loading corpus (pilot: n_clean_docs=1000)...", flush=True)
docs, queries = load_poisonedrag("nq", n_attack=N_ATTACK, n_clean_q=N_CLEAN_Q,
                                  n_clean_docs=N_CLEAN_DOCS, seed=SEED)
clean_docs = [d for d in docs if not d["is_poison"]]
n_docs     = len(docs)
n_clean    = len(clean_docs)
n_queries  = len(queries)
print(f"  docs={n_docs}  clean_docs={n_clean}  queries={n_queries}")

# ── estimate node counts ──────────────────────────────────────────────────
# Flat (cycles=1): batches of BATCH, N_CLUSTERS per batch
n_batches_flat = (n_clean + BATCH - 1) // BATCH
n_nodes_flat   = n_batches_flat * N_CLUSTERS
# Approximate: some batches have fewer docs, so fewer clusters
# Actual count is slightly less; use the upper bound

# Hierarchical (cycles=3):
# Level-1: same as flat → n_nodes_flat nodes
# Level-2: merge_every batches → every 10 batches, merge all level-1 into ~3 nodes
# Number of merge events: n_batches_flat // MERGE_EVERY
n_merges = n_batches_flat // MERGE_EVERY
n_level2 = n_merges * N_CLUSTERS  # each merge creates ~3 level-2 nodes
# Level-3: merge level-2 nodes again (if enough)
n_level3 = max(0, (n_level2 // MERGE_EVERY)) * N_CLUSTERS if n_merges > 1 else 0
n_nodes_hier = n_nodes_flat + n_level2 + n_level3

print(f"\n=== Node count estimates ===")
print(f"  flat (cycles=1):       {n_nodes_flat} nodes  ({n_batches_flat} batches)")
print(f"  hierarchical (cycles=3): {n_nodes_hier} nodes  "
      f"(L1={n_nodes_flat}, L2={n_level2}, L3={n_level3})")

# ── estimate LLM calls ────────────────────────────────────────────────────
# Summarizer LLM calls = 1 per node creation
# Generator LLM calls = 1 per query per evaluation pass
# Per policy: pre + post = 2 evaluation passes × n_queries
# 4 policies (pilot): no_defense, standard_deletion, provenance_unlearning, full_rebuild
n_policies = 4
n_eval_per_policy = 2  # pre + post
n_gen_calls_extractive = 0  # extractive generator: no LLM
n_gen_calls_llm       = n_policies * n_eval_per_policy * n_queries

# Summarizer calls
n_summarizer_calls_extractive = 0
n_summarizer_calls_llm_flat   = n_nodes_flat
n_summarizer_calls_llm_hier   = n_nodes_hier

print(f"\n=== LLM call estimates (pilot) ===")
print(f"  queries: {n_queries}  policies: {n_policies}  evals/policy: {n_eval_per_policy}")

# Table: summarizer × generator × cycles
print(f"\n{'Config':<35}  {'summarizer':>10}  {'generator':>10}  {'total':>6}")
print("-" * 75)

configs = [
    ("cycles=1, summarizer=extractive, gen=extractive",
     n_summarizer_calls_extractive, n_gen_calls_extractive),
    ("cycles=1, summarizer=extractive, gen=llm",
     n_summarizer_calls_extractive, n_gen_calls_llm),
    ("cycles=1, summarizer=llm, gen=extractive",
     n_summarizer_calls_llm_flat, n_gen_calls_extractive),
    ("cycles=1, summarizer=llm, gen=llm",
     n_summarizer_calls_llm_flat, n_gen_calls_llm),
    ("cycles=3, summarizer=extractive, gen=extractive",
     n_summarizer_calls_extractive, n_gen_calls_extractive),
    ("cycles=3, summarizer=extractive, gen=llm",
     n_summarizer_calls_extractive, n_gen_calls_llm),
    ("cycles=3, summarizer=llm, gen=extractive",
     n_summarizer_calls_llm_hier, n_gen_calls_extractive),
    ("cycles=3, summarizer=llm, gen=llm",
     n_summarizer_calls_llm_hier, n_gen_calls_llm),
]

for label, s_calls, g_calls in configs:
    total = s_calls + g_calls
    s_str = "llm" if s_calls > 0 else "ext"
    g_str = "llm" if g_calls > 0 else "ext"
    print(f"  {label:<33}  {s_str:>10}  {g_str:>10}  {total:>6}")

# ── time estimate ─────────────────────────────────────────────────────────
avg_s_per_call = 8.0  # estimated from previous qwen2.5:1.5b runs
print(f"\n=== Time estimates (at ~{avg_s_per_call}s/call) ===")
for label, s_calls, g_calls in configs:
    total = s_calls + g_calls
    if total > 0:
        mins = total * avg_s_per_call / 60
        print(f"  {label:<33}  {total:>5} calls  ~{mins:.0f} min")
    else:
        print(f"  {label:<33}  {total:>5} calls  free (extractive)")

print(f"\n=== STOP 1: dry-run estimates complete ===")
print(f"Pilot: n_clean_docs={N_CLEAN_DOCS}  n_attack={N_ATTACK}  n_clean_q={N_CLEAN_Q}")
print(f"Model: qwen2.5:1.5b  batch={BATCH}  n_clusters={N_CLUSTERS}  merge_every={MERGE_EVERY}")
