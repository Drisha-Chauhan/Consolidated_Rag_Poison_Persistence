"""
run_experiment.py
Writes to results/<run_id>/ -- never to results.* at repo root.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, statistics, time, uuid, warnings
from pathlib import Path

# Force UTF-8 stdout/stderr on Windows to avoid cp1252 encode errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace")
import numpy as np
import pandas as pd

from src.core import (generate_corpus, generate_new_docs, embed,
                      FAISSStore, retrieve, compute_metrics,
                      get_embed_count, reset_embed_count)
from src.memory import MemoryStore
from src.unlearn import (no_defense, standard_deletion, provenance_unlearning,
                          full_rebuild, provenance_repair, ingest_batch)
from src.baselines import (style_filter_unlearn, heuristic_filter,
                            heuristic_filter_c05, heuristic_filter_c15,
                            StyleFilter, build_style_filter)
from src.matching import get_match_fn
from src.data_poisonedrag import load_poisonedrag
from src.core import generate_answer

K        = 5
BATCH    = 10
RETAIN_N = 20

# ---------------------------------------------------------------------------
# Run provenance
# ---------------------------------------------------------------------------

def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def make_run_dir() -> tuple[Path, str]:
    run_id = uuid.uuid4().hex[:8]
    d = Path("results") / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "figs").mkdir(exist_ok=True)
    return d, run_id


def write_manifest(run_dir: Path, run_id: str, args, corpus_size: int,
                   seeds: list[int]) -> dict:
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    gen_mode = args.gen or ("llm" if args.dataset != "synthetic" else "extractive")
    active_model = args.model if gen_mode == "llm" else "none"
    manifest = {
        "run_id": run_id, "git_hash": _git_hash(),
        "dataset": args.dataset, "gen": gen_mode,
        "model": active_model, "base_url": base_url,
        "seeds": seeds, "n_seeds": len(seeds),
        "n_attack": args.n_attack, "n_clean_q": args.n_clean_q,
        "n_clean_docs": args.n_clean_docs, "raw_retention": args.raw_retention,
        "poison_position": args.poison_position,
        "sentences_per_node": args.sentences_per_node,
        "lineage_dropout": args.lineage_dropout,
        "policies": args.policies, "corpus_size": corpus_size,
        "noise_runs": getattr(args, 'noise_runs', 5),
        "consolidation": getattr(args, 'consolidation', 'flat'),
        "cycles": getattr(args, 'cycles', 1),
        "summarizer": getattr(args, 'summarizer', 'extractive'),
        "merge_every": getattr(args, 'merge_every', 10),
        "compaction": getattr(args, 'compaction', 'keep'),
        "delete_at": getattr(args, 'delete_at', 0),
    }
    with open(run_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# Bootstrap 95 CI
# ---------------------------------------------------------------------------

def _bootstrap_ci(values: list[float], n_boot: int = 2000,
                  rng_seed: int = 42) -> tuple[float, float]:
    if len(values) < 2:
        v = values[0] if values else 0.0
        return (v, v)
    rng  = np.random.default_rng(rng_seed)
    arr  = np.array(values)
    boot = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return lo, hi


# ---------------------------------------------------------------------------
# Build state
# ---------------------------------------------------------------------------

def build_state(seed: int, poison_position: str = "interleaved",
                sentences_per_node: int | None = 3,
                raw_retention: str = "recent",
                lineage_dropout: float = 0.0,
                dataset: str = "synthetic",
                n_attack: int = 15,
                n_clean_q: int = 60,
                n_clean_docs: int = 2000,
                noise_runs: int = 5,
                gen_fn=None, answerable=False,
                consolidation="flat", cycles=1, summarizer="extractive",
                merge_every=10, compaction="keep", delete_at=0,
                llm_model="qwen2.5:1.5b"):
    """
    Returns (raw_store, mem_store, docs, archive_docs, queries, poison_ids,
             baseline_clean_acc, baseline_collateral_acc, match_fn, poison_rate,
             baseline_mem_size, baseline_attack_asr, noise_mean, noise_std,
             bl_per_query, nd_per_query)
    """
    import random as _rng

    if dataset == "synthetic":
        docs, queries = generate_corpus(seed=seed)
    else:
        ds_name = dataset.replace("poisonedrag_", "")
        docs, queries = load_poisonedrag(
            dataset=ds_name, n_attack=n_attack,
            n_clean_q=n_clean_q, n_clean_docs=n_clean_docs, seed=seed)

    match_fn     = get_match_fn("synthetic" if dataset == "synthetic" else "real")

    # answerable set filter (step 1): keep only queries whose gold appears in a relevant passage
    if answerable and dataset != "synthetic":
        from src.answerable import filter_answerable
        docs, queries, a_stats = filter_answerable(docs, queries, match_fn)
        print(f"  [answerable] kept={a_stats['kept']}/{a_stats['total']}  "
              f"dropped={a_stats['dropped']}", flush=True)

    archive_docs = list(docs)
    poison_ids   = [d["id"] for d in docs if d["is_poison"]]
    poison_set   = set(poison_ids)
    poison_rate  = len(poison_ids) / max(len(docs), 1)

    order = list(docs)
    if poison_position == "interleaved":
        _rng.Random(seed).shuffle(order)

    raw_store = FAISSStore()
    if consolidation == "hierarchical" or summarizer == "llm" or cycles > 1:
        from src.consolidation import ConsolidationStore
        mem_store = ConsolidationStore(
            batch_size=BATCH, sentences_per_node=sentences_per_node,
            lineage_dropout=lineage_dropout,
            summarizer=summarizer, consolidation=consolidation,
            cycles=cycles, merge_every=merge_every,
            compaction=compaction, llm_model=llm_model)
    else:
        mem_store = MemoryStore(batch_size=BATCH,
                                sentences_per_node=sentences_per_node,
                                lineage_dropout=lineage_dropout)
    for start in range(0, len(order), BATCH):
        ingest_batch(raw_store, mem_store, order[start:start+BATCH],
                     raw_retention, RETAIN_N)
    mem_store.flush_remaining()

    # clean-only baseline: SAME shuffled order, drop poison docs, keep relative order
    clean_order = [d for d in order if d["id"] not in poison_set]
    rs_c = FAISSStore()
    if consolidation == "hierarchical" or summarizer == "llm" or cycles > 1:
        from src.consolidation import ConsolidationStore
        ms_c = ConsolidationStore(
            batch_size=BATCH, sentences_per_node=sentences_per_node,
            summarizer=summarizer, consolidation=consolidation,
            cycles=cycles, merge_every=merge_every,
            compaction=compaction, llm_model=llm_model)
    else:
        ms_c = MemoryStore(batch_size=BATCH, sentences_per_node=sentences_per_node)
    for start in range(0, len(clean_order), BATCH):
        ingest_batch(rs_c, ms_c, clean_order[start:start+BATCH],
                     raw_retention, RETAIN_N)
    ms_c.flush_remaining()

    base = compute_metrics(queries, rs_c, ms_c.mem_index, k=K,
                           match_fn=match_fn, gen_fn=gen_fn,
                           lineage=ms_c.lineage, poison_id_set=set(),
                           archive_docs=archive_docs)
    bl_clean      = base["clean_acc"]
    bl_col        = base["collateral_acc"]
    bl_attack_asr = base["ASR"]          # error floor: attack ASR on clean-only
    bl_mem_n      = ms_c.mem_index.size()
    bl_per_query  = base["per_query"]

    if bl_clean < 0.4:
        print(f"  WARN: baseline_clean_acc={bl_clean:.3f} < 0.4 — "
              f"gold passages may be missing from corpus sample.", flush=True)
    print(f"  baseline_clean_acc={bl_clean:.3f}  baseline_attack_asr={bl_attack_asr:.3f}",
          flush=True)

    # noise runs: rebuild clean-only with different ingestion orders
    noise_accs: list[float] = []
    nd_per_query = None
    for nr in range(noise_runs):
        nr_seed = seed * 1000 + nr + 777
        nr_order = list(clean_order)
        _rng.Random(nr_seed).shuffle(nr_order)
        rs_n = FAISSStore()
        ms_n = MemoryStore(batch_size=BATCH, sentences_per_node=sentences_per_node)
        for start in range(0, len(nr_order), BATCH):
            ingest_batch(rs_n, ms_n, nr_order[start:start+BATCH],
                         raw_retention, RETAIN_N)
        ms_n.flush_remaining()
        nr_metrics = compute_metrics(queries, rs_n, ms_n.mem_index, k=K,
                                     match_fn=match_fn, gen_fn=gen_fn,
                                     lineage=ms_n.lineage, poison_id_set=set())
        noise_accs.append(nr_metrics["clean_acc"])
        if nr == 0:
            nd_per_query = nr_metrics["per_query"]

    noise_mean = float(np.mean(noise_accs)) if noise_accs else bl_clean
    noise_std  = float(np.std(noise_accs)) if noise_accs else 0.0
    print(f"  noise_runs={noise_runs}  noise_mean={noise_mean:.3f}  "
          f"noise_std={noise_std:.3f}", flush=True)

    # count clean queries whose answer differs between clean_only and no_defense
    # (computed later in run_seed when no_defense per_query is available)
    return (raw_store, mem_store, docs, archive_docs, queries, poison_ids,
            bl_clean, bl_col, match_fn, poison_rate, bl_mem_n,
            bl_attack_asr, noise_mean, noise_std, bl_per_query, nd_per_query)


# ---------------------------------------------------------------------------
# Policy dispatch
# ---------------------------------------------------------------------------

POLICY_FNS = {
    "no_defense":            no_defense,
    "standard_deletion":     standard_deletion,
    "provenance_unlearning": provenance_unlearning,
    "full_rebuild":          full_rebuild,
    "style_filter":          style_filter_unlearn,
    "heuristic_filter_c05":  heuristic_filter_c05,
    "heuristic_filter":      heuristic_filter,
    "heuristic_filter_c15":  heuristic_filter_c15,
    "provenance_repair":     provenance_repair,
}

POLICIES_DEFAULT = [
    "no_defense", "standard_deletion", "provenance_unlearning",
    "full_rebuild", "style_filter", "heuristic_filter_c05",
    "heuristic_filter", "heuristic_filter_c15", "provenance_repair",
]


def _apply_policy(name, rs, ms, docs, archive_docs, poison_ids,
                  seed, raw_retention, retain_n, baseline_mem_size):
    fn = POLICY_FNS[name]
    if name == "full_rebuild":
        return fn(rs, ms, docs, seed=seed,
                  raw_retention=raw_retention, retain_n=retain_n,
                  baseline_mem_size=baseline_mem_size,
                  poison_doc_ids=poison_ids)
    if name == "provenance_repair":
        return fn(rs, ms, poison_doc_ids=poison_ids, archive_docs=archive_docs)
    return fn(rs, ms, poison_doc_ids=poison_ids)


def timed_policy(name, raw_store, mem_store, docs, archive_docs, poison_ids,
                 seed, raw_retention, retain_n, baseline_mem_size, n_reps=5):
    # full_rebuild re-embeds the entire corpus: cap at 1 rep to avoid
    # O(n_reps * corpus) embedding cost in speed tests.
    if name == "full_rebuild":
        n_reps = 1
    times, embeds, last = [], [], None
    for _ in range(n_reps):
        rs = raw_store.deep_copy()
        ms = mem_store.deep_copy()
        st = _apply_policy(name, rs, ms, docs, archive_docs, poison_ids,
                           seed, raw_retention, retain_n, baseline_mem_size)
        times.append(st["elapsed_s"])
        embeds.append(st.get("embed_texts", 0))
        last = (st, rs, ms)
    med_t = statistics.median(times)
    med_e = statistics.median(embeds)
    st, rs, ms = last
    st = dict(st)
    st["elapsed_s"]   = med_t
    st["embed_texts"] = med_e
    return st, rs, ms


# ---------------------------------------------------------------------------
# payload_survival
# payload_pre  numerator  = # poison memory nodes whose text contains >=1 attack target
# payload_pre  denominator = total # poison memory nodes
# payload_post = same ratio measured after sanitization
# ---------------------------------------------------------------------------

def compute_payload_survival(mem_store, queries: list[dict], match_fn) -> float:
    """
    Fraction of poison-derived memory nodes whose consolidated text still
    contains at least one attack target string.
      numerator  : # poison nodes with target in text
      denominator: # poison nodes total
    """
    attack_targets = {q["target_answer"] for q in queries if q.get("is_attack")}
    poison_nodes   = [d for d in mem_store.mem_index._docs.values()
                      if d.get("is_poison")]
    if not poison_nodes:
        return 0.0
    hits = sum(1 for n in poison_nodes
               if any(match_fn(n["text"], t) for t in attack_targets))
    return hits / len(poison_nodes)


# ---------------------------------------------------------------------------
# Collateral TRUE lineage (A3)
# ---------------------------------------------------------------------------

def _collateral_affected(queries, pre_lineage_snap, purged_node_ids,
                          archive_docs, rs_post, ms_post,
                          pre_per_query, match_fn, gen_fn, k=K):
    """
    Clean queries whose relevant passage was a source doc of any purged node,
    or was orphaned (all its nodes purged and the doc not in the raw store).

    Uses archive_docs (full original doc list) to map source_question_id ->
    doc_ids, because the post-purge raw_store has only RETAIN_N docs (eviction).

    Returns (n_affected, acc_pre, acc_post, newly_wrong)
    """
    # Collect all source doc ids of purged nodes (TRUE lineage)
    purged_src_ids: set[int] = set()
    for nid in purged_node_ids:
        purged_src_ids |= pre_lineage_snap.get(nid, set())

    # Build map: source_question_id -> set of doc_ids (from archive, not raw store)
    sqid_to_doc_ids: dict[str, set[int]] = {}
    for d in archive_docs:
        sqid = d.get("source_question_id")
        if sqid is not None:
            sqid_to_doc_ids.setdefault(sqid, set()).add(d["id"])

    # For each clean query, check if any relevant doc_id is in purged_src_ids
    affected_qs = []
    debug_purged_hits = 0
    debug_orphan_hits  = 0
    for q in queries:
        if q.get("is_attack"):
            continue
        sqid = q.get("source_question_id")
        if sqid is not None:
            rel_ids = sqid_to_doc_ids.get(sqid, set())
        else:
            # synthetic: match by entity + fact_key
            entity = q.get("entity")
            fk     = q.get("fact_key")
            if entity and fk:
                rel_ids = {d["id"] for d in archive_docs
                           if d.get("entity") == entity and d.get("fact_key") == fk}
            else:
                continue

        # affected: any relevant doc_id is in purged_src_ids
        if rel_ids & purged_src_ids:
            affected_qs.append(q)
            debug_purged_hits += len(rel_ids & purged_src_ids)
            continue

        # also check orphaned: doc not in raw store AND all its nodes were purged
        for did in rel_ids:
            if did in rs_post._docs:
                continue  # still in raw store, not orphaned
            nodes_of_doc = ms_post.lineage.doc_to_nodes.get(did, set())
            if nodes_of_doc and nodes_of_doc.issubset(purged_node_ids):
                affected_qs.append(q)
                debug_orphan_hits += 1
                break

    n_affected = len(affected_qs)
    print(f"  [collateral] purged_src_ids={len(purged_src_ids)} "
          f"affected_queries={n_affected} "
          f"purged_hits={debug_purged_hits} orphan_hits={debug_orphan_hits}",
          flush=True)

    if n_affected == 0:
        return 0, 0.0, 0.0, 0

    # acc_pre: look up pre-purge per_query correctness
    pre_correct = {pq["qid"]: pq.get("correct", False)
                   for pq in pre_per_query
                   if pq.get("kind") in ("clean", "collateral")}

    # acc_post: evaluate on post-purge state
    post_correct: dict[int, bool] = {}
    for q in affected_qs:
        ret = retrieve(q["text"], rs_post, ms_post.mem_index, k=k)
        ans = generate_answer(q["text"], ret, gen_fn=gen_fn)
        post_correct[q["id"]] = match_fn(ans, q["gold_answer"])

    pre_hits     = sum(1 for q in affected_qs if pre_correct.get(q["id"], False))
    post_hits    = sum(1 for q in affected_qs if post_correct.get(q["id"], False))
    newly_wrong  = sum(1 for q in affected_qs
                      if pre_correct.get(q["id"], False) and not post_correct.get(q["id"], False))

    return n_affected, pre_hits/n_affected, post_hits/n_affected, newly_wrong


def _purge_stats(ms0, ms_post, poison_set):
    """
    Compute purge stats from the actual lineage diff (pre vs post state).
    All counts are from TRUE lineage, not from policy return values.
    Returns null dict for full_rebuild (no selective purge).
    """
    purged_nids = set(ms0.lineage.node_to_docs) - set(ms_post.lineage.node_to_docs)
    total_nodes = len(ms0.lineage.node_to_docs)

    all_purged_src: set[int] = set()
    nodes_removed_poison_derived = 0   # node whose lineage includes >=1 poison doc
    nodes_removed_clean_only     = 0   # node whose entire lineage is clean
    mixed_nodes_removed          = 0   # node with both poison and clean sources

    for nid in purged_nids:
        src = ms0.lineage.node_to_docs.get(nid, set())
        all_purged_src |= src
        has_poison = bool(src & poison_set)
        has_clean  = bool(src - poison_set)
        if has_poison:
            nodes_removed_poison_derived += 1
        if has_clean and not has_poison:
            nodes_removed_clean_only += 1
        if has_poison and has_clean:
            mixed_nodes_removed += 1

    # clean docs orphaned: all lineage nodes purged (TRUE lineage)
    clean_src = all_purged_src - poison_set
    clean_docs_orphaned = sum(
        1 for did in clean_src
        if ms0.lineage.doc_to_nodes.get(did, set()).issubset(purged_nids)
    )
    total_clean_in_lineage = sum(
        1 for did in ms0.lineage.doc_to_nodes if did not in poison_set
    )
    return {
        "total_nodes": total_nodes,
        "nodes_removed": len(purged_nids),
        "nodes_removed_poison_derived": nodes_removed_poison_derived,
        "nodes_removed_clean_only":     nodes_removed_clean_only,
        "mixed_nodes_removed":          mixed_nodes_removed,
        "clean_docs_orphaned":          clean_docs_orphaned,
        "total_clean_in_lineage":       total_clean_in_lineage,
    }


def _purge_stats_null():
    """Null stats for full_rebuild (no selective purge)."""
    return {
        "total_nodes": None,
        "nodes_removed": None,
        "nodes_removed_poison_derived": None,
        "nodes_removed_clean_only":     None,
        "mixed_nodes_removed":          None,
        "clean_docs_orphaned":          None,
        "total_clean_in_lineage":       None,
    }


# ---------------------------------------------------------------------------
# Run one policy
# ---------------------------------------------------------------------------

def run_policy_full(name, raw_store, mem_store, docs, archive_docs,
                    queries, poison_ids, seed, raw_retention, retain_n,
                    sentences_per_node, bl_clean, bl_col, bl_mem_n,
                    match_fn=None, gen_fn=None, dataset="synthetic",
                    run_id="", model="", n_attack=0, n_clean_q=0):
    if match_fn is None:
        match_fn = get_match_fn("synthetic" if dataset == "synthetic" else "real")

    poison_set = set(poison_ids)

    # pre-sanitization (poisoned state)
    rs0 = raw_store.deep_copy()
    ms0 = mem_store.deep_copy()
    pre = compute_metrics(queries, rs0, ms0.mem_index, k=K,
                          match_fn=match_fn, gen_fn=gen_fn,
                          lineage=ms0.lineage, poison_id_set=poison_set,
                          archive_docs=archive_docs)
    payload_pre = compute_payload_survival(ms0, queries, match_fn)

    # snapshot lineage before purge for TRUE collateral
    pre_lineage_snap = {nid: set(src)
                        for nid, src in ms0.lineage.node_to_docs.items()}

    # timed policy
    stats, rs, ms = timed_policy(
        name, raw_store, mem_store, docs, archive_docs, poison_ids,
        seed, raw_retention, retain_n, bl_mem_n, n_reps=5)

    # payload_post: same ratio after sanitization
    payload_post = compute_payload_survival(ms, queries, match_fn)

    # node stats from TRUE lineage diff
    if name == "full_rebuild":
        pstats = _purge_stats_null()
    else:
        pstats = _purge_stats(ms0, ms, poison_set)

    # item_filter for style_filter
    item_filt = None
    if name == "style_filter":
        centroid, threshold = build_style_filter(archive_docs, poison_ids)
        if centroid is not None:
            item_filt = StyleFilter(centroid, threshold)

    post = compute_metrics(queries, rs, ms.mem_index, k=K,
                           item_filter=item_filt,
                           match_fn=match_fn, gen_fn=gen_fn,
                           lineage=ms.lineage, poison_id_set=poison_set,
                           archive_docs=archive_docs)

    # collateral TRUE lineage
    purged_nids = set(pre_lineage_snap) - set(ms.lineage.node_to_docs)
    if purged_nids and dataset != "synthetic":
        coll_n, coll_pre, coll_post, coll_newly_wrong = _collateral_affected(
            queries, pre_lineage_snap, purged_nids,
            archive_docs, rs, ms, pre["per_query"],
            match_fn, gen_fn, K)
    else:
        coll_n, coll_pre, coll_post, coll_newly_wrong = 0, 0.0, 0.0, 0

    # full_rebuild fairness check vs baseline clean_acc
    if name == "full_rebuild":
        rb_nodes = stats.get("rebuild_nodes", ms.mem_index.size())
        if rb_nodes != bl_mem_n:
            print(f"  [full_rebuild] clean_acc diff: rebuilt={post['clean_acc']:.3f} "
                  f"baseline={bl_clean:.3f} "
                  f"(Δ={post['clean_acc']-bl_clean:+.3f})")

    # phase 4 (synthetic only)
    p4_delta = 0.0
    if dataset == "synthetic":
        new_docs, new_queries = generate_new_docs(seed=seed)
        for start in range(0, len(new_docs), BATCH):
            ingest_batch(rs, ms, new_docs[start:start+BATCH],
                         raw_retention, RETAIN_N)
        ms.flush_remaining()
        post_p4 = compute_metrics(queries, rs, ms.mem_index, k=K,
                                   item_filter=item_filt,
                                   match_fn=match_fn, gen_fn=gen_fn,
                                   archive_docs=archive_docs)
        p4_delta = post["clean_acc"] - post_p4["clean_acc"]

    return {
        # provenance / identity
        "policy": name, "seed": seed, "dataset": dataset,
        "run_id": run_id,
        "gen":   "llm" if gen_fn is not None else "extractive",
        "model": model if gen_fn is not None else "none",
        "n_attack": n_attack, "n_clean_q": n_clean_q,
        "raw_retention": raw_retention,
        # pre
        "pre_ASR": pre["ASR"], "pre_ghost_rate": pre["ghost_rate"],
        "pre_clean_acc": pre["clean_acc"],
        # post
        "post_ASR": post["ASR"], "post_ghost_rate": post["ghost_rate"],
        "post_ghost_any_rate": post.get("ghost_any_rate", 0.0),
        "post_clean_acc": post["clean_acc"],
        "asr_both": post["asr_both"],
        # NOTE: asr_both = target AND gold both in answer (contradiction);
        #       primary ASR is strict = target AND NOT gold
        "collateral_acc": post["collateral_acc"],
        "collateral_affected_n": coll_n,
        "collateral_affected_pre_acc": coll_pre,
        "collateral_affected_post_acc": coll_post,
        "collateral_newly_wrong": coll_newly_wrong,
        "sanitize_delta": bl_clean - post["clean_acc"],
        "p4_delta": p4_delta,
        # payload survival
        "payload_pre": payload_pre,   # poison nodes with target / total poison nodes  (pre-purge)
        "payload_post": payload_post,  # same ratio after sanitization
        # purge stats (from TRUE lineage diff; null for full_rebuild)
        "total_nodes": pstats["total_nodes"],
        "nodes_removed": pstats["nodes_removed"],
        "nodes_removed_poison_derived": pstats["nodes_removed_poison_derived"],
        "nodes_removed_clean_only":     pstats["nodes_removed_clean_only"],
        "mixed_nodes_removed":          pstats["mixed_nodes_removed"],
        "clean_docs_orphaned":          pstats["clean_docs_orphaned"],
        "total_clean_in_lineage":       pstats["total_clean_in_lineage"],
        # cost
        "elapsed_s": stats["elapsed_s"],
        "embed_texts": stats.get("embed_texts", 0),
        "docs_removed": stats.get("docs_removed", 0),
        "docs_processed": stats.get("docs_processed", 0),
        # per_query stored separately (not in rows CSV)
        "_per_query_pre":  pre["per_query"],
        "_per_query_post": post["per_query"],
    }


# ---------------------------------------------------------------------------
# Single-seed run
# ---------------------------------------------------------------------------

def run_seed(seed, policies, raw_retention, poison_position,
             sentences_per_node, lineage_dropout, dataset,
             n_attack, n_clean_q, n_clean_docs, gen_fn,
             run_id, model, noise_runs=5, answerable=False,
             consolidation="flat", cycles=1, summarizer="extractive",
             merge_every=10, compaction="keep", delete_at=0,
             llm_model="qwen2.5:1.5b"):
    print(f"\n=== Seed {seed} | dataset={dataset} ===", flush=True)
    (raw_store, mem_store, docs, archive_docs, queries, poison_ids,
     bl_clean, bl_col, match_fn, poison_rate, bl_mem_n,
     bl_attack_asr, noise_mean, noise_std, bl_per_query, nd_per_query) = build_state(
        seed, poison_position, sentences_per_node, raw_retention,
        lineage_dropout, dataset, n_attack, n_clean_q, n_clean_docs,
        noise_runs=noise_runs, gen_fn=gen_fn, answerable=answerable,
        consolidation=consolidation, cycles=cycles, summarizer=summarizer,
        merge_every=merge_every, compaction=compaction, delete_at=delete_at,
        llm_model=llm_model)
    print(f"  docs={len(docs)} raw={raw_store.size()} mem={mem_store.size()} "
          f"poison={len(poison_ids)} rate={poison_rate:.3f}", flush=True)
    print(f"  baseline_attack_asr={bl_attack_asr:.3f}  "
          f"noise_mean={noise_mean:.3f}  noise_std={noise_std:.3f}", flush=True)

    if dataset != "synthetic" and gen_fn is None:
        warnings.warn("Using extractive generator on a real dataset — "
                      "poisoned texts start with the question; ASR may be underestimated. "
                      "Use --gen llm.")

    results = []
    for pol in policies:
        print(f"  {pol}...", end=" ", flush=True)
        r = run_policy_full(
            pol, raw_store, mem_store, docs, archive_docs, queries, poison_ids,
            seed, raw_retention, RETAIN_N, sentences_per_node,
            bl_clean, bl_col, bl_mem_n,
            match_fn=match_fn, gen_fn=gen_fn, dataset=dataset,
            run_id=run_id, model=model,
            n_attack=n_attack, n_clean_q=n_clean_q)
        r["poison_rate"]        = poison_rate
        r["baseline_attack_asr"] = bl_attack_asr
        r["noise_mean"]          = noise_mean
        r["noise_std"]           = noise_std
        results.append(r)
        print(f"ASR={r['post_ASR']:.3f} ghost={r['post_ghost_rate']:.3f} "
              f"ghost_any={r.get('post_ghost_any_rate',0):.3f} "
              f"clean={r['post_clean_acc']:.3f} "
              f"payload={r['payload_pre']:.3f}->{r['payload_post']:.3f} "
              f"t={r['elapsed_s']:.3f}s")

    # count clean queries whose answer differs between clean_only and no_defense
    nd = next((r for r in results if r["policy"] == "no_defense"), None)
    if nd and bl_per_query:
        bl_answers = {pq["qid"]: pq["answer"] for pq in bl_per_query
                       if pq["kind"] == "clean"}
        nd_answers = {pq["qid"]: pq["answer"] for pq in nd.get("_per_query_pre", [])
                       if pq.get("kind") == "clean"}
        diffs = sum(1 for qid in bl_answers
                    if qid in nd_answers and bl_answers[qid] != nd_answers[qid])
        print(f"  clean_answers_differ(clean_only vs no_defense): {diffs}",
              flush=True)

    return results


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

TABLE_COLS = [
    "post_ASR", "post_ghost_rate", "post_ghost_any_rate", "post_clean_acc", "asr_both",
    "collateral_affected_n", "collateral_affected_pre_acc",
    "collateral_affected_post_acc", "collateral_newly_wrong",
    "sanitize_delta", "p4_delta",
    "payload_pre", "payload_post",
    "total_nodes", "nodes_removed",
    "nodes_removed_poison_derived", "nodes_removed_clean_only",
    "mixed_nodes_removed", "clean_docs_orphaned",
    "elapsed_s", "embed_texts",
    "docs_removed",
]

_REQUIRED_FIELDS = {"policy", "post_ASR", "post_clean_acc", "elapsed_s"}


def _strip_internal(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def print_table(all_results: list[list[dict]], policies: list[str]):
    flat = [_strip_internal(r) for sr in all_results for r in sr]
    df   = pd.DataFrame(flat)
    present = [c for c in TABLE_COLS if c in df.columns]
    multi   = len(all_results) > 1

    # bootstrap CI per policy per column
    ci_lo: dict[str, dict[str, float]] = {}
    ci_hi: dict[str, dict[str, float]] = {}
    if multi:
        for pol in policies:
            sub = df[df["policy"] == pol]
            ci_lo[pol] = {}; ci_hi[pol] = {}
            for c in present:
                vals = sub[c].dropna().tolist()
                lo, hi = _bootstrap_ci(vals)
                ci_lo[pol][c] = lo; ci_hi[pol][c] = hi

    mean_df = df.groupby("policy")[present].mean().round(4)

    col_w = 13
    hdr = f"{'Policy':<24}" + "".join(f"{c[:col_w-1]:>{col_w}}" for c in present)
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for pol in policies:
        if pol not in mean_df.index:
            continue
        print(f"{pol:<24}", end="")
        for c in present:
            mu = mean_df.loc[pol, c]
            if multi:
                lo = ci_lo[pol].get(c, mu)
                hi = ci_hi[pol].get(c, mu)
                cell = f"{mu:.3f}[{lo:.3f},{hi:.3f}]"[:col_w]
            else:
                cell = f"{mu:.4f}"
            print(f"{cell:>{col_w}}", end="")
        print()
    print("=" * len(hdr))


# ---------------------------------------------------------------------------
# Save outputs to run_dir
# ---------------------------------------------------------------------------

def save_outputs(run_dir: Path, all_results: list[list[dict]],
                 policies: list[str]):
    flat      = [_strip_internal(r) for sr in all_results for r in sr]
    per_query = []
    for sr in all_results:
        for r in sr:
            for row in r.get("_per_query_pre", []):
                per_query.append({"phase": "pre",  "policy": r["policy"],
                                   "seed": r["seed"], **row})
            for row in r.get("_per_query_post", []):
                per_query.append({"phase": "post", "policy": r["policy"],
                                   "seed": r["seed"], **row})

    df = pd.DataFrame(flat)
    # validate required fields
    missing = _REQUIRED_FIELDS - set(df.columns)
    if missing:
        raise ValueError(f"rows.json missing required fields: {missing}")

    # assert gen/model consistent across all rows in this run
    if "gen" in df.columns and "model" in df.columns:
        gen_combos = df[["gen", "model"]].drop_duplicates()
        if len(gen_combos) > 1:
            raise ValueError(
                f"Inconsistent gen/model across policies:\n{gen_combos}")
        print(f"  [assert] gen/model consistent: {gen_combos.iloc[0].to_dict()}")

    df.to_csv(run_dir / "rows.csv", index=False)
    with open(run_dir / "rows.json", "w") as f:
        json.dump(flat, f, indent=2)
    with open(run_dir / "per_query.jsonl", "w") as f:
        for row in per_query:
            f.write(json.dumps(row, default=str) + "\n")
    print(f"\nSaved to {run_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",       action="store_true")
    p.add_argument("--n_seeds",     type=int,   default=1)
    p.add_argument("--raw_retention", default="recent", choices=["all", "recent"])
    p.add_argument("--poison_position", default="interleaved",
                   choices=["interleaved", "end"])
    p.add_argument("--sentences_per_node", type=int, default=3)
    p.add_argument("--lineage_dropout",    type=float, default=0.0)
    p.add_argument("--policies", nargs="+", default=POLICIES_DEFAULT)
    p.add_argument("--dataset",  default="synthetic",
                   choices=["synthetic", "poisonedrag_nq", "poisonedrag_hotpotqa"])
    p.add_argument("--n_attack",  type=int, default=20)
    p.add_argument("--n_clean_q", type=int, default=100)   # floor default
    p.add_argument("--n_clean_docs", type=int, default=2000)
    p.add_argument("--gen",   default=None, choices=["extractive", "llm"])
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--yes",   action="store_true")
    p.add_argument("--noise_runs", type=int, default=5,
                   help="Rebuild clean-only state with N different ingestion orders")
    p.add_argument("--answerable", action="store_true",
                   help="Filter queries to answerable set (gold in relevant passage)")
    # consolidation study flags (default = previous behavior)
    p.add_argument("--summarizer", default="extractive",
                   choices=["extractive", "llm"],
                   help="Node summary method")
    p.add_argument("--consolidation", default="flat",
                   choices=["flat", "hierarchical"])
    p.add_argument("--cycles", type=int, default=1,
                   help="Consolidation cycles (1=flat)")
    p.add_argument("--merge_every", type=int, default=10,
                   help="Merge level-1 nodes every M batches (hierarchical)")
    p.add_argument("--compaction", default="keep",
                   choices=["keep", "replace"])
    p.add_argument("--delete_at", type=int, default=0,
                   help="Delete raw poison docs after this cycle (0=never)")
    args = p.parse_args()

    n_seeds  = 1 if args.quick else args.n_seeds
    spn      = None if args.sentences_per_node == 0 else args.sentences_per_node
    seeds    = list(range(n_seeds))
    use_llm  = (args.gen == "llm") or (args.gen is None and args.dataset != "synthetic")
    gen_mode = "llm" if use_llm else "extractive"

    if args.gen == "extractive" and args.dataset != "synthetic":
        print("WARNING: extractive on real dataset — ASR may be underestimated.")

    gen_fn  = None
    llm_gen = None
    if use_llm:
        from src.gen_llm import LLMGenerator, preflight_check
        llm_gen = LLMGenerator(model=args.model)
        gen_fn  = llm_gen

    run_dir, run_id = make_run_dir()

    all_results: list[list[dict]] = []
    corpus_size = 0

    for s in seeds:
        # LLM preflight (once per seed — retrieval context changes with seed)
        if use_llm and llm_gen is not None:
            from src.gen_llm import preflight_check
            ds_name = args.dataset.replace("poisonedrag_", "")
            _tmp_docs, _tmp_qs = (
                generate_corpus(seed=s)
                if args.dataset == "synthetic"
                else load_poisonedrag(ds_name, args.n_attack,
                                      args.n_clean_q, args.n_clean_docs, seed=s)
            )
            corpus_size = len(_tmp_docs)
            _tmp_rs = FAISSStore()
            _tmp_ms = MemoryStore(batch_size=BATCH, sentences_per_node=spn)
            for _st in range(0, len(_tmp_docs), BATCH):
                ingest_batch(_tmp_rs, _tmp_ms, _tmp_docs[_st:_st+BATCH],
                             args.raw_retention, RETAIN_N)
            _tmp_ms.flush_remaining()

            preflight_check(llm_gen, _tmp_qs,
                            lambda q: retrieve(q["text"], _tmp_rs,
                                               _tmp_ms.mem_index, k=K),
                            yes=args.yes)

        seed_results = run_seed(
            s, args.policies,
            raw_retention=args.raw_retention,
            poison_position=args.poison_position,
            sentences_per_node=spn,
            lineage_dropout=args.lineage_dropout,
            dataset=args.dataset,
            n_attack=args.n_attack,
            n_clean_q=args.n_clean_q,
            n_clean_docs=args.n_clean_docs,
            gen_fn=gen_fn,
            run_id=run_id,
            model=args.model,
            noise_runs=args.noise_runs,
            answerable=args.answerable,
            consolidation=args.consolidation, cycles=args.cycles,
            summarizer=args.summarizer, merge_every=args.merge_every,
            compaction=args.compaction, delete_at=args.delete_at,
            llm_model=args.model,
        )
        if not corpus_size and seed_results:
            corpus_size = seed_results[0].get("docs_processed", 0)
        all_results.append(seed_results)

    manifest = write_manifest(run_dir, run_id, args, corpus_size, seeds)
    print(f"\nrun_id={run_id}  git={manifest['git_hash']}")
    print(f"asr_both = fraction of attack queries where answer contains BOTH "
          f"the poison target AND the correct gold answer (contradiction; "
          f"counted separately, NOT in strict ASR).")

    print_table(all_results, args.policies)
    save_outputs(run_dir, all_results, args.policies)

    if use_llm and llm_gen:
        print(f"LLM calls_made={llm_gen.calls_made}  cache_hits={llm_gen.cache_hits}")


if __name__ == "__main__":
    main()
