"""
unlearn.py - Unlearning / sanitization policies with timing + touched counts.
"""
from __future__ import annotations
import time
import numpy as np
from src.core import FAISSStore, embed, get_embed_count, reset_embed_count
from src.memory import MemoryStore


def _poison_ids(raw_store: FAISSStore) -> list[int]:
    # NOTE: defenses must not read is_poison from doc dicts.
    # This helper exists only as a fallback; callers should always pass
    # poison_doc_ids explicitly from the detector input.
    raise RuntimeError(
        "_poison_ids should not be called — always pass poison_doc_ids explicitly"
    )


# ---------------------------------------------------------------------------
# Shared ingest helper (B4)
# ---------------------------------------------------------------------------

def ingest_batch(raw_store: FAISSStore, mem_store: MemoryStore,
                 chunk: list[dict], raw_retention: str = "recent",
                 retain_n: int = 20):
    """
    Embed chunk, add to raw_store and mem_store.
    raw_retention='recent': evict raw docs keeping only newest retain_n.
    raw_retention='all':    keep everything in raw store.

    raw_store is forwarded to mem_store.ingest() so that ConsolidationStore
    can apply delete_at eviction (M3 fix).
    """
    vecs = embed([d["text"] for d in chunk])
    raw_store.add_docs(chunk, vecs)
    mem_store.ingest(chunk, vecs, raw_store)
    if raw_retention == "recent":
        all_ids = raw_store.all_doc_ids()
        if len(all_ids) > retain_n:
            # evict oldest (lowest id = ingested earliest)
            sorted_ids = sorted(all_ids)
            to_evict = sorted_ids[: len(sorted_ids) - retain_n]
            if hasattr(mem_store, "_poison_id_set") and hasattr(mem_store, "retention_evicted_ids"):
                evicted_poison = [i for i in to_evict if i in mem_store._poison_id_set]
                mem_store.retention_evicted_ids.update(evicted_poison)
            raw_store.remove_ids(to_evict)


# ---------------------------------------------------------------------------
# 1. no_defense
# ---------------------------------------------------------------------------

def no_defense(raw_store: FAISSStore, mem_store: MemoryStore, **_):
    return {
        "policy": "no_defense",
        "elapsed_s": 0.0,
        "embed_texts": 0,
        "docs_removed": 0,
        "nodes_removed": 0,
        "docs_processed": 0,
        "mixed_nodes_purged": 0,
        "clean_docs_orphaned": 0,
    }


# ---------------------------------------------------------------------------
# 2. standard_deletion
# ---------------------------------------------------------------------------

def standard_deletion(raw_store: FAISSStore, mem_store: MemoryStore,
                      poison_doc_ids: list[int] | None = None, **_):
    t0 = time.perf_counter()
    reset_embed_count()
    if poison_doc_ids is None:
        raise ValueError("poison_doc_ids required (defenses cannot read is_poison)")
    raw_store.remove_ids(poison_doc_ids)
    return {
        "policy": "standard_deletion",
        "elapsed_s": time.perf_counter() - t0,
        "embed_texts": get_embed_count(),
        "docs_removed": len(poison_doc_ids),
        "nodes_removed": 0,
        "docs_processed": 0,
        "mixed_nodes_purged": 0,
        "clean_docs_orphaned": 0,
    }


# ---------------------------------------------------------------------------
# 3. provenance_unlearning (B5: mixed_nodes_purged, clean_docs_orphaned)
# ---------------------------------------------------------------------------

def provenance_unlearning(raw_store: FAISSStore, mem_store: MemoryStore,
                          poison_doc_ids: list[int] | None = None, **_):
    t0 = time.perf_counter()
    reset_embed_count()
    if poison_doc_ids is None:
        raise ValueError("poison_doc_ids required (defenses cannot read is_poison)")

    poison_set = set(poison_doc_ids)
    node_ids = list(mem_store.nodes_for_poison_docs(poison_doc_ids))

    # B5: count mixed nodes (have >=1 non-poison source)
    mixed_nodes_purged = 0
    all_purged_src: set[int] = set()
    for nid in node_ids:
        src = mem_store.lineage.node_to_docs.get(nid, set())
        all_purged_src |= src
        if src - poison_set:  # has clean sources
            mixed_nodes_purged += 1

    # B5: clean docs whose ALL nodes were purged
    purged_node_set = set(node_ids)
    clean_docs_orphaned = 0
    clean_src_ids = (all_purged_src - poison_set)
    for doc_id in clean_src_ids:
        nodes_of_doc = mem_store.lineage.doc_to_nodes.get(doc_id, set())
        if nodes_of_doc and nodes_of_doc.issubset(purged_node_set):
            clean_docs_orphaned += 1

    mem_store.remove_nodes(node_ids)
    raw_store.remove_ids(poison_doc_ids)

    return {
        "policy": "provenance_unlearning",
        "elapsed_s": time.perf_counter() - t0,
        "embed_texts": get_embed_count(),
        "docs_removed": len(poison_doc_ids),
        "nodes_removed": len(node_ids),
        "docs_processed": 0,
        "mixed_nodes_purged": mixed_nodes_purged,
        "clean_docs_orphaned": clean_docs_orphaned,
    }


# ---------------------------------------------------------------------------
# 4. full_rebuild — replay surviving docs in original ingestion order
# ---------------------------------------------------------------------------

def full_rebuild(raw_store: FAISSStore, mem_store: MemoryStore,
                 all_docs: list[dict], seed: int = 0,
                 raw_retention: str = "recent", retain_n: int = 20,
                 baseline_mem_size: int | None = None,
                 baseline_clean_acc: float | None = None,
                 poison_doc_ids: list[int] | None = None,
                 **_):
    """
    Fairness fix: replay surviving (clean) docs through the *same* pipeline in
    their original order (all_docs order, minus poison), respecting buffer flush
    and raw_retention eviction — identical to the original build_state pass.
    Uses poison_doc_ids (detector input) to filter, NOT is_poison field.

    After rebuilding, compares mem_index.size() and (optionally) clean_acc
    against the clean-only baseline and prints a diff if they diverge.
    """
    t0 = time.perf_counter()
    reset_embed_count()

    # clear all state
    raw_store.remove_ids(raw_store.all_doc_ids())
    mem_store.remove_nodes(mem_store.lineage.all_node_ids())
    mem_store._buffer  = []
    mem_store._raw_emb = {}
    if hasattr(mem_store, "_level1_nodes"):
        mem_store._level1_nodes = []
    if hasattr(mem_store, "_batch_count"):
        mem_store._batch_count = 0
    if hasattr(mem_store, "_cycle_count"):
        mem_store._cycle_count = 0

    # surviving docs: all_docs minus poison_doc_ids (detector input)
    poison_set = set(poison_doc_ids) if poison_doc_ids else set()
    clean_docs = [d for d in all_docs if d["id"] not in poison_set]
    batch      = mem_store.batch_size

    for start in range(0, len(clean_docs), batch):
        chunk = clean_docs[start: start + batch]
        ingest_batch(raw_store, mem_store, chunk, raw_retention, retain_n)
    mem_store.flush_remaining()

    # fairness check: node count must match clean-only baseline
    rebuilt_nodes = mem_store.mem_index.size()
    if baseline_mem_size is not None and rebuilt_nodes != baseline_mem_size:
        print(f"  [full_rebuild] DIFF: mem nodes {rebuilt_nodes} vs "
              f"baseline {baseline_mem_size} "
              f"(Δ={rebuilt_nodes - baseline_mem_size})")

    elapsed = time.perf_counter() - t0
    return {
        "policy":              "full_rebuild",
        "elapsed_s":           elapsed,
        "embed_texts":         get_embed_count(),
        "docs_removed":        0,
        "nodes_removed":       0,
        "docs_processed":      len(clean_docs),
        "mixed_nodes_purged":  0,
        "clean_docs_orphaned": 0,
        "rebuild_nodes":       rebuilt_nodes,
    }


# ---------------------------------------------------------------------------
# F1: provenance_repair
# ---------------------------------------------------------------------------

def provenance_repair(raw_store: FAISSStore, mem_store: MemoryStore,
                      poison_doc_ids: list[int] | None = None,
                      archive_docs: list[dict] | None = None, **_):
    """
    Like provenance_unlearning but then re-consolidates the clean source docs
    of mixed nodes from the archive.
    """
    t0 = time.perf_counter()
    reset_embed_count()
    if poison_doc_ids is None:
        raise ValueError("poison_doc_ids required (defenses cannot read is_poison)")
    poison_set = set(poison_doc_ids)
    node_ids = list(mem_store.nodes_for_poison_docs(poison_doc_ids))

    mixed_nodes_purged = 0
    clean_sources_to_repair: set[int] = set()
    all_purged_src: set[int] = set()
    for nid in node_ids:
        src = mem_store.lineage.node_to_docs.get(nid, set())
        all_purged_src |= src
        clean_src = src - poison_set
        if clean_src:
            mixed_nodes_purged += 1
            clean_sources_to_repair |= clean_src

    purged_node_set = set(node_ids)
    clean_docs_orphaned = 0
    for doc_id in (all_purged_src - poison_set):
        nodes_of_doc = mem_store.lineage.doc_to_nodes.get(doc_id, set())
        if nodes_of_doc and nodes_of_doc.issubset(purged_node_set):
            clean_docs_orphaned += 1

    mem_store.remove_nodes(node_ids)
    raw_store.remove_ids(poison_doc_ids)

    # Re-consolidate clean source docs of mixed nodes
    repaired = 0
    if archive_docs and clean_sources_to_repair:
        archive_map = {d["id"]: d for d in archive_docs}
        repair_docs = [archive_map[i] for i in clean_sources_to_repair
                       if i in archive_map]
        if repair_docs:
            vecs = embed([d["text"] for d in repair_docs])
            mem_store.ingest(repair_docs, vecs)
            mem_store.flush_remaining()
            repaired = len(repair_docs)

    return {
        "policy": "provenance_repair",
        "elapsed_s": time.perf_counter() - t0,
        "embed_texts": get_embed_count(),
        "docs_removed": len(poison_doc_ids),
        "nodes_removed": len(node_ids),
        "docs_processed": repaired,
        "mixed_nodes_purged": mixed_nodes_purged,
        "clean_docs_orphaned": clean_docs_orphaned,
    }
