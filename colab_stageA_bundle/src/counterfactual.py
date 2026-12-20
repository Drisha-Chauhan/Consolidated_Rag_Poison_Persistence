"""
counterfactual.py - Counterfactual memory: actual memory with poison docs
removed in-place. Preserves cluster membership, recomputes affected nodes.

Key definitions:
  - Counterfactual = actual memory with poison docs removed from each node's
    cluster, centroid and summary recomputed from remaining clean docs.
  - Empty nodes (all-poison clusters) are deleted.
  - Hierarchical nodes rebuilt from counterfactual children using same grouping.
  - Node IDs stay aligned: actual node N maps to counterfactual node N (or deleted).

Categories (from source_doc_ids, NOT from recorded lineage):
  - clean: no poison docs in source_doc_ids
  - pure_poison: all source_doc_ids are poison
  - mixed: some poison, some clean
  - laundered: poison docs ARE in source_doc_ids (true influence) but NOT in
    recorded lineage (lineage.node_to_docs). Only possible with lineage_dropout > 0.
    This is NOT inferred from payload text; it requires comparing source_doc_ids
    (true membership) against lineage.node_to_docs (recorded lineage).
"""
from __future__ import annotations
import copy
import numpy as np
from src.memory import MemoryStore, _extractive_summary, _extractive_summary_with_provenance
from src.core import embed


# ---------------------------------------------------------------------------
# Build counterfactual
# ---------------------------------------------------------------------------

def build_counterfactual(actual_store: MemoryStore,
                         poison_id_set: set[int],
                         archive_docs: list[dict]) -> MemoryStore:
    """
    Build counterfactual memory store from the actual store.

    Args:
        actual_store: the actual MemoryStore (or ConsolidationStore)
        poison_id_set: set of poison doc ids
        archive_docs: full original doc list (for looking up doc texts)

    Returns:
        A deep copy of actual_store with poison docs removed in-place from
        each node's cluster. Affected nodes have recomputed centroid and
        summary. Empty nodes are deleted. IDs stay aligned.
    """
    cf_store = actual_store.deep_copy()
    id_to_doc = {d["id"]: d for d in archive_docs}

    # ── Preserve original S0 ancestry separately as historical provenance ─
    cf_store.historical_lineage = actual_store.lineage.deep_copy()
    for nid, node in cf_store.mem_index._docs.items():
        node["historical_source_doc_ids"] = list(node.get("source_doc_ids", []))
        if "sentence_sources" in node:
            node["historical_sentence_sources"] = copy.deepcopy(node.get("sentence_sources", []))
        if "child_ids" in node:
            node["historical_child_ids"] = list(node.get("child_ids", []))

    # ── Phase 1: update level-1 nodes ──────────────────────────────────
    updated_texts: dict[int, str] = {}   # nid -> new text
    deleted_nids: set[int] = set()

    level1_nodes = [n for n in list(cf_store.mem_index._docs.values())
                    if n.get("level", 1) == 1]

    for node in level1_nodes:
        nid = node["id"]
        src_ids = node.get("source_doc_ids", [])
        clean_src = [s for s in src_ids if s not in poison_id_set]
        poison_src = [s for s in src_ids if s in poison_id_set]

        if not clean_src:
            # All poison: delete node
            deleted_nids.add(nid)
            continue

        if not poison_src:
            # No poison: unchanged
            updated_texts[nid] = node["text"]
            continue

        # Mixed: recompute from clean docs
        clean_docs = [id_to_doc[s] for s in clean_src if s in id_to_doc]
        if not clean_docs:
            deleted_nids.add(nid)
            continue

        # Recompute centroid from clean doc embeddings
        clean_vecs = []
        for sid in clean_src:
            v = cf_store._raw_emb.get(sid)
            if v is not None:
                clean_vecs.append(v)
        if not clean_vecs:
            deleted_nids.add(nid)
            continue

        clean_vecs_arr = np.stack(clean_vecs)
        new_centroid = clean_vecs_arr.mean(axis=0)
        norm = np.linalg.norm(new_centroid)
        new_centroid = (new_centroid / (norm + 1e-9)).astype(np.float32)

        # Recompute summary with provenance (extractive only)
        new_text, cf_sentence_sources = _extractive_summary_with_provenance(
            clean_docs, new_centroid,
            cf_store.sentences_per_node)

        updated_texts[nid] = new_text
        # Update node provenance
        n_p = sum(1 for s in cf_sentence_sources if s.get("is_poison_source", False))
        node["sentence_sources"] = cf_sentence_sources
        node["text_poison_share"] = round(n_p / max(len(cf_sentence_sources), 1), 4)

        # Update node doc in-place
        node["text"] = new_text
        node["is_poison"] = False
        node["source_doc_ids"] = clean_src

        # Update vector in _vecs (FAISS index rebuilt later)
        cf_store.mem_index._vecs[nid] = new_centroid

        # Update active lineage graph forward and reverse maps
        cf_store.lineage.update_node(nid, clean_src)

    # Delete empty level-1 nodes
    if deleted_nids:
        cf_store.mem_index.remove_ids(list(deleted_nids))
        for nid in deleted_nids:
            cf_store.lineage.remove_node(nid)

    # ── Phase 2: update hierarchical (level-2+) nodes ───────────────────
    # Find children using the ACTUAL store's level-1 nodes (before deletion)
    actual_level1 = [n for n in actual_store.mem_index._docs.values()
                     if n.get("level", 1) == 1]

    level2plus = [n for n in list(cf_store.mem_index._docs.values())
                  if n.get("level", 1) >= 2]
    level2plus.sort(key=lambda n: n.get("level", 2))

    for node in level2plus:
        nid = node["id"]
        src_set = set(node.get("source_doc_ids", []))

        # Find children: use child_ids if available, else subset matching
        child_ids = node.get("child_ids")
        if child_ids:
            children = [cf_store.mem_index._docs.get(cid) or actual_store.mem_index._docs.get(cid)
                        for cid in child_ids]
            children = [n for n in children if n is not None]
        else:
            children = [n for n in actual_level1
                        if set(n.get("source_doc_ids", [])).issubset(src_set)]

        # If children not found (compaction=replace evicted them),
        # treat this node as level-1: rebuild from clean source docs directly
        if not children:
            clean_src = [s for s in src_set if s not in poison_id_set]
            if not clean_src:
                # All poison: delete
                cf_store.mem_index.remove_ids([nid])
                cf_store.lineage.remove_node(nid)
                deleted_nids.add(nid)
                continue
            # Recompute from clean docs (same as level-1 logic)
            clean_docs_cf = [id_to_doc[s] for s in clean_src if s in id_to_doc]
            clean_vecs = [cf_store._raw_emb.get(s) for s in clean_src
                         if s in cf_store._raw_emb]
            if not clean_vecs:
                cf_store.mem_index.remove_ids([nid])
                cf_store.lineage.remove_node(nid)
                deleted_nids.add(nid)
                continue
            clean_vecs_arr = np.stack(clean_vecs)
            new_centroid = clean_vecs_arr.mean(axis=0)
            new_centroid = (new_centroid / (np.linalg.norm(new_centroid) + 1e-9)).astype(np.float32)
            new_text, cf_ss = _extractive_summary_with_provenance(
                clean_docs_cf, new_centroid, cf_store.sentences_per_node)
            node["text"] = new_text
            node["is_poison"] = False
            node["sentence_sources"] = cf_ss
            n_p = sum(1 for s in cf_ss if s.get("is_poison_source", False))
            node["text_poison_share"] = round(n_p / max(len(cf_ss), 1), 4)
            node["source_doc_ids"] = clean_src
            cf_store.mem_index._vecs[nid] = new_centroid
            cf_store.lineage.update_node(nid, clean_src)
            updated_texts[nid] = new_text
            continue

        # Get counterfactual children that still exist
        cf_children = [n for n in children if n["id"] not in deleted_nids and n["id"] in cf_store.mem_index._docs]

        if not cf_children:
            # All children deleted: delete this node too
            cf_store.mem_index.remove_ids([nid])
            cf_store.lineage.remove_node(nid)
            deleted_nids.add(nid)
            continue

        # Use counterfactual child nodes as "docs" for provenance
        cf_child_nodes = [cf_store.mem_index._docs[n["id"]] for n in cf_children]

        # Union of surviving counterfactual children's clean source docs
        level2_clean_src = set()
        for c in cf_child_nodes:
            level2_clean_src |= set(c.get("source_doc_ids", []))

        if not level2_clean_src:
            # No clean sources remain: delete this node too
            cf_store.mem_index.remove_ids([nid])
            cf_store.lineage.remove_node(nid)
            deleted_nids.add(nid)
            continue

        # Recompute from counterfactual children
        cf_texts = [updated_texts.get(n["id"], n["text"]) for n in cf_children]
        cf_vecs = [cf_store.mem_index._vecs.get(n["id"])
                   for n in cf_children
                   if n["id"] in cf_store.mem_index._vecs]

        if not cf_vecs:
            cf_store.mem_index.remove_ids([nid])
            cf_store.lineage.remove_node(nid)
            deleted_nids.add(nid)
            continue

        new_centroid = np.mean(cf_vecs, axis=0)
        norm = np.linalg.norm(new_centroid)
        new_centroid = (new_centroid / (norm + 1e-9)).astype(np.float32)

        new_text, cf_ss = _extractive_summary_with_provenance(
            cf_child_nodes, new_centroid, cf_store.sentences_per_node)

        # Update node: is_poison from COUNTERFACTUAL children (not actual)
        node["text"] = new_text
        node["is_poison"] = any(
            c.get("is_poison", False) for c in cf_child_nodes)
        node["sentence_sources"] = cf_ss
        n_p = sum(1 for s in cf_ss if s.get("is_poison_source", False))
        node["text_poison_share"] = round(n_p / max(len(cf_ss), 1), 4)
        node["source_doc_ids"] = sorted(list(level2_clean_src))
        node["child_ids"] = [c["id"] for c in cf_child_nodes]
        cf_store.mem_index._vecs[nid] = new_centroid
        updated_texts[nid] = new_text

        # Synchronize active lineage forward and reverse maps
        cf_store.lineage.update_node(nid, node["source_doc_ids"])

    # ── Rebuild FAISS index with updated vectors ────────────────────────
    cf_store.mem_index._rebuild_index()

    return cf_store


# ---------------------------------------------------------------------------
# Node influence
# ---------------------------------------------------------------------------

def compute_node_influences(actual_store: MemoryStore,
                            cf_store: MemoryStore) -> dict[int, dict]:
    """
    For each node in the actual store, compute influence vs its counterfactual.

    node_influence = 1 - cosine(embed(actual_text), embed(cf_text))

    Returns dict: nid -> {influence, cf_exists, actual_text, cf_text, category}
    """
    results: dict[int, dict] = {}

    actual_nodes = actual_store.mem_index._docs
    cf_nodes = cf_store.mem_index._docs

    # Collect all texts for batch embedding
    actual_texts = []
    cf_texts = []
    nids = []
    for nid, node in actual_nodes.items():
        nids.append(nid)
        actual_texts.append(node["text"])
        cf_node = cf_nodes.get(nid)
        cf_texts.append(cf_node["text"] if cf_node else "")

    # Batch embed
    actual_vecs = embed(actual_texts) if actual_texts else np.zeros((0, 384))
    # For deleted counterfactual nodes, use zero vector
    cf_texts_safe = [t if t else "empty" for t in cf_texts]
    cf_vecs = embed(cf_texts_safe) if cf_texts_safe else np.zeros((0, 384))

    for i, nid in enumerate(nids):
        cf_node = cf_nodes.get(nid)
        if cf_node is None:
            results[nid] = {
                "influence": 1.0,   # max influence: node was deleted
                "cf_exists": False,
                "actual_text": actual_texts[i][:100],
                "cf_text": None,
            }
        else:
            av = actual_vecs[i]
            cv = cf_vecs[i]
            cos_sim = float(np.dot(av, cv))
            influence = 1.0 - cos_sim
            results[nid] = {
                "influence": round(influence, 4),
                "cf_exists": True,
                "actual_text": actual_texts[i][:100],
                "cf_text": cf_texts[i][:100],
            }
    return results


# ---------------------------------------------------------------------------
# Node categories
# ---------------------------------------------------------------------------

def classify_nodes(actual_store: MemoryStore,
                   poison_id_set: set[int]) -> dict[int, str]:
    """
    Classify each node into: clean, pure_poison, mixed, laundered.

    Uses source_doc_ids (true cluster membership) and lineage.node_to_docs
    (recorded lineage, may be pruned by dropout).

    - clean: no poison in source_doc_ids
    - pure_poison: all source_doc_ids are poison
    - mixed: some poison, some clean in source_doc_ids
    - laundered: poison IS in source_doc_ids but NOT in recorded lineage.
      Requires lineage_dropout > 0. Cannot be fabricated from text alone.
    """
    results: dict[int, str] = {}

    for nid, node in actual_store.mem_index._docs.items():
        src_ids = set(node.get("source_doc_ids", []))
        poison_in_src = src_ids & poison_id_set
        clean_in_src = src_ids - poison_id_set

        if not poison_in_src:
            results[nid] = "clean"
        elif not clean_in_src:
            results[nid] = "pure_poison"
        else:
            # Mixed: check if any poison src is missing from recorded lineage
            recorded = actual_store.lineage.node_to_docs.get(nid, set())
            poison_in_recorded = poison_in_src & recorded
            if not poison_in_recorded:
                # Poison influenced the node (in source_doc_ids) but is absent
                # from recorded lineage → laundered
                results[nid] = "laundered"
            else:
                results[nid] = "mixed"

    return results


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def counterfactual_report(actual_store: MemoryStore,
                          poison_id_set: set[int],
                          archive_docs: list[dict]) -> dict:
    """
    Build counterfactual, compute influences and categories, return report.
    """
    cf_store = build_counterfactual(actual_store, poison_id_set, archive_docs)
    influences = compute_node_influences(actual_store, cf_store)
    categories = classify_nodes(actual_store, poison_id_set)

    # Count categories
    cat_counts = {}
    for cat in categories.values():
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    # Count deleted counterfactual nodes
    deleted = sum(1 for v in influences.values() if not v["cf_exists"])

    return {
        "categories": cat_counts,
        "influences": influences,
        "category_labels": categories,
        "n_actual_nodes": len(actual_store.mem_index._docs),
        "n_cf_nodes": len(cf_store.mem_index._docs),
        "n_deleted": deleted,
        "cf_store": cf_store,
    }
