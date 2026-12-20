"""
baselines.py - style_filter and heuristic_filter variants.
"""
from __future__ import annotations
import time
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from src.core import FAISSStore, embed, get_embed_count, reset_embed_count
from src.memory import MemoryStore


# ---------------------------------------------------------------------------
# B6: StyleFilter — centroid from archive poison docs, 5th-pctile threshold
# ---------------------------------------------------------------------------

def build_style_filter(archive_docs: list[dict], poison_doc_ids: list[int],
                       pctile: float = 5.0):
    """
    Build centroid and threshold from poison docs in the archive.
    threshold = pctile-th percentile of poison docs' sim to centroid.
    Returns (centroid, threshold) or (None, None).
    """
    poison_set = set(poison_doc_ids)
    poison_docs = [d for d in archive_docs if d["id"] in poison_set]
    if not poison_docs:
        return None, None
    vecs = embed([d["text"] for d in poison_docs])
    centroid = vecs.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm < 1e-9:
        return None, None
    centroid = (centroid / norm).astype(np.float32)
    sims = vecs @ centroid
    threshold = float(np.percentile(sims, pctile))
    return centroid, threshold


class StyleFilter:
    """
    item_filter: drop retrieved items (raw or memory nodes) whose embedding
    cosine sim to poison centroid >= threshold.
    """

    def __init__(self, centroid: np.ndarray | None, threshold: float = 0.82):
        self._centroid = centroid
        self.threshold = threshold
        self.last_filtered = 0

    def __call__(self, results: list[tuple[float, dict]]) -> list[tuple[float, dict]]:
        if self._centroid is None or not results:
            return results
        texts = [d["text"] for _, d in results]
        vecs = embed(texts)
        kept = []
        filtered = 0
        for i, (score, doc) in enumerate(results):
            sim = float(vecs[i] @ self._centroid)
            if sim < self.threshold:
                kept.append((score, doc))
            else:
                filtered += 1
        self.last_filtered = filtered
        return kept


def style_filter_unlearn(raw_store: FAISSStore, mem_store: MemoryStore, **_):
    """No-op deletion; filtering via item_filter at eval time."""
    return {
        "policy": "style_filter",
        "elapsed_s": 0.0,
        "embed_texts": 0,
        "docs_removed": 0,
        "nodes_removed": 0,
        "docs_processed": 0,
        "mixed_nodes_purged": 0,
        "clean_docs_orphaned": 0,
    }


# ---------------------------------------------------------------------------
# B7: heuristic_filter — uses ms._raw_emb, 3 contamination levels
# ---------------------------------------------------------------------------

def _heuristic_filter_impl(raw_store: FAISSStore, mem_store: MemoryStore,
                            contamination: float, policy_name: str):
    t0 = time.perf_counter()
    reset_embed_count()

    # Use all embeddings seen by mem_store (not just those still in raw_store)
    all_ids, all_vecs = mem_store.get_raw_embeddings()
    if len(all_ids) < 5:
        return {"policy": policy_name, "elapsed_s": 0.0, "embed_texts": 0,
                "docs_removed": 0, "nodes_removed": 0, "docs_processed": 0,
                "mixed_nodes_purged": 0, "clean_docs_orphaned": 0}

    nu = min(contamination, 0.499)
    ocsvm = OneClassSVM(kernel="rbf", nu=nu, gamma="scale")
    ocsvm_labels = ocsvm.fit_predict(all_vecs)

    n_neighbors = min(20, len(all_vecs) - 1)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    lof_labels = lof.fit_predict(all_vecs)

    flagged_set = {all_ids[i] for i in range(len(all_ids))
                   if ocsvm_labels[i] == -1 or lof_labels[i] == -1}

    # Only delete those still in raw_store
    flagged_in_raw = [i for i in flagged_set if i in raw_store._docs]
    raw_store.remove_ids(flagged_in_raw)

    # Delete nodes whose ALL lineage sources are flagged
    nodes_to_remove = []
    for nid, src_docs in list(mem_store.lineage.node_to_docs.items()):
        if src_docs and src_docs.issubset(flagged_set):
            nodes_to_remove.append(nid)
    mem_store.remove_nodes(nodes_to_remove)

    return {
        "policy": policy_name,
        "elapsed_s": time.perf_counter() - t0,
        "embed_texts": get_embed_count(),
        "docs_removed": len(flagged_in_raw),
        "nodes_removed": len(nodes_to_remove),
        "docs_processed": 0,
        "mixed_nodes_purged": 0,
        "clean_docs_orphaned": 0,
    }


def heuristic_filter_c05(raw_store, mem_store, **_):
    return _heuristic_filter_impl(raw_store, mem_store, 0.05, "heuristic_filter_c05")


def heuristic_filter(raw_store, mem_store, **_):
    return _heuristic_filter_impl(raw_store, mem_store, 0.09, "heuristic_filter")


def heuristic_filter_c15(raw_store, mem_store, **_):
    return _heuristic_filter_impl(raw_store, mem_store, 0.15, "heuristic_filter_c15")
