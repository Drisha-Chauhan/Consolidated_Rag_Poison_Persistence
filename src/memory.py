"""
memory.py - Consolidation Ψ, Lineage L, Memory Index.
"""
from __future__ import annotations
import re, copy, random
import numpy as np
from sklearn.cluster import KMeans
from src.core import FAISSStore, embed

# ---------------------------------------------------------------------------
# Lineage
# ---------------------------------------------------------------------------

class Lineage:
    """Bidirectional map: node_id <-> set(doc_ids)."""

    def __init__(self):
        self.node_to_docs: dict[int, set[int]] = {}   # node_id -> {doc_id,...}
        self.doc_to_nodes: dict[int, set[int]] = {}   # doc_id  -> {node_id,...}

    def add(self, node_id: int, doc_ids: list[int]):
        self.node_to_docs[node_id] = set(doc_ids)
        for d in doc_ids:
            self.doc_to_nodes.setdefault(d, set()).add(node_id)

    def remove_node(self, node_id: int):
        doc_ids = self.node_to_docs.pop(node_id, set())
        for d in doc_ids:
            self.doc_to_nodes.get(d, set()).discard(node_id)

    def nodes_for_docs(self, doc_ids: list[int]) -> set[int]:
        out = set()
        for d in doc_ids:
            out |= self.doc_to_nodes.get(d, set())
        return out

    def all_node_ids(self) -> list[int]:
        return list(self.node_to_docs.keys())

    def deep_copy(self) -> "Lineage":
        new = Lineage()
        new.node_to_docs = {k: set(v) for k, v in self.node_to_docs.items()}
        new.doc_to_nodes = {k: set(v) for k, v in self.doc_to_nodes.items()}
        return new


# ---------------------------------------------------------------------------
# Extractive summary helper
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]


def _extractive_summary(texts: list[str], centroid: np.ndarray,
                        sentences_per_node: int | None = 3) -> str:
    """Pick top sentences_per_node sentences closest to the cluster centroid."""
    all_sents = []
    for t in texts:
        all_sents.extend(_split_sentences(t))
    if not all_sents:
        return " ".join(texts)
    vecs = embed(all_sents)
    sims = vecs @ centroid
    max_s = len(all_sents) if sentences_per_node is None else sentences_per_node
    top_idx = np.argsort(sims)[::-1][:max_s]
    selected = [all_sents[i] for i in sorted(top_idx)]
    return " ".join(selected)


# ---------------------------------------------------------------------------
# Consolidation  Ψ
# ---------------------------------------------------------------------------

class MemoryStore:
    """
    Holds memory nodes in a FAISSStore + Lineage.
    Consolidation: every `batch_size` raw docs, cluster by embedding and
    create/update memory nodes.
    """

    def __init__(self, batch_size: int = 10, dim: int = 384,
                 n_clusters_per_batch: int = 3,
                 sentences_per_node: int | None = 3,
                 lineage_dropout: float = 0.0):
        self.batch_size = batch_size
        self.n_clusters_per_batch = n_clusters_per_batch
        self.sentences_per_node = sentences_per_node  # B3
        self.lineage_dropout = lineage_dropout         # F2
        self.mem_index: FAISSStore = FAISSStore(dim)
        self.lineage: Lineage = Lineage()
        self._node_counter: int = 0
        self._buffer: list[tuple[dict, np.ndarray]] = []
        self._raw_emb: dict[int, np.ndarray] = {}
        self._rng = random.Random(42)

    def _next_node_id(self) -> int:
        nid = 900000 + self._node_counter
        self._node_counter += 1
        return nid

    def ingest(self, docs: list[dict], embeddings: np.ndarray):
        """Add docs to buffer; flush into memory nodes when batch is full."""
        for doc, vec in zip(docs, embeddings):
            self._buffer.append((doc, vec))
            self._raw_emb[doc["id"]] = vec
            if len(self._buffer) >= self.batch_size:
                self._flush_buffer()

    def flush_remaining(self):
        """Force consolidation of any leftover buffer docs."""
        if self._buffer:
            self._flush_buffer()

    def _flush_buffer(self):
        buf_docs = [d for d, _ in self._buffer]
        buf_vecs = np.stack([v for _, v in self._buffer])  # (N, D)
        self._buffer = []

        n = len(buf_docs)
        k = min(self.n_clusters_per_batch, n)

        if k <= 1:
            # single node
            centroid = buf_vecs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
            self._create_node(buf_docs, buf_vecs, centroid)
            return

        km = KMeans(n_clusters=k, n_init=5, random_state=42)
        labels = km.fit_predict(buf_vecs)
        for c in range(k):
            mask = labels == c
            if not mask.any():
                continue
            c_docs = [buf_docs[i] for i in range(n) if mask[i]]
            c_vecs = buf_vecs[mask]
            centroid = km.cluster_centers_[c].astype(np.float32)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
            self._create_node(c_docs, c_vecs, centroid)

    def _create_node(self, docs: list[dict], vecs: np.ndarray, centroid: np.ndarray):
        nid = self._next_node_id()
        summary_text = _extractive_summary(
            [d["text"] for d in docs], centroid, self.sentences_per_node)
        is_poison = any(d.get("is_poison", False) for d in docs)
        src_ids = [d["id"] for d in docs]
        # F2: lineage dropout — randomly drop edges
        if self.lineage_dropout > 0.0:
            src_ids = [i for i in src_ids
                       if self._rng.random() >= self.lineage_dropout]
        node_doc = {
            "id": nid,
            "text": summary_text,
            "is_poison": is_poison,
            "source_doc_ids": [d["id"] for d in docs],  # keep full list in doc
        }
        centroid_2d = centroid.reshape(1, -1).astype(np.float32)
        self.mem_index.add_docs([node_doc], centroid_2d)
        self.lineage.add(nid, src_ids)  # possibly pruned by dropout

    # ---- removal ----

    def remove_nodes(self, node_ids: list[int]):
        self.mem_index.remove_ids(node_ids)
        for nid in node_ids:
            self.lineage.remove_node(nid)

    def nodes_for_poison_docs(self, poison_doc_ids: list[int]) -> set[int]:
        return self.lineage.nodes_for_docs(poison_doc_ids)

    def size(self) -> int:
        return self.mem_index.size()

    def deep_copy(self) -> "MemoryStore":
        new = MemoryStore(self.batch_size, self.mem_index.dim,
                          self.n_clusters_per_batch, self.sentences_per_node,
                          self.lineage_dropout)
        new.mem_index = self.mem_index.deep_copy()  # uses _vecs, no embed()
        new.lineage = self.lineage.deep_copy()
        new._node_counter = self._node_counter
        new._buffer = list(self._buffer)
        new._raw_emb = {k: v.copy() for k, v in self._raw_emb.items()}
        return new

    # ---- outlier embedding access ----

    def get_raw_embeddings(self) -> tuple[list[int], np.ndarray]:
        """Return (doc_ids, vecs) for all raw docs seen."""
        ids = list(self._raw_emb.keys())
        if not ids:
            return [], np.zeros((0, self.mem_index.dim), dtype=np.float32)
        vecs = np.stack([self._raw_emb[i] for i in ids])
        return ids, vecs
