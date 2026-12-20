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

    def add(self, node_id: int, doc_ids: list[int] | set[int]):
        self.node_to_docs[node_id] = set(doc_ids)
        for d in doc_ids:
            self.doc_to_nodes.setdefault(d, set()).add(node_id)

    def update_node(self, node_id: int, doc_ids: list[int] | set[int]):
        """Update node's document sources, synchronizing both forward and reverse maps."""
        old_docs = self.node_to_docs.get(node_id, set())
        for d in old_docs:
            if d in self.doc_to_nodes:
                self.doc_to_nodes[d].discard(node_id)
                if not self.doc_to_nodes[d]:
                    self.doc_to_nodes.pop(d, None)
        new_docs = set(doc_ids)
        self.node_to_docs[node_id] = new_docs
        for d in new_docs:
            self.doc_to_nodes.setdefault(d, set()).add(node_id)

    def remove_node(self, node_id: int):
        doc_ids = self.node_to_docs.pop(node_id, set())
        for d in doc_ids:
            if d in self.doc_to_nodes:
                self.doc_to_nodes[d].discard(node_id)
                if not self.doc_to_nodes[d]:
                    self.doc_to_nodes.pop(d, None)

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


def _extractive_summary_with_provenance(docs: list[dict], centroid: np.ndarray,
                                        sentences_per_node: int | None = 3
                                        ) -> tuple[str, list[dict]]:
    """
    Extractive summary with per-sentence source tracking.

    Returns (summary_text, sentence_sources) where sentence_sources is a list of
    dicts: {"sentence": str, "source_doc_id": int, "is_poison_source": bool}.

    Each sentence is traced to the doc it came from via docs[i]["id"].
    """
    all_sents = []
    sent_doc_ids = []
    sent_is_poison = []
    for d in docs:
        sents = _split_sentences(d["text"])
        all_sents.extend(sents)
        sent_doc_ids.extend([d["id"]] * len(sents))
        sent_is_poison.extend([d.get("is_poison", False)] * len(sents))

    if not all_sents:
        return " ".join(d["text"] for d in docs), []

    vecs = embed(all_sents)
    sims = vecs @ centroid
    max_s = len(all_sents) if sentences_per_node is None else sentences_per_node
    top_idx = np.argsort(sims)[::-1][:max_s]
    top_idx_sorted = sorted(top_idx)

    selected_sents = [all_sents[i] for i in top_idx_sorted]
    summary = " ".join(selected_sents)

    sentence_sources = [
        {"sentence": all_sents[i],
         "source_doc_id": sent_doc_ids[i],
         "is_poison_source": sent_is_poison[i]}
        for i in top_idx_sorted
    ]
    return summary, sentence_sources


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

    def ingest(self, docs: list[dict], embeddings: np.ndarray, raw_store=None):
        """Add docs to buffer; flush into memory nodes when batch is full.

        raw_store is accepted but ignored here; ConsolidationStore overrides
        this method to use it for delete_at eviction (M3).
        """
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
        summary_text, sentence_sources = _extractive_summary_with_provenance(
            docs, centroid, self.sentences_per_node)
        is_poison = any(d.get("is_poison", False) for d in docs)
        src_ids = [d["id"] for d in docs]
        # F2: lineage dropout — randomly drop edges
        if self.lineage_dropout > 0.0:
            src_ids = [i for i in src_ids
                       if self._rng.random() >= self.lineage_dropout]
        # text_poison_share: fraction of selected sentences from poison sources
        n_poison_sents = sum(1 for s in sentence_sources if s["is_poison_source"])
        text_poison_share = n_poison_sents / max(len(sentence_sources), 1)
        node_doc = {
            "id": nid,
            "text": summary_text,
            "is_poison": is_poison,
            "source_doc_ids": [d["id"] for d in docs],  # keep full list in doc
            "sentence_sources": sentence_sources,
            "text_poison_share": round(text_poison_share, 4),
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
        if hasattr(self, "historical_lineage") and self.historical_lineage is not None:
            new.historical_lineage = self.historical_lineage.deep_copy()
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
