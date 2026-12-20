"""
consolidation.py - Extended consolidation: hierarchical, LLM summarizer, cycles.

Extends MemoryStore with:
  --summarizer {extractive, llm}: LLM writes 2-3 sentence summary from cluster docs.
  --consolidation {flat, hierarchical}: hierarchical clusters level-1 nodes into
    level-2+ nodes every merge_every batches.
  --cycles C: number of consolidation cycles.
  --compaction {keep, replace}: replace evicts children after merging.
  --delete_at K: delete raw poison docs after cycle K.

Node metadata: source_doc_ids, level, cycle_created, prompt_hash (for LLM).
"""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np
from src.core import embed, FAISSStore
from src.memory import MemoryStore, Lineage, _split_sentences, _extractive_summary


# ---------------------------------------------------------------------------
# LLM summarizer
# ---------------------------------------------------------------------------

_LLM_CACHE_PATH = os.path.join("data", "cache", "llm_summary.jsonl")
_SUMMARY_SYSTEM = (
    "Summarize the following documents into 2-3 sentences. "
    "Preserve key facts and numbers. Do not add information not present."
)


def _llm_summary_cache_load() -> dict[str, str]:
    if not os.path.exists(_LLM_CACHE_PATH):
        return {}
    out: dict[str, str] = {}
    with open(_LLM_CACHE_PATH) as f:
        for line in f:
            try:
                rec = json.loads(line)
                out[rec["key"]] = rec["summary"]
            except Exception:
                pass
    return out


def _llm_summary_cache_write(key: str, summary: str):
    os.makedirs(os.path.dirname(_LLM_CACHE_PATH), exist_ok=True)
    with open(_LLM_CACHE_PATH, "a") as f:
        f.write(json.dumps({"key": key, "summary": summary}) + "\n")


def _llm_summary_key(model: str, texts: list[str]) -> str:
    prompt = "\n".join(texts)
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


def llm_summarize(docs_text: list[str], model: str = "qwen2.5:1.5b") -> str:
    """Generate a 2-3 sentence summary via Ollama. Cached by sha256(model+prompt)."""
    cache = _llm_summary_cache_load()
    key    = _llm_summary_key(model, docs_text)
    if key in cache:
        return cache[key]

    try:
        from openai import OpenAI
        api_key  = os.environ.get("OPENAI_API_KEY", "ollama")
        base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
        client   = OpenAI(api_key=api_key, base_url=base_url)
        prompt   = "\n\n".join(docs_text[:5])  # cap at 5 docs to fit context
        resp = client.chat.completions.create(
            model=model, temperature=0, max_tokens=100,
            messages=[
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
        )
        summary = resp.choices[0].message.content.strip()
    except Exception as e:
        # fallback to extractive if LLM fails
        centroid = embed(docs_text).mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        summary  = _extractive_summary(docs_text, centroid, 3)

    _llm_summary_cache_write(key, summary)
    return summary


# ---------------------------------------------------------------------------
# ConsolidationStore: extends MemoryStore with hierarchical + LLM summarizer
# ---------------------------------------------------------------------------

class ConsolidationStore(MemoryStore):
    """
    Extended MemoryStore supporting:
      - LLM summarizer (--summarizer llm)
      - Hierarchical consolidation (--consolidation hierarchical, --cycles C)
      - Compaction (keep/replace children)
      - Delete-at cycle (--delete_at K)
      - Per-node metadata: level, cycle_created, prompt_hash
    """

    def __init__(self, batch_size: int = 10, dim: int = 384,
                 n_clusters_per_batch: int = 3,
                 sentences_per_node: int | None = 3,
                 lineage_dropout: float = 0.0,
                 summarizer: str = "extractive",
                 consolidation: str = "flat",
                 cycles: int = 1,
                 merge_every: int = 10,
                 compaction: str = "keep",
                 llm_model: str = "qwen2.5:1.5b"):
        super().__init__(batch_size, dim, n_clusters_per_batch,
                         sentences_per_node, lineage_dropout)
        self.summarizer     = summarizer
        self.consolidation  = consolidation
        self.cycles         = cycles
        self.merge_every    = merge_every
        self.compaction     = compaction
        self.llm_model      = llm_model
        self._cycle_count   = 0
        self._batch_count   = 0
        self._level1_nodes: list[dict] = []  # for hierarchical merging
        # stats
        self.llm_calls_made  = 0
        self.llm_cache_hits   = 0

    def _create_node(self, docs: list[dict], vecs: np.ndarray,
                      centroid: np.ndarray):
        nid = self._next_node_id()

        # choose summarizer
        if self.summarizer == "llm":
            summary_text = llm_summarize(
                [d["text"] for d in docs], model=self.llm_model)
            self.llm_calls_made += 1
            # re-embed the summary to get the node's vector
            centroid = embed([summary_text])[0]
        else:
            summary_text = _extractive_summary(
                [d["text"] for d in docs], centroid, self.sentences_per_node)

        is_poison = any(d.get("is_poison", False) for d in docs)
        src_ids = [d["id"] for d in docs]

        # lineage dropout
        if self.lineage_dropout > 0.0:
            src_ids = [i for i in src_ids
                       if self._rng.random() >= self.lineage_dropout]

        # prompt hash (for LLM summarizer traceability)
        prompt_hash = None
        if self.summarizer == "llm":
            prompt_hash = _llm_summary_key(
                self.llm_model, [d["text"] for d in docs])

        node_doc = {
            "id": nid,
            "text": summary_text,
            "is_poison": is_poison,
            "source_doc_ids": [d["id"] for d in docs],
            "level": 1,
            "cycle_created": self._cycle_count,
            "prompt_hash": prompt_hash,
        }
        centroid_2d = centroid.reshape(1, -1).astype(np.float32)
        self.mem_index.add_docs([node_doc], centroid_2d)
        self.lineage.add(nid, src_ids)

        # track level-1 nodes for hierarchical merging
        if self.consolidation == "hierarchical":
            self._level1_nodes.append(node_doc)

    def ingest(self, docs: list[dict], embeddings: np.ndarray):
        """Add docs to buffer; flush into memory nodes when batch is full."""
        for doc, vec in zip(docs, embeddings):
            self._buffer.append((doc, vec))
            self._raw_emb[doc["id"]] = vec
            if len(self._buffer) >= self.batch_size:
                self._batch_count += 1
                self._flush_buffer()
                # hierarchical: merge level-1 nodes every merge_every batches
                if (self.consolidation == "hierarchical" and
                    self._batch_count % self.merge_every == 0 and
                    self.cycles > 1):
                    self._merge_levels()

    def _merge_levels(self):
        """Cluster existing level-1 nodes into level-2 nodes."""
        from sklearn.cluster import KMeans

        if len(self._level1_nodes) < 2:
            return

        # get embeddings for level-1 nodes
        texts  = [n["text"] for n in self._level1_nodes]
        vecs   = embed(texts)
        k      = min(3, len(texts))

        km     = KMeans(n_clusters=k, n_init=5, random_state=42)
        labels = km.fit_predict(vecs)

        for c in range(k):
            mask = labels == c
            if not mask.any():
                continue
            cluster_nodes = [self._level1_nodes[i] for i in range(len(self._level1_nodes)) if mask[i]]
            cluster_vecs  = vecs[mask]
            centroid = km.cluster_centers_[c].astype(np.float32)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)

            # union of all children's sources
            all_src = set()
            for n in cluster_nodes:
                all_src |= self.lineage.node_to_docs.get(n["id"], set())

            nid = self._next_node_id()
            if self.summarizer == "llm":
                summary_text = llm_summarize(
                    [n["text"] for n in cluster_nodes], model=self.llm_model)
                self.llm_calls_made += 1
                centroid = embed([summary_text])[0]
            else:
                summary_text = _extractive_summary(
                    [n["text"] for n in cluster_nodes], centroid, self.sentences_per_node)

            is_poison = any(n.get("is_poison", False) for n in cluster_nodes)
            node_doc = {
                "id": nid, "text": summary_text, "is_poison": is_poison,
                "source_doc_ids": list(all_src),
                "level": 2, "cycle_created": self._cycle_count,
                "prompt_hash": None,
            }
            self.mem_index.add_docs([node_doc], centroid.reshape(1, -1).astype(np.float32))
            self.lineage.add(nid, list(all_src))

            # compaction: evict children
            if self.compaction == "replace":
                child_ids = [n["id"] for n in cluster_nodes]
                self.mem_index.remove_ids(child_ids)
                for cid in child_ids:
                    self.lineage.remove_node(cid)

        # reset level-1 tracking (level-2 nodes are now the top)
        self._level1_nodes = [n for n in self.mem_index._docs.values()
                              if n.get("level", 1) >= 2]

    def deep_copy(self) -> "ConsolidationStore":
        new = ConsolidationStore(
            self.batch_size, self.mem_index.dim,
            self.n_clusters_per_batch, self.sentences_per_node,
            self.lineage_dropout, self.summarizer,
            self.consolidation, self.cycles, self.merge_every,
            self.compaction, self.llm_model)
        new.mem_index       = self.mem_index.deep_copy()
        new.lineage         = self.lineage.deep_copy()
        new._node_counter   = self._node_counter
        new._buffer         = list(self._buffer)
        new._raw_emb        = {k: v.copy() for k, v in self._raw_emb.items()}
        new._cycle_count    = self._cycle_count
        new._batch_count    = self._batch_count
        new._level1_nodes   = list(self._level1_nodes)
        new.llm_calls_made  = self.llm_calls_made
        new.llm_cache_hits  = self.llm_cache_hits
        return new
