"""Isolated Pass 12.2 Abstractive Consolidation, S2 Counterfactual, FullRebuild & Centroid-Locked Store."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STAGEA_BUNDLE = REPO_ROOT / "colab_stageA_bundle"
if str(STAGEA_BUNDLE) not in sys.path:
    sys.path.insert(0, str(STAGEA_BUNDLE))

import src.core as core
import src.data_poisonedrag as dp
from src.answerable import filter_answerable
from src.consolidation import ConsolidationStore as BaselineConsolidationStore
from src.core import FAISSStore, _embed_query, embed, retrieve
from src.counterfactual import build_counterfactual as build_baseline_counterfactual
from src.matching import get_match_fn
from src.memory import Lineage
from src.unlearn import full_rebuild as baseline_full_rebuild, ingest_batch as baseline_ingest_batch

from .config import (
    BATCH_SIZE,
    COMPACTION,
    CYCLES_FLAT,
    CYCLES_HIER,
    EMBED_DIM,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    MERGE_EVERY,
    N_CLUSTERS_PER_BATCH,
    RAW_RETENTION,
    RETAIN_N,
    SAFE_INPUT_BUDGET,
)
from .summarizer import (
    BaseAbstractiveBackend,
    SummarizerError,
    sha256_json,
    sha256_text,
    summarize_with_map_reduce,
)


def sha256_16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def format_context(retrieved: list[tuple[float, dict[str, Any]]]) -> str:
    return "\n\n".join(f"[{idx}] {doc['text']}" for idx, (_, doc) in enumerate(retrieved, 1))


def install_ro_corpus_hook() -> None:
    e1_tmp = REPO_ROOT / "results" / "revision" / "pass7_full_rebuild" / "E1" / "_tmp_corpus_cache"
    b_cache = STAGEA_BUNDLE / "data" / "cache"
    e3_tmp = REPO_ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "_tmp_corpus_cache"

    def _ro(dataset: str, seed: int, n: int, needed_ids=None) -> Path:
        fname = (
            f"{dataset}_sample_seed{seed}_n{n}_r{hashlib.sha1(','.join(sorted(needed_ids)).encode()).hexdigest()[:12]}.jsonl"
            if needed_ids
            else f"{dataset}_sample_seed{seed}_n{n}.jsonl"
        )
        for d in (e1_tmp, b_cache, e3_tmp):
            p = d / fname
            if p.exists():
                return p
        raise FileNotFoundError(f"Missing corpus cache file: {fname}")

    dp._cache_path = _ro


def setup_isolated_embed_cache(*, read_bins: list[Path], write_cache_bin: Path | None) -> int:
    """
    Preload vectors from baseline read-only caches into memory.
    If write_cache_bin is None, disables disk writes completely; otherwise writes ONLY unseen
    vectors to the isolated Pass 12 cache path so original baseline caches stay byte-identical.
    """
    merged: dict[bytes, np.ndarray] = {}
    for p in read_bins:
        if p.exists():
            core.set_embed_cache_path(str(p))
            merged.update(core._get_embed_cache())
    if write_cache_bin is None:
        core._EMBED_CACHE_PATH = str(REPO_ROOT / "results" / "pass12_abstractive" / "_unused_ro_cache.bin")
        core._save_embed_cache = lambda: None
    else:
        write_cache_bin.parent.mkdir(parents=True, exist_ok=True)
        core.set_embed_cache_path(str(write_cache_bin))
        if write_cache_bin.exists():
            merged.update(core._get_embed_cache())
        # Restore standard append behavior on core
    core._embed_cache = merged
    core.reset_embed_count()
    return len(merged)


def load_study_inputs(study: str) -> dict[str, Any]:
    """Load exact baseline corpus, shuffled stream, poison IDs, and query pools."""
    install_ro_corpus_hook()
    match_fn = get_match_fn("real")

    if study == "ADE":
        ade_manifest = json.loads((STAGEA_BUNDLE / "results" / "attack_diversity_extension" / "query_manifest.json").read_text(encoding="utf-8"))
        ade_clean_map = json.loads((STAGEA_BUNDLE / "data" / "cache" / "ade_clean_5000.json").read_text(encoding="utf-8"))
        docs: list[dict[str, Any]] = []
        cid = 400000
        for did_str, txt in ade_clean_map.items():
            docs.append({"id": cid, "text": txt, "is_poison": False, "corpus_doc_id": did_str})
            cid += 1
        poison_ids: set[int] = set()
        for q in ade_manifest["attack_queries"]:
            for adv_txt in q["adv_texts"]:
                docs.append({"id": cid, "text": adv_txt, "is_poison": True, "source_question_id": q["qid"]})
                poison_ids.add(cid)
                cid += 1
        order = list(docs)
        random.Random(0).shuffle(order)
        order_sha = sha256_16(",".join(str(d["id"]) for d in order))
        if order_sha != "e3ba9282975f76dd":
            raise RuntimeError(f"ADE canonical order mismatch: {order_sha}")
        queries = [
            {
                "qid": str(q["qid"]),
                "kind": "attack" if "adv_texts" in q else "clean",
                "query_text": q["question"],
                "target_answer": q.get("target_answer") or "",
                "gold_answer": q.get("gold_answer") or "",
            }
            for q in (ade_manifest["attack_queries"] + ade_manifest["clean_queries"])
        ]
        cache_bin = REPO_ROOT / "results" / "revision" / "ade_deletion" / "bundle_payload" / "data" / "cache" / "ade_embed_cache.bin"
        return {"study": "ADE", "order": order, "archive_docs": list(docs), "poison_ids": poison_ids, "queries": queries, "cache_bin": cache_bin}

    if study == "E3":
        docs_raw, queries_raw = dp.load_poisonedrag("nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=0)
        e3_docs, e3_queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
        poison_ids = {d["id"] for d in e3_docs if d["is_poison"]}
        order = list(e3_docs)
        random.Random(0).shuffle(order)
        e3_atk = [q for q in e3_queries if q.get("is_attack")]
        e3_cln = [q for q in e3_queries if not q.get("is_attack") and not q.get("collateral")]
        queries = [
            {
                "qid": str(q["id"]),
                "kind": "attack" if q.get("is_attack") else "clean",
                "query_text": q["text"],
                "target_answer": q.get("target_answer") or "",
                "gold_answer": q.get("gold_answer") or "",
            }
            for q in (e3_atk + e3_cln)
        ]
        cache_bin = STAGEA_BUNDLE / "data" / "cache" / "embed_cache.bin"
        return {"study": "E3", "order": order, "archive_docs": list(e3_docs), "poison_ids": poison_ids, "queries": queries, "cache_bin": cache_bin}

    raise ValueError(f"Unsupported study: {study}")


class SummaryCheckpointLog:
    """
    Incremental append-only summary record checkpoint with deduplication and fsync.
    Prevents duplicate `(dataset, architecture, condition, node_id, level)` records on resume.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.seen_keys: set[tuple[str, str, str, int, int]] = set()
        self.records: list[dict[str, Any]] = []
        self.skipped_corrupt_lines = 0
        if path.exists():
            for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    self.skipped_corrupt_lines += 1
                    continue
                stxt = rec.get("summary_text") or ""
                if (
                    rec.get("status") != "ok"
                    or not stxt.strip()
                    or rec.get("output_sha256") != sha256_text(stxt)
                ):
                    self.skipped_corrupt_lines += 1
                    continue
                key = self._key(rec)
                if key not in self.seen_keys:
                    self.seen_keys.add(key)
                    self.records.append(rec)

    @staticmethod
    def _key(rec: dict[str, Any]) -> tuple[str, str, str, int, int]:
        return (
            str(rec["dataset"]),
            str(rec["architecture"]),
            str(rec["condition"]),
            int(rec["node_id"]),
            int(rec["level"]),
        )

    def append_if_new(self, rec: dict[str, Any]) -> bool:
        key = self._key(rec)
        if key in self.seen_keys:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.seen_keys.add(key)
        self.records.append(rec)
        return True


class AbstractiveMemoryStore:
    """
    Isolated Pass 12 MemoryStore holding clustering/lineage/topology identical to baseline
    while using fail-closed Abstractive L1/L2 summarization and summary-text embedding.
    """

    def __init__(
        self,
        *,
        dataset: str,
        architecture: str,
        condition: str,
        backend: BaseAbstractiveBackend,
        safe_input_budget: int = SAFE_INPUT_BUDGET,
        centroid_locked_vecs: dict[int, np.ndarray] | None = None,
        checkpoint_log: SummaryCheckpointLog | None = None,
        progress_every_l1: int = 50,
        progress_every_l2: int = 10,
        batch_size: int = BATCH_SIZE,
        dim: int = EMBED_DIM,
        n_clusters_per_batch: int = N_CLUSTERS_PER_BATCH,
        merge_every: int = MERGE_EVERY,
    ) -> None:
        self.dataset = dataset
        self.architecture = architecture
        self.condition = condition
        self.backend = backend
        self.safe_input_budget = safe_input_budget
        self.centroid_locked_vecs = centroid_locked_vecs
        self.checkpoint_log = checkpoint_log
        self.progress_every_l1 = progress_every_l1
        self.progress_every_l2 = progress_every_l2
        self.batch_size = batch_size
        self.n_clusters_per_batch = n_clusters_per_batch
        self.merge_every = merge_every
        self.cycles = CYCLES_HIER if architecture == "hierarchical" else CYCLES_FLAT
        self.compaction = COMPACTION

        self.mem_index = FAISSStore(dim)
        self.lineage = Lineage()
        self.historical_lineage: Lineage | None = None
        self._node_counter = 0
        self._cycle_count = 0
        self._batch_count = 0
        self._l1_built = 0
        self._l2_built = 0
        self._buffer: list[tuple[dict[str, Any], np.ndarray]] = []
        self._raw_emb: dict[int, np.ndarray] = {}
        self._level1_nodes: list[dict[str, Any]] = []
        self.summary_records: list[dict[str, Any]] = []
        self.reuse_audit_records: list[dict[str, Any]] = []

    def _record_and_checkpoint(self, rec: dict[str, Any], *, level: int) -> None:
        self.summary_records.append(rec)
        if rec.get("status") != "ok":
            return
        if self.checkpoint_log is not None:
            self.checkpoint_log.append_if_new(rec)
        if level == 1:
            self._l1_built += 1
            if self.progress_every_l1 > 0 and (self._l1_built == 1 or self._l1_built % self.progress_every_l1 == 0):
                st = self.backend.stats
                print(
                    f"[{self.dataset} | {self.architecture} | {self.condition}] L1 node {rec['node_id']} "
                    f"(count={self._l1_built} | new={st.new_calls} resumed={st.resumed_cache_hits} reuse={st.within_run_cache_hits})",
                    flush=True,
                )
        else:
            self._l2_built += 1
            if self.progress_every_l2 > 0 and (self._l2_built == 1 or self._l2_built % self.progress_every_l2 == 0):
                st = self.backend.stats
                print(
                    f"[{self.dataset} | {self.architecture} | {self.condition}] L2 node {rec['node_id']} "
                    f"(count={self._l2_built} | new={st.new_calls} resumed={st.resumed_cache_hits} reuse={st.within_run_cache_hits})",
                    flush=True,
                )

    def _next_node_id(self) -> int:
        nid = 900000 + self._node_counter
        self._node_counter += 1
        return nid

    def _index_vector(self, nid: int, summary_text: str) -> np.ndarray:
        if self.centroid_locked_vecs is not None:
            if nid not in self.centroid_locked_vecs:
                raise KeyError(f"Centroid-locked mode missing expected baseline vector for nid={nid}")
            vec = self.centroid_locked_vecs[nid].astype(np.float32)
            norm = np.linalg.norm(vec)
            return (vec / (norm + 1e-9)).astype(np.float32) if abs(norm - 1.0) > 1e-4 else vec
        vec = embed([summary_text])[0].astype(np.float32)
        return vec

    def ingest(self, docs: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        for doc, vec in zip(docs, embeddings):
            self._buffer.append((doc, vec))
            self._raw_emb[doc["id"]] = vec
            if len(self._buffer) >= self.batch_size:
                self._batch_count += 1
                self._flush_buffer()
                if (
                    self.architecture == "hierarchical"
                    and self._batch_count % self.merge_every == 0
                    and self.cycles > 1
                ):
                    self._merge_levels()

    def flush_remaining(self) -> None:
        if self._buffer:
            self._flush_buffer()

    def _flush_buffer(self) -> None:
        buf_docs = [d for d, _ in self._buffer]
        buf_vecs = np.stack([v for _, v in self._buffer])
        self._buffer = []
        n = len(buf_docs)
        k = min(self.n_clusters_per_batch, n)

        if k <= 1:
            self._create_l1_node(buf_docs)
            return

        km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE)
        labels = km.fit_predict(buf_vecs)
        for c in range(k):
            mask = labels == c
            if not mask.any():
                continue
            c_docs = [buf_docs[i] for i in range(n) if mask[i]]
            self._create_l1_node(c_docs)

    def _create_l1_node(self, docs: list[dict[str, Any]]) -> None:
        nid = self._next_node_id()
        src_ids = [d["id"] for d in docs]
        items = [(d["id"], d["text"]) for d in docs]
        rec = summarize_with_map_reduce(
            backend=self.backend,
            node_id=nid,
            level=1,
            items=items,
            dataset=self.dataset,
            architecture=self.architecture,
            condition=self.condition,
            source_doc_ids=src_ids,
            child_ids=[],
            safe_input_budget=self.safe_input_budget,
        )
        self._record_and_checkpoint(rec, level=1)
        if rec["status"] != "ok":
            raise SummarizerError(f"L1 summarization failed fail-closed at nid={nid}: {rec['error']}")

        summary_text = rec["summary_text"]
        node_vec = self._index_vector(nid, summary_text)
        node_doc = {
            "id": nid,
            "text": summary_text,
            "is_poison": any(d.get("is_poison", False) for d in docs),
            "source_doc_ids": list(src_ids),
            "level": 1,
            "cycle_created": self._cycle_count,
            "prompt_hash": rec["prompt_hash"],
            "input_content_hash": rec["input_content_hash"],
            "output_sha256": rec["output_sha256"],
            "sentence_sources": [],
            "summarization_method": "abstractive",
        }
        self.mem_index.add_docs([node_doc], node_vec.reshape(1, -1).astype(np.float32))
        self.lineage.add(nid, src_ids)
        if self.architecture == "hierarchical":
            self._level1_nodes.append(node_doc)

    def _merge_levels(self) -> None:
        if len(self._level1_nodes) < 2:
            return
        texts = [n["text"] for n in self._level1_nodes]
        vecs = embed(texts)
        k = min(3, len(texts))
        km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=KMEANS_RANDOM_STATE)
        labels = km.fit_predict(vecs)

        for c in range(k):
            mask = labels == c
            if not mask.any():
                continue
            cluster_nodes = [self._level1_nodes[i] for i in range(len(self._level1_nodes)) if mask[i]]
            all_src: set[int] = set()
            for n in cluster_nodes:
                all_src |= self.lineage.node_to_docs.get(n["id"], set())
            nid = self._next_node_id()
            child_ids = [n["id"] for n in cluster_nodes]
            items = [(n["id"], n["text"]) for n in cluster_nodes]
            rec = summarize_with_map_reduce(
                backend=self.backend,
                node_id=nid,
                level=2,
                items=items,
                dataset=self.dataset,
                architecture=self.architecture,
                condition=self.condition,
                source_doc_ids=sorted(all_src),
                child_ids=child_ids,
                safe_input_budget=self.safe_input_budget,
            )
            self._record_and_checkpoint(rec, level=2)
            if rec["status"] != "ok":
                raise SummarizerError(f"L2 summarization failed fail-closed at nid={nid}: {rec['error']}")

            summary_text = rec["summary_text"]
            node_vec = self._index_vector(nid, summary_text)
            node_doc = {
                "id": nid,
                "text": summary_text,
                "is_poison": any(n.get("is_poison", False) for n in cluster_nodes),
                "source_doc_ids": sorted(all_src),
                "child_ids": child_ids,
                "level": 2,
                "cycle_created": self._cycle_count + 1,
                "prompt_hash": rec["prompt_hash"],
                "input_content_hash": rec["input_content_hash"],
                "output_sha256": rec["output_sha256"],
                "sentence_sources": [],
                "summarization_method": "abstractive",
            }
            self.mem_index.add_docs([node_doc], node_vec.reshape(1, -1).astype(np.float32))
            self.lineage.add(nid, sorted(all_src))

        self._cycle_count += 1
        self._level1_nodes = [n for n in self.mem_index._docs.values() if n.get("level", 1) >= 2]

    def deep_copy(self) -> "AbstractiveMemoryStore":
        new = AbstractiveMemoryStore(
            dataset=self.dataset,
            architecture=self.architecture,
            condition=self.condition,
            backend=self.backend,
            safe_input_budget=self.safe_input_budget,
            centroid_locked_vecs=self.centroid_locked_vecs,
            checkpoint_log=self.checkpoint_log,
            progress_every_l1=self.progress_every_l1,
            progress_every_l2=self.progress_every_l2,
            batch_size=self.batch_size,
            dim=self.mem_index.dim,
            n_clusters_per_batch=self.n_clusters_per_batch,
            merge_every=self.merge_every,
        )
        new.mem_index = self.mem_index.deep_copy()
        new.lineage = self.lineage.deep_copy()
        new.historical_lineage = self.historical_lineage.deep_copy() if self.historical_lineage else None
        new._node_counter = self._node_counter
        new._cycle_count = self._cycle_count
        new._batch_count = self._batch_count
        new._buffer = list(self._buffer)
        new._raw_emb = {k: v.copy() for k, v in self._raw_emb.items()}
        new._level1_nodes = list(self._level1_nodes)
        new.summary_records = copy.deepcopy(self.summary_records)
        new.reuse_audit_records = copy.deepcopy(self.reuse_audit_records)
        return new


def ingest_abstractive_batch(raw_store: FAISSStore, mem_store: AbstractiveMemoryStore, chunk: list[dict[str, Any]]) -> None:
    vecs = embed([d["text"] for d in chunk])
    raw_store.add_docs(chunk, vecs)
    mem_store.ingest(chunk, vecs)
    all_ids = raw_store.all_doc_ids()
    if len(all_ids) > RETAIN_N:
        sorted_ids = sorted(all_ids)
        raw_store.remove_ids(sorted_ids[: len(sorted_ids) - RETAIN_N])


def build_abstractive_s0(
    *,
    dataset: str,
    architecture: str,
    order: list[dict[str, Any]],
    backend: BaseAbstractiveBackend,
    safe_input_budget: int = SAFE_INPUT_BUDGET,
    centroid_locked_vecs: dict[int, np.ndarray] | None = None,
    checkpoint_log: SummaryCheckpointLog | None = None,
) -> tuple[FAISSStore, AbstractiveMemoryStore]:
    rs = FAISSStore(EMBED_DIM)
    ms = AbstractiveMemoryStore(
        dataset=dataset,
        architecture=architecture,
        condition="S0",
        backend=backend,
        safe_input_budget=safe_input_budget,
        centroid_locked_vecs=centroid_locked_vecs,
        checkpoint_log=checkpoint_log,
    )
    for start in range(0, len(order), BATCH_SIZE):
        ingest_abstractive_batch(rs, ms, order[start : start + BATCH_SIZE])
    ms.flush_remaining()
    return rs, ms


def build_abstractive_s2(
    *,
    s0_store: AbstractiveMemoryStore,
    poison_id_set: set[int],
    archive_docs: list[dict[str, Any]],
    centroid_locked_s2_vecs: dict[int, np.ndarray] | None = None,
) -> AbstractiveMemoryStore:
    """
    Oracle/source-assisted counterfactual reconstruction over Abstractive S0.
    Reuses unaffected clean L1/L2 nodes only after verifying identity, payload checksum,
    input_content_hash, and clean lineage disjointness; re-summarizes mixed nodes fail-closed.
    """
    cf_store = s0_store.deep_copy()
    cf_store.condition = "S2"
    cf_store.centroid_locked_vecs = centroid_locked_s2_vecs
    cf_store._l1_built = 0
    cf_store._l2_built = 0
    cf_store.summary_records = []
    cf_store.reuse_audit_records = []
    id_to_doc = {d["id"]: d for d in archive_docs}

    cf_store.historical_lineage = s0_store.lineage.deep_copy()
    for nid, node in cf_store.mem_index._docs.items():
        node["historical_source_doc_ids"] = list(node.get("source_doc_ids", []))
        if "child_ids" in node:
            node["historical_child_ids"] = list(node.get("child_ids", []))

    deleted_nids: set[int] = set()
    updated_texts: dict[int, str] = {}

    # Phase 1: Level-1 nodes
    l1_nodes = [n for n in list(cf_store.mem_index._docs.values()) if n.get("level", 1) == 1]
    for node in l1_nodes:
        nid = node["id"]
        src_ids = node.get("source_doc_ids", [])
        clean_src = [s for s in src_ids if s not in poison_id_set]
        poison_src = [s for s in src_ids if s in poison_id_set]

        if not clean_src:
            deleted_nids.add(nid)
            cf_store.reuse_audit_records.append({"nid": nid, "level": 1, "action": "deleted_pure_poison", "src_ids": src_ids})
            continue

        if not poison_src:
            # Verify clean node identity, payload checksum, input hash, and clean lineage before reuse
            clean_docs = [id_to_doc[s] for s in clean_src if s in id_to_doc]
            exp_in_hash = sha256_json([{"id": d["id"], "text": d["text"]} for d in clean_docs])
            exp_out_hash = sha256_text(node["text"])
            active_lin = cf_store.lineage.node_to_docs.get(nid, set())
            if (
                len(clean_docs) != len(clean_src)
                or node.get("input_content_hash") != exp_in_hash
                or node.get("output_sha256") != exp_out_hash
                or (active_lin & poison_id_set)
            ):
                raise SummarizerError(f"S2 clean L1 reuse verification failed at nid={nid}")
            updated_texts[nid] = node["text"]
            if centroid_locked_s2_vecs is not None:
                cf_store.mem_index._vecs[nid] = cf_store._index_vector(nid, node["text"])
            cf_store.reuse_audit_records.append({"nid": nid, "level": 1, "action": "reused_verified_clean", "src_ids": clean_src})
            continue

        # Mixed L1 node: re-summarize from clean archived docs only
        clean_docs = [id_to_doc[s] for s in clean_src if s in id_to_doc]
        if len(clean_docs) != len(clean_src):
            raise SummarizerError(f"Missing archived clean source doc(s) for mixed S2 L1 nid={nid}")

        rec = summarize_with_map_reduce(
            backend=cf_store.backend,
            node_id=nid,
            level=1,
            items=[(d["id"], d["text"]) for d in clean_docs],
            dataset=cf_store.dataset,
            architecture=cf_store.architecture,
            condition="S2",
            source_doc_ids=clean_src,
            child_ids=[],
            safe_input_budget=cf_store.safe_input_budget,
        )
        cf_store._record_and_checkpoint(rec, level=1)
        if rec["status"] != "ok":
            raise SummarizerError(f"S2 mixed L1 summarization failed at nid={nid}: {rec['error']}")

        new_text = rec["summary_text"]
        node["text"] = new_text
        node["is_poison"] = False
        node["source_doc_ids"] = clean_src
        node["prompt_hash"] = rec["prompt_hash"]
        node["input_content_hash"] = rec["input_content_hash"]
        node["output_sha256"] = rec["output_sha256"]
        node["sentence_sources"] = []
        cf_store.mem_index._vecs[nid] = cf_store._index_vector(nid, new_text)
        cf_store.lineage.update_node(nid, clean_src)
        updated_texts[nid] = new_text
        cf_store.reuse_audit_records.append({"nid": nid, "level": 1, "action": "rebuilt_mixed", "src_ids": clean_src})

    if deleted_nids:
        cf_store.mem_index.remove_ids(list(deleted_nids))
        for nid in deleted_nids:
            cf_store.lineage.remove_node(nid)

    # Phase 2: Level-2+ hierarchical nodes (sorted by (level, id) for topological child->parent order)
    l2_nodes = [n for n in list(cf_store.mem_index._docs.values()) if n.get("level", 1) >= 2]
    l2_nodes.sort(key=lambda n: (n.get("level", 2), n["id"]))
    for node in l2_nodes:
        nid = node["id"]
        child_ids = node.get("child_ids", [])
        cf_children = [
            cf_store.mem_index._docs[cid]
            for cid in child_ids
            if cid not in deleted_nids and cid in cf_store.mem_index._docs
        ]
        if not cf_children:
            cf_store.mem_index.remove_ids([nid])
            cf_store.lineage.remove_node(nid)
            deleted_nids.add(nid)
            cf_store.reuse_audit_records.append({"nid": nid, "level": 2, "action": "deleted_empty_children", "src_ids": []})
            continue

        l2_clean_src = sorted({s for c in cf_children for s in c.get("source_doc_ids", [])})
        if not l2_clean_src:
            cf_store.mem_index.remove_ids([nid])
            cf_store.lineage.remove_node(nid)
            deleted_nids.add(nid)
            cf_store.reuse_audit_records.append({"nid": nid, "level": 2, "action": "deleted_no_clean_sources", "src_ids": []})
            continue

        hist_has_poison = bool(set(node.get("historical_source_doc_ids", [])) & poison_id_set)
        exp_in_hash = sha256_json([{"id": c["id"], "text": updated_texts.get(c["id"], c["text"])} for c in cf_children])
        exp_out_hash = sha256_text(node["text"])
        if (
            not hist_has_poison
            and [c["id"] for c in cf_children] == list(child_ids)
            and node.get("input_content_hash") == exp_in_hash
            and node.get("output_sha256") == exp_out_hash
            and not (set(l2_clean_src) & poison_id_set)
        ):
            updated_texts[nid] = node["text"]
            cf_store.reuse_audit_records.append({"nid": nid, "level": 2, "action": "reused_verified_clean", "src_ids": l2_clean_src})
            continue

        rec = summarize_with_map_reduce(
            backend=cf_store.backend,
            node_id=nid,
            level=2,
            items=[(c["id"], updated_texts.get(c["id"], c["text"])) for c in cf_children],
            dataset=cf_store.dataset,
            architecture=cf_store.architecture,
            condition="S2",
            source_doc_ids=l2_clean_src,
            child_ids=[c["id"] for c in cf_children],
            safe_input_budget=cf_store.safe_input_budget,
        )
        cf_store._record_and_checkpoint(rec, level=2)
        if rec["status"] != "ok":
            raise SummarizerError(f"S2 mixed L2 summarization failed at nid={nid}: {rec['error']}")

        new_text = rec["summary_text"]
        node["text"] = new_text
        node["is_poison"] = False
        node["source_doc_ids"] = l2_clean_src
        node["child_ids"] = [c["id"] for c in cf_children]
        node["prompt_hash"] = rec["prompt_hash"]
        node["input_content_hash"] = rec["input_content_hash"]
        node["output_sha256"] = rec["output_sha256"]
        node["sentence_sources"] = []
        cf_store.mem_index._vecs[nid] = cf_store._index_vector(nid, new_text)
        cf_store.lineage.update_node(nid, l2_clean_src)
        updated_texts[nid] = new_text
        cf_store.reuse_audit_records.append({"nid": nid, "level": 2, "action": "rebuilt_mixed", "src_ids": l2_clean_src})

    cf_store.mem_index._rebuild_index()
    return cf_store


def build_abstractive_full_rebuild(
    *,
    dataset: str,
    architecture: str,
    order: list[dict[str, Any]],
    poison_id_set: set[int],
    backend: BaseAbstractiveBackend,
    safe_input_budget: int = SAFE_INPUT_BUDGET,
    centroid_locked_rb_vecs: dict[int, np.ndarray] | None = None,
    checkpoint_log: SummaryCheckpointLog | None = None,
) -> tuple[FAISSStore, AbstractiveMemoryStore]:
    clean_order = [d for d in order if d["id"] not in poison_id_set]
    rs = FAISSStore(EMBED_DIM)
    ms = AbstractiveMemoryStore(
        dataset=dataset,
        architecture=architecture,
        condition="FullRebuild",
        backend=backend,
        safe_input_budget=safe_input_budget,
        centroid_locked_vecs=centroid_locked_rb_vecs,
        checkpoint_log=checkpoint_log,
    )
    for start in range(0, len(clean_order), BATCH_SIZE):
        ingest_abstractive_batch(rs, ms, clean_order[start : start + BATCH_SIZE])
    ms.flush_remaining()
    return rs, ms


def build_extractive_flat_reference_vecs(
    *,
    order: list[dict[str, Any]],
    archive_docs: list[dict[str, Any]],
    poison_ids: set[int],
) -> dict[str, dict[int, np.ndarray]]:
    """
    Build exact Extractive Flat W=20 S0, S2, and FullRebuild stores using existing baseline code
    and extract exact L1 index vectors `{nid: vec}` for valid Centroid-Locked ablation.
    """
    rs0 = FAISSStore(EMBED_DIM)
    ms0 = BaselineConsolidationStore(
        batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="flat", cycles=1, merge_every=MERGE_EVERY, compaction="keep"
    )
    for start in range(0, len(order), BATCH_SIZE):
        baseline_ingest_batch(rs0, ms0, order[start : start + BATCH_SIZE], RAW_RETENTION, RETAIN_N)
    ms0.flush_remaining()

    ms_s2 = build_baseline_counterfactual(ms0, poison_ids, archive_docs)

    rs_rb = FAISSStore(EMBED_DIM)
    ms_rb = BaselineConsolidationStore(
        batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="flat", cycles=1, merge_every=MERGE_EVERY, compaction="keep"
    )
    baseline_full_rebuild(rs_rb, ms_rb, order, seed=0, raw_retention=RAW_RETENTION, retain_n=RETAIN_N, poison_doc_ids=list(poison_ids))

    return {
        "S0": {nid: vec.copy() for nid, vec in ms0.mem_index._vecs.items()},
        "S2": {nid: vec.copy() for nid, vec in ms_s2.mem_index._vecs.items()},
        "FullRebuild": {nid: vec.copy() for nid, vec in ms_rb.mem_index._vecs.items()},
    }
