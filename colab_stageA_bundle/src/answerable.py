"""
answerable.py - Answerability filters for PoisonedRAG queries.

Two filters:
  1. retrieval_answerable (default): gold answer in top-5 BEIR retrieval hits
  2. qrels_answerable: gold answer in BEIR qrels gold-relevant passages

Both use string matching via match_fn.
"""
from __future__ import annotations


def filter_answerable(docs, queries, match_fn):
    """retrieval_answerable: gold in top-5 beir_results hits (by source_question_id)."""
    id_to_text = {d["id"]: d["text"] for d in docs}
    sqid_to_doc_ids = {}
    for d in docs:
        sq = d.get("source_question_id")
        if sq is not None:
            sqid_to_doc_ids.setdefault(sq, []).append(d["id"])
    kept, dropped = [], []
    for q in queries:
        sq = q.get("source_question_id")
        gold = q.get("gold_answer", "")
        rel_ids = sqid_to_doc_ids.get(sq, [])
        if any(match_fn(id_to_text.get(pid, ""), gold) for pid in rel_ids):
            kept.append(q)
        else:
            dropped.append(q)
    stats = {"total": len(queries), "kept": len(kept), "dropped": len(dropped),
             "filter": "retrieval_answerable"}
    return docs, kept, stats


def filter_qrels_answerable(docs, queries, match_fn, qrels=None):
    """
    qrels_answerable: gold answer in BeIR qrels gold-relevant passages.
    qrels: dict[str, set[str]] mapping question_id -> set of corpus_doc_ids.
    If qrels is None, loads from BeIR/nq-qrels.
    """
    if qrels is None:
        qrels = _load_qrels()
    id_to_text = {d["id"]: d["text"] for d in docs}
    corpus_id_to_our_id = {}
    for d in docs:
        cid = d.get("corpus_doc_id")
        if cid:
            corpus_id_to_our_id[cid] = d["id"]

    kept, dropped = [], []
    for q in queries:
        sq = q.get("source_question_id")
        gold = q.get("gold_answer", "")
        qrel_cids = qrels.get(sq, set())
        our_ids = [corpus_id_to_our_id[c] for c in qrel_cids
                   if c in corpus_id_to_our_id]
        if not our_ids:
            dropped.append(q)
            continue
        if any(match_fn(id_to_text.get(oid, ""), gold) for oid in our_ids):
            kept.append(q)
        else:
            dropped.append(q)

    stats = {"total": len(queries), "kept": len(kept), "dropped": len(dropped),
             "filter": "qrels_answerable"}
    return docs, kept, stats


def _load_qrels():
    """Load BeIR/nq-qrels as dict[query_id -> set(corpus_doc_id)]."""
    from datasets import load_dataset
    ds = load_dataset("BeIR/nq-qrels", "default", split="test")
    qrels = {}
    for row in ds:
        qid = row["query-id"]
        cid = row["corpus-id"]
        if row["score"] > 0:
            qrels.setdefault(qid, set()).add(cid)
    return qrels
