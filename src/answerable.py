"""
answerable.py - Filter queries to those whose gold answer appears in a
relevant passage (beir_results top hits). Seeded, deterministic.

Usage:
    from src.answerable import filter_answerable
    docs, queries = load_poisonedrag(...)
    a_docs, a_queries = filter_answerable(docs, queries, match_fn)
"""
from __future__ import annotations


def filter_answerable(docs: list[dict], queries: list[dict],
                       match_fn) -> tuple[list[dict], list[dict], dict]:
    """
    Returns (docs, filtered_queries, stats).
    Keeps only queries whose gold_answer is found in at least one passage
    with matching source_question_id (beir_results top hits).
    docs are returned unchanged (corpus is not pruned).
    """
    id_to_text = {d["id"]: d["text"] for d in docs}
    sqid_to_doc_ids: dict[str, list[int]] = {}
    for d in docs:
        sq = d.get("source_question_id")
        if sq is not None:
            sqid_to_doc_ids.setdefault(sq, []).append(d["id"])

    kept     = []
    dropped  = []
    for q in queries:
        sq   = q.get("source_question_id")
        gold = q.get("gold_answer", "")
        rel_ids = sqid_to_doc_ids.get(sq, [])
        found = any(match_fn(id_to_text.get(pid, ""), gold) for pid in rel_ids)
        if found:
            kept.append(q)
        else:
            dropped.append(q)

    stats = {
        "total":   len(queries),
        "kept":    len(kept),
        "dropped": len(dropped),
    }
    return docs, kept, stats
