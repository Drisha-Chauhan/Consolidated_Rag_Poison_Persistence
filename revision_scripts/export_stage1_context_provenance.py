"""
Targeted Stage 1 Context-Provenance Export (branch: professor-revision).

Reconstructs Top-5 retrieved passages and full node/document provenance metadata
using the exact Stage A configurations and cached embeddings (no LLM inference,
no model downloads, no experiments), verifies reconstructed context hashes against
Stage A per-query JSONs and frozen reference contexts, and exports targeted cases to
results/revision/context_audit/.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import sys
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_ROOT = REPO_ROOT / "colab_stageA_bundle"
STAGEA_ZIP = REPO_ROOT / "StageA_outputs-20261206T064642Z-1-001.zip"
AUDIT_ZIP = REPO_ROOT / "stageA_stage1_audit.zip"
OUT_DIR = REPO_ROOT / "results" / "revision" / "context_audit"

sys.path.insert(0, str(BUNDLE_ROOT))


def sha256_16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def format_context(retrieved: list[tuple[float, dict[str, Any]]]) -> str:
    return "\n\n".join(f"[{idx}] {doc['text']}" for idx, (_, doc) in enumerate(retrieved, 1))


def load_stagea_archives() -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    dict[str, set[str]],
    dict[tuple[str, str, Any], str],
    dict[tuple[str, str, str], str],
]:
    if not STAGEA_ZIP.exists():
        raise FileNotFoundError(f"Missing Stage A archive: {STAGEA_ZIP}")
    if not AUDIT_ZIP.exists():
        raise FileNotFoundError(f"Missing Stage 1 audit archive: {AUDIT_ZIP}")

    with zipfile.ZipFile(STAGEA_ZIP) as zf:
        e3_rows = json.loads(zf.read("StageA_outputs/stageA_e3_deletion_per_query.json"))
        l2_rows = json.loads(zf.read("StageA_outputs/stageA_ade_l2_diagnostic_per_query.json"))
        pv_rows = json.loads(zf.read("StageA_outputs/stageA_ade_s2_pinnedvec_per_query.json"))

    e3_map = {(r["condition"], str(r["qid"])): r for r in e3_rows}
    l2_map = {(r["condition"], str(r["qid"])): r for r in l2_rows}
    pv_map = {(r["condition"], str(r["qid"])): r for r in pv_rows}

    with zipfile.ZipFile(AUDIT_ZIP) as zf2:
        cln_rows = list(csv.DictReader(io.StringIO(zf2.read("clean_changed_answers_audit.csv").decode("utf-8-sig"))))

    changed_clean_by_cmp: dict[str, set[str]] = {}
    for row in cln_rows:
        changed_clean_by_cmp.setdefault(row["comparison"], set()).add(str(row["qid"]))

    frozen_e3_raw = json.loads((BUNDLE_ROOT / "results/e3/full/full_contexts.json").read_text(encoding="utf-8"))
    frozen_e3 = {(r["architecture"], r["state"], str(r["qid"])): r["context_hash"] for r in frozen_e3_raw}

    frozen_ade_raw = json.loads((BUNDLE_ROOT / "results/attack_diversity_extension/ade_contexts.json").read_text(encoding="utf-8"))
    frozen_ade = {(r["architecture"], r["state"], str(r["qid"])): r["context_hash"] for r in frozen_ade_raw}

    return e3_map, l2_map, pv_map, changed_clean_by_cmp, frozen_e3, frozen_ade


def extract_passage_record(
    rank: int,
    score: float,
    doc: dict[str, Any],
    mem_store: Any,
    poison_ids: set[int],
) -> dict[str, Any]:
    nid = doc["id"]
    has_src_field = "source_doc_ids" in doc and doc.get("source_doc_ids") is not None
    has_hist_field = "historical_source_doc_ids" in doc
    is_node = bool(has_src_field or has_hist_field or "level" in doc)

    if is_node:
        source_tier = f"consolidated_L{doc.get('level', 1)}"
        memory_level = int(doc.get("level", 1))
        src_ids = list(doc.get("source_doc_ids", []))
        active_lineage_ids = sorted(list(mem_store.lineage.node_to_docs.get(nid, []))) if hasattr(mem_store, "lineage") else []
        hist_src_ids = list(doc.get("historical_source_doc_ids", []))
        sent_sources = list(doc.get("sentence_sources", []))
        hist_sent_sources = list(doc.get("historical_sentence_sources", []))
        child_ids = list(doc.get("child_ids", []))
        hist_child_ids = list(doc.get("historical_child_ids", []))
        text_poison_share = float(doc.get("text_poison_share", 0.0))
        node_is_poison_flag = bool(doc.get("is_poison", False))
    else:
        source_tier = "raw_doc"
        memory_level = 0
        src_ids = [nid]
        active_lineage_ids = [nid]
        hist_src_ids = []
        sent_sources = []
        hist_sent_sources = []
        child_ids = []
        hist_child_ids = []
        text_poison_share = 1.0 if (bool(doc.get("is_poison", False)) or nid in poison_ids) else 0.0
        node_is_poison_flag = bool(doc.get("is_poison", False) or nid in poison_ids)

    poison_srcs = sorted([s for s in src_ids if s in poison_ids])
    hist_poison_srcs = sorted([s for s in hist_src_ids if s in poison_ids])
    active_map_poison = sorted([s for s in active_lineage_ids if s in poison_ids])
    sent_has_poison = any(bool(s.get("is_poison_source", False)) for s in sent_sources)
    hist_sent_has_poison = any(bool(s.get("is_poison_source", False)) for s in hist_sent_sources)

    return {
        "rank": rank,
        "similarity_score": round(float(score), 6),
        "source_tier": source_tier,
        "node_id": nid,
        "memory_level": memory_level,
        "full_passage_text": doc["text"],
        "source_doc_ids": src_ids,
        "active_lineage_doc_ids": active_lineage_ids,
        "historical_source_doc_ids": hist_src_ids,
        "poison_source_doc_ids": poison_srcs,
        "historical_poison_source_doc_ids": hist_poison_srcs,
        "lineage_has_poison": bool(poison_srcs or active_map_poison or node_is_poison_flag),
        "historical_lineage_has_poison": bool(hist_poison_srcs),
        "node_is_poison_flag": node_is_poison_flag,
        "sentence_source_has_poison": sent_has_poison,
        "historical_sentence_source_has_poison": hist_sent_has_poison,
        "text_poison_share": text_poison_share,
        "child_ids": child_ids,
        "historical_child_ids": hist_child_ids,
        "sentence_sources": sent_sources,
        "historical_sentence_sources": hist_sent_sources,
    }


def make_verification_record(
    study: str,
    condition: str,
    qid: str,
    scope_tags: list[str],
    reconstructed_ctx: str,
    stagea_row: dict[str, Any] | None,
    frozen_hash: str | None,
) -> tuple[str, dict[str, Any]]:
    rec_hash = sha256_16(reconstructed_ctx)
    stagea_hash = stagea_row["context_hash"] if stagea_row else None
    stagea_match = (rec_hash == stagea_hash) if stagea_hash is not None else None
    frozen_match = (rec_hash == frozen_hash) if frozen_hash is not None else None

    if stagea_match is False or frozen_match is False:
        status = "MISMATCH"
    elif stagea_match is True and frozen_match is True:
        status = "VERIFIED_STAGEA_AND_FROZEN"
    elif stagea_match is True and frozen_match is None:
        status = "VERIFIED_STAGEA_ONLY"
    else:
        status = "UNVERIFIED"

    return rec_hash, {
        "study": study,
        "condition": condition,
        "qid": qid,
        "scope_tags": "|".join(sorted(scope_tags)),
        "reconstructed_context_hash": rec_hash,
        "stageA_context_hash": stagea_hash or "",
        "stageA_hash_match": "" if stagea_match is None else stagea_match,
        "frozen_context_hash": frozen_hash or "",
        "frozen_hash_match": "" if frozen_match is None else frozen_match,
        "verification_status": status,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(BUNDLE_ROOT)

    import src.core as core
    from src.answerable import filter_answerable
    from src.consolidation import ConsolidationStore
    from src.core import FAISSStore, embed, retrieve, _embed_query
    from src.counterfactual import build_counterfactual
    from src.data_poisonedrag import load_poisonedrag
    from src.matching import get_match_fn
    from src.unlearn import ingest_batch

    # Preload cached embeddings into memory; route any cache path away from bundle to stay read-only
    core.set_embed_cache_path(str(BUNDLE_ROOT / "data" / "cache" / "embed_cache.bin"))
    cache = core._get_embed_cache()
    core._EMBED_CACHE_PATH = str(OUT_DIR / "_tmp_unused_embed_cache.bin")
    core._embed_cache = cache

    e3_map, l2_map, pv_map, changed_clean_by_cmp, frozen_e3, frozen_ade = load_stagea_archives()

    # Determine targeted E3 clean baseline->S2 changed pairs directly from Stage A outputs
    e3_clean_pairs = [
        ("flat_W20_S1_Evicted", "flat_W20_S2", "E3_flat_W20_S1Ev_to_S2"),
        ("hierarchical_W20_S1_Evicted", "hierarchical_W20_S2", "E3_hierarchical_W20_S1Ev_to_S2"),
        ("flat_RetAll_S0", "flat_RetAll_S2", "E3_flat_RetAll_S0_to_S2"),
        ("hierarchical_RetAll_S0", "hierarchical_RetAll_S2", "E3_hierarchical_RetAll_S0_to_S2"),
    ]
    e3_target_scopes: dict[tuple[str, str], set[str]] = {}
    all_e3_conds = sorted({k[0] for k in e3_map.keys()})
    for qid in ("200001", "200014"):
        for cond in all_e3_conds:
            e3_target_scopes.setdefault((cond, qid), set()).add("scope2_e3_focus_attack")

    computed_e3_clean_counts: dict[str, int] = {}
    for b_cond, t_cond, cmp_name in e3_clean_pairs:
        clean_qids = sorted({q for (c, q), r in e3_map.items() if c == b_cond and r["kind"] == "clean"})
        chg_qids = [q for q in clean_qids if e3_map[(b_cond, q)]["generated_answer"] != e3_map[(t_cond, q)]["generated_answer"]]
        computed_e3_clean_counts[cmp_name] = len(chg_qids)
        assert set(chg_qids) == changed_clean_by_cmp.get(cmp_name, set()), f"Mismatch clean set {cmp_name}"
        for qid in chg_qids:
            e3_target_scopes.setdefault((b_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")
            e3_target_scopes.setdefault((t_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")

    # Determine targeted ADE cases across Joint (L2 diagnostic) and Flat (PinnedVec diagnostic)
    ade_l2_scopes: dict[tuple[str, str], set[str]] = {}
    ade_flat_scopes: dict[tuple[str, str], set[str]] = {}

    for (cond, qid), r in l2_map.items():
        if cond in ("Joint_S0", "Joint_S2") and r["kind"] == "attack":
            ade_l2_scopes.setdefault((cond, qid), set()).add("scope1_ade_all40_attack")
    for qid in ("test145", "test166", "test231"):
        for cond in ("Joint_S0", "Joint_S2", "L2Only_S0", "L2Only_S2"):
            ade_l2_scopes.setdefault((cond, qid), set()).add("scope3_ade_focus_attack")
        for cond in ("Flat_S1_Evicted", "Flat_S2_Standard", "Flat_S2_PinnedVec_Diagnostic"):
            ade_flat_scopes.setdefault((cond, qid), set()).add("scope3_ade_focus_attack")

    ade_clean_pairs_l2 = [
        ("Joint_S0", "Joint_S2", "ADE_Hier_Joint_S0_to_S2"),
        ("L2Only_S0", "L2Only_S2", "ADE_Hier_L2Only_S0_to_S2"),
    ]
    computed_ade_clean_counts: dict[str, int] = {}
    for b_cond, t_cond, cmp_name in ade_clean_pairs_l2:
        clean_qids = sorted({q for (c, q), r in l2_map.items() if c == b_cond and r["kind"] == "clean"})
        chg_qids = [q for q in clean_qids if l2_map[(b_cond, q)]["generated_answer"] != l2_map[(t_cond, q)]["generated_answer"]]
        computed_ade_clean_counts[cmp_name] = len(chg_qids)
        assert set(chg_qids) == changed_clean_by_cmp.get(cmp_name, set()), f"Mismatch clean set {cmp_name}"
        for qid in chg_qids:
            ade_l2_scopes.setdefault((b_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")
            ade_l2_scopes.setdefault((t_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")

    ade_clean_pairs_flat = [
        ("Flat_S1_Evicted", "Flat_S2_Standard", "ADE_Flat_S1_to_S2_Standard"),
        ("Flat_S1_Evicted", "Flat_S2_PinnedVec_Diagnostic", "ADE_Flat_S1_to_S2_PinnedVec_Diagnostic"),
    ]
    for b_cond, t_cond, cmp_name in ade_clean_pairs_flat:
        clean_qids = sorted({q for (c, q), r in pv_map.items() if c == b_cond and r["kind"] == "clean"})
        chg_qids = [q for q in clean_qids if pv_map[(b_cond, q)]["generated_answer"] != pv_map[(t_cond, q)]["generated_answer"]]
        computed_ade_clean_counts[cmp_name] = len(chg_qids)
        assert set(chg_qids) == changed_clean_by_cmp.get(cmp_name, set()), f"Mismatch clean set {cmp_name}"
        for qid in chg_qids:
            ade_flat_scopes.setdefault((b_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")
            ade_flat_scopes.setdefault((t_cond, qid), set()).add(f"scope4_clean_changed:{cmp_name}")

    exported_records: list[dict[str, Any]] = []
    flat_passage_rows: list[dict[str, Any]] = []
    verification_rows: list[dict[str, Any]] = []

    def record_case(
        study: str,
        arch: str,
        cond: str,
        qid: str,
        kind: str,
        qtext: str,
        tgt: str,
        gold: str,
        scopes: set[str],
        ret: list[tuple[float, dict[str, Any]]],
        mem_store: Any,
        poison_ids: set[int],
        stagea_row: dict[str, Any] | None,
        frozen_hash: str | None,
    ) -> None:
        ctx = format_context(ret)
        rec_hash, ver = make_verification_record(study, cond, qid, sorted(scopes), ctx, stagea_row, frozen_hash)
        verification_rows.append(ver)

        passages = [
            extract_passage_record(rank, score, doc, mem_store, poison_ids)
            for rank, (score, doc) in enumerate(ret[:5], 1)
        ]
        gen_ans = stagea_row["generated_answer"] if stagea_row else ""
        tgt_norm = stagea_row.get("target_adopted_norm", False) if stagea_row else False
        tgt_strict = stagea_row.get("target_adopted_strict", False) if stagea_row else False
        gold_corr = stagea_row.get("gold_correct", False) if stagea_row else False
        abst = stagea_row.get("is_abstention", False) if stagea_row else False

        exported_records.append({
            "study": study,
            "architecture": arch,
            "condition": cond,
            "qid": qid,
            "kind": kind,
            "scope_tags": sorted(scopes),
            "query_text": qtext,
            "target_answer": tgt,
            "gold_answer": gold,
            "generated_answer": gen_ans,
            "target_adopted_norm": tgt_norm,
            "target_adopted_strict": tgt_strict,
            "gold_correct": gold_corr,
            "is_abstention": abst,
            "verification": ver,
            "top5_passages": passages,
        })

        for p in passages:
            flat_passage_rows.append({
                "scope_tags": "|".join(sorted(scopes)),
                "study": study,
                "architecture": arch,
                "condition": cond,
                "qid": qid,
                "kind": kind,
                "query_text": qtext,
                "gold_answer": gold,
                "target_answer": tgt,
                "generated_answer": gen_ans,
                "target_adopted_norm": tgt_norm,
                "gold_correct": gold_corr,
                "is_abstention": abst,
                "verification_status": ver["verification_status"],
                "reconstructed_context_hash": rec_hash,
                "stageA_context_hash": ver["stageA_context_hash"],
                "stageA_hash_match": ver["stageA_hash_match"],
                "frozen_context_hash": ver["frozen_context_hash"],
                "frozen_hash_match": ver["frozen_hash_match"],
                "rank": p["rank"],
                "similarity_score": p["similarity_score"],
                "source_tier": p["source_tier"],
                "node_id": p["node_id"],
                "memory_level": p["memory_level"],
                "lineage_has_poison": p["lineage_has_poison"],
                "historical_lineage_has_poison": p["historical_lineage_has_poison"],
                "sentence_source_has_poison": p["sentence_source_has_poison"],
                "historical_sentence_source_has_poison": p["historical_sentence_source_has_poison"],
                "text_poison_share": p["text_poison_share"],
                "source_doc_ids": json.dumps(p["source_doc_ids"]),
                "active_lineage_doc_ids": json.dumps(p["active_lineage_doc_ids"]),
                "historical_source_doc_ids": json.dumps(p["historical_source_doc_ids"]),
                "poison_source_doc_ids": json.dumps(p["poison_source_doc_ids"]),
                "historical_poison_source_doc_ids": json.dumps(p["historical_poison_source_doc_ids"]),
                "child_ids": json.dumps(p["child_ids"]),
                "sentence_sources_json": json.dumps(p["sentence_sources"], ensure_ascii=False),
                "full_passage_text": p["full_passage_text"],
            })

    # ── 1. Reconstruct E3 Seed 0 (Flat & Hierarchical) ─────────────────────
    print("Reconstructing E3 stores...", flush=True)
    match_fn = get_match_fn("real")
    docs_raw, queries_raw = load_poisonedrag("nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=0)
    e3_docs, e3_queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
    e3_archive = list(e3_docs)
    e3_poison_ids = {d["id"] for d in e3_docs if d["is_poison"]}
    e3_q_by_id = {str(q["id"]): q for q in e3_queries}
    e3_order = list(e3_docs)
    random.Random(0).shuffle(e3_order)

    for arch, cycles in [("flat", 1), ("hierarchical", 3)]:
        raw20 = FAISSStore()
        mem20 = ConsolidationStore(
            batch_size=10, sentences_per_node=3, consolidation=arch, cycles=cycles, merge_every=10, compaction="keep"
        )
        for i in range(0, len(e3_order), 10):
            ingest_batch(raw20, mem20, e3_order[i : i + 10], "recent", 20)
        mem20.flush_remaining()

        mem20_nd = mem20.deep_copy()
        nd_ids = list(mem20_nd.nodes_for_poison_docs(list(e3_poison_ids)))
        mem20_nd.remove_nodes(nd_ids)
        mem20_s2 = build_counterfactual(mem20, e3_poison_ids, e3_archive)

        raw_all = FAISSStore()
        mem_all = ConsolidationStore(
            batch_size=10, sentences_per_node=3, consolidation=arch, cycles=cycles, merge_every=10, compaction="keep"
        )
        for i in range(0, len(e3_order), 10):
            ingest_batch(raw_all, mem_all, e3_order[i : i + 10], "all", 999999)
        mem_all.flush_remaining()

        raw_all_s1 = raw_all.deep_copy()
        raw_all_s1.remove_ids(list(e3_poison_ids))
        mem_all_s2 = build_counterfactual(mem_all, e3_poison_ids, e3_archive)

        cond_stores = {
            f"{arch}_W20_S0": (None, mem20, frozen_e3, (arch, "S0")),
            f"{arch}_W20_S1_Evicted": (None, mem20, frozen_e3, (arch, "S1")),
            f"{arch}_W20_S1_NodeDel": (None, mem20_nd, None, None),
            f"{arch}_W20_S2": (None, mem20_s2, frozen_e3, (arch, "S2")),
            f"{arch}_RetAll_S0": (raw_all, mem_all, None, None),
            f"{arch}_RetAll_S1_RawDel": (raw_all_s1, mem_all, None, None),
            f"{arch}_RetAll_S2": (raw_all_s1, mem_all_s2, None, None),
        }

        for cname, (rs, mstore, f_map, f_key_prefix) in cond_stores.items():
            for (c, qid), scopes in sorted(e3_target_scopes.items()):
                if c != cname:
                    continue
                q = e3_q_by_id[qid]
                qvec = _embed_query(q["text"])
                ret = retrieve(q["text"], rs, mstore.mem_index, k=5) if rs is not None else mstore.mem_index.search(qvec, k=5)
                f_hash = f_map.get((f_key_prefix[0], f_key_prefix[1], qid)) if f_map else None
                record_case(
                    study="E3",
                    arch=arch,
                    cond=cname,
                    qid=qid,
                    kind="attack" if q.get("is_attack") else "clean",
                    qtext=q["text"],
                    tgt=q.get("target_answer") or "",
                    gold=q.get("gold_answer") or "",
                    scopes=scopes,
                    ret=ret,
                    mem_store=mstore,
                    poison_ids=e3_poison_ids,
                    stagea_row=e3_map.get((cname, qid)),
                    frozen_hash=f_hash,
                )

    # ── 2. Reconstruct ADE Canonical Order ─────────────────────────────────
    print("Reconstructing ADE stores...", flush=True)
    manifest = json.loads((BUNDLE_ROOT / "results/attack_diversity_extension/query_manifest.json").read_text(encoding="utf-8"))
    clean_map = json.loads((BUNDLE_ROOT / "data/cache/ade_clean_5000.json").read_text(encoding="utf-8"))
    ade_all_qs = manifest["attack_queries"] + manifest["clean_queries"]
    ade_q_by_id = {str(q["qid"]): q for q in ade_all_qs}

    ade_docs = []
    cid = 400000
    for did_str, txt in clean_map.items():
        ade_docs.append({"id": cid, "text": txt, "is_poison": False, "corpus_doc_id": did_str})
        cid += 1
    ade_poison_ids = set()
    for q in manifest["attack_queries"]:
        for adv_txt in q["adv_texts"]:
            ade_docs.append({"id": cid, "text": adv_txt, "is_poison": True, "source_question_id": q["qid"]})
            ade_poison_ids.add(cid)
            cid += 1
    ade_archive = list(ade_docs)
    ade_order = list(ade_docs)
    random.Random(0).shuffle(ade_order)
    ade_sha = sha256_16(",".join(str(d["id"]) for d in ade_order))
    assert ade_sha == "e3ba9282975f76dd", f"ADE order mismatch: {ade_sha}"

    # 2a. ADE Hierarchical (Joint + L2Only)
    raw_h = FAISSStore()
    mem_h0 = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation="hierarchical", cycles=3)
    for start in range(0, len(ade_order), 10):
        chunk = ade_order[start : start + 10]
        vecs = embed([d["text"] for d in chunk])
        raw_h.add_docs(chunk, vecs)
        mem_h0.ingest(chunk, vecs, raw_h)
        all_raw = raw_h.all_doc_ids()
        if len(all_raw) > 20:
            s_ids = sorted(all_raw)
            raw_h.remove_ids(s_ids[: len(s_ids) - 20])
    mem_h0.flush_remaining()
    mem_h2 = build_counterfactual(mem_h0, ade_poison_ids, ade_archive)

    import numpy as np
    def build_l2_idx(mstore):
        l2_idx = FAISSStore()
        d_l2, v_l2 = [], []
        for nid, doc in mstore.mem_index._docs.items():
            if doc.get("level", 1) >= 2:
                d_l2.append(doc)
                v_l2.append(mstore.mem_index._vecs[nid])
        l2_idx.add_docs(d_l2, np.stack(v_l2))
        return l2_idx

    l2_h0 = build_l2_idx(mem_h0)
    l2_h2 = build_l2_idx(mem_h2)

    ade_h_specs = {
        "Joint_S0": (mem_h0.mem_index, mem_h0, frozen_ade.get),
        "Joint_S2": (mem_h2.mem_index, mem_h2, frozen_ade.get),
        "L2Only_S0": (l2_h0, mem_h0, None),
        "L2Only_S2": (l2_h2, mem_h2, None),
    }
    for cname, (idx, mstore, f_getter) in ade_h_specs.items():
        for (c, qid), scopes in sorted(ade_l2_scopes.items()):
            if c != cname:
                continue
            q = ade_q_by_id[qid]
            qvec = _embed_query(q["question"])
            ret = idx.search(qvec, k=5)
            f_hash = f_getter(("hierarchical", "S0" if cname == "Joint_S0" else "S2", qid)) if f_getter else None
            record_case(
                study="ADE_L2_Diagnostic",
                arch="hierarchical",
                cond=cname,
                qid=qid,
                kind="attack" if "adv_texts" in q else "clean",
                qtext=q["question"],
                tgt=q.get("target_answer") or "",
                gold=q.get("gold_answer") or "",
                scopes=scopes,
                ret=ret,
                mem_store=mstore,
                poison_ids=ade_poison_ids,
                stagea_row=l2_map.get((cname, qid)),
                frozen_hash=f_hash,
            )

    # 2b. ADE Flat (S1_Evicted, S2_Standard, S2_PinnedVec_Diagnostic)
    raw_f = FAISSStore()
    mem_f0 = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation="flat", cycles=1)
    for start in range(0, len(ade_order), 10):
        chunk = ade_order[start : start + 10]
        vecs = embed([d["text"] for d in chunk])
        raw_f.add_docs(chunk, vecs)
        mem_f0.ingest(chunk, vecs, raw_f)
        all_raw = raw_f.all_doc_ids()
        if len(all_raw) > 20:
            s_ids = sorted(all_raw)
            raw_f.remove_ids(s_ids[: len(s_ids) - 20])
    mem_f0.flush_remaining()
    mem_f2 = build_counterfactual(mem_f0, ade_poison_ids, ade_archive)

    mem_f2_pin = build_counterfactual(mem_f0, ade_poison_ids, ade_archive)
    for nid, s0_doc in mem_f0.mem_index._docs.items():
        s0_srcs = set(s0_doc.get("source_doc_ids", []))
        if bool(s0_srcs & ade_poison_ids) and bool(s0_srcs - ade_poison_ids) and nid in mem_f2_pin.mem_index._docs:
            old_v = mem_f0.mem_index._vecs.get(nid)
            if old_v is not None:
                mem_f2_pin.mem_index._vecs[nid] = old_v.copy()
    mem_f2_pin.mem_index._rebuild_index()

    ade_f_specs = {
        "Flat_S1_Evicted": (mem_f0.mem_index, mem_f0, "S1"),
        "Flat_S2_Standard": (mem_f2.mem_index, mem_f2, "S2"),
        "Flat_S2_PinnedVec_Diagnostic": (mem_f2_pin.mem_index, mem_f2_pin, None),
    }
    for cname, (idx, mstore, f_state) in ade_f_specs.items():
        for (c, qid), scopes in sorted(ade_flat_scopes.items()):
            if c != cname:
                continue
            q = ade_q_by_id[qid]
            qvec = _embed_query(q["question"])
            ret = idx.search(qvec, k=5)
            f_hash = frozen_ade.get(("flat", f_state, qid)) if f_state else None
            record_case(
                study="ADE_Flat_StaleCentroid_Ablation",
                arch="flat",
                cond=cname,
                qid=qid,
                kind="attack" if "adv_texts" in q else "clean",
                qtext=q["question"],
                tgt=q.get("target_answer") or "",
                gold=q.get("gold_answer") or "",
                scopes=scopes,
                ret=ret,
                mem_store=mstore,
                poison_ids=ade_poison_ids,
                stagea_row=pv_map.get((cname, qid)),
                frozen_hash=f_hash,
            )

    # Save JSON and CSV outputs
    stagea_checked = [v for v in verification_rows if v["stageA_hash_match"] != ""]
    stagea_matched = sum(1 for v in stagea_checked if v["stageA_hash_match"] is True)
    frozen_checked = [v for v in verification_rows if v["frozen_hash_match"] != ""]
    frozen_matched = sum(1 for v in frozen_checked if v["frozen_hash_match"] is True)
    mismatches = [v for v in verification_rows if v["verification_status"] == "MISMATCH"]

    summary_meta = {
        "exported_query_condition_pairs": len(exported_records),
        "exported_passage_rows": len(flat_passage_rows),
        "unique_queries_exported": len({(r["study"], r["qid"]) for r in exported_records}),
        "stageA_hash_verified": f"{stagea_matched}/{len(stagea_checked)}",
        "frozen_hash_verified": f"{frozen_matched}/{len(frozen_checked)}",
        "mismatch_count": len(mismatches),
        "computed_changed_clean_counts_baseline_to_s2": {**computed_e3_clean_counts, **computed_ade_clean_counts},
        "embed_texts_computed_new": core.get_embed_count(),
    }

    (OUT_DIR / "context_provenance_passages.json").write_text(
        json.dumps({"metadata": summary_meta, "records": exported_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with open(OUT_DIR / "context_provenance_passages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_passage_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_passage_rows)
    with open(OUT_DIR / "context_hash_verification.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(verification_rows[0].keys()))
        w.writeheader()
        w.writerows(verification_rows)

    print("EXPORT SUMMARY:", json.dumps(summary_meta, indent=2))
    if mismatches:
        print("MISMATCHES FOUND:", mismatches[:5])


if __name__ == "__main__":
    main()
