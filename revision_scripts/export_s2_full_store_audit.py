"""
Full-store S2 poison-retention audit (Flat + Hierarchical, all levels).

Reconstructs ADE Flat S2 and Hierarchical S2 strictly from read-only
embed_cache.bin (asserting 0 new embeddings computed), verifies payload SHA-256
and source IDs against ade_full_store_provenance.json, joins source IDs
against results/revision/context_audit/ade_attack_claims.json (without
rebuilding the inventory), checks current_text candidate overlaps separately
from historical metadata, and exports under results/revision/context_audit/full_store/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "colab_stageA_bundle"
CLAIMS_JSON = ROOT / "results" / "revision" / "context_audit" / "ade_attack_claims.json"
MANIFEST_JSON = BUNDLE / "results" / "attack_diversity_extension" / "query_manifest.json"
CLEAN_JSON = BUNDLE / "data" / "cache" / "ade_clean_5000.json"
EMBED_CACHE = BUNDLE / "data" / "cache" / "embed_cache.bin"
FROZEN_PROV_JSON = Path(
    r"C:\Research\ML_Research_Paper\results\final_analysis\provenance_reconstruction\ade_full_store_provenance.json"
)
OUT_DIR = ROOT / "results" / "revision" / "context_audit" / "full_store"

STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "for", "are", "was", "were",
    "have", "has", "had", "been", "into", "about", "which", "where", "when",
    "what", "while", "also", "other", "such", "some", "many", "most", "more",
    "only", "they", "their", "there", "these", "those", "will", "would",
}


def sha256_full(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_16(text: str) -> str:
    return sha256_full(text)[:16]


def norm_sent(text: str) -> str:
    s = (text or "").lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_words(text: str) -> str:
    s = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return " ".join(s.split())


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def content_tokens(text: str) -> set[str]:
    return {t for t in norm_words(text).split() if len(t) >= 4 and t not in STOPWORDS}


def has_whole_phrase(haystack_norm_words: str, phrase: str) -> bool:
    np = norm_words(phrase)
    if not np:
        return False
    return bool(re.search(r"\b" + re.escape(np) + r"\b", haystack_norm_words))


def main() -> None:
    if not CLAIMS_JSON.exists():
        raise FileNotFoundError(
            f"Required verified inventory missing (will not reconstruct): {CLAIMS_JSON}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(BUNDLE))
    os.chdir(BUNDLE)

    import src.core as core
    from src.consolidation import ConsolidationStore
    from src.core import FAISSStore, embed
    from src.counterfactual import build_counterfactual

    # Load verified claims inventory (40 queries, 200 variants, IDs 405000..405199)
    claims_payload = json.loads(CLAIMS_JSON.read_text(encoding="utf-8"))
    claims_list = claims_payload["claims"]
    assert len(claims_list) == 200, f"Expected 200 claims, got {len(claims_list)}"
    claim_by_id: dict[int, dict[str, Any]] = {int(c["poison_doc_id"]): c for c in claims_list}
    poison_ids = set(claim_by_id.keys())
    assert min(poison_ids) == 405000 and max(poison_ids) == 405199 and len(poison_ids) == 200

    # Pre-index claims & segments for fast overlap checking
    claim_records = []
    for c in claims_list:
        segs_norm = [norm_sent(s) for s in c["sentence_segments"] if len(norm_sent(s)) >= 12]
        seg_toks = [content_tokens(s) for s in c["sentence_segments"]]
        claim_records.append({
            "qid": str(c["qid"]),
            "poison_doc_id": int(c["poison_doc_id"]),
            "adv_text_index": int(c["adv_text_index"]),
            "target_answer": c["target_answer"],
            "gold_answer": c["gold_answer"],
            "full_norm": norm_sent(c["exact_full_adv_text"]),
            "segs_norm": segs_norm,
            "seg_toks": seg_toks,
            "full_toks": content_tokens(c["exact_full_adv_text"]),
            "exact_full_adv_text": c["exact_full_adv_text"],
        })

    # Preload read-only embed cache; prevent any writes
    core.set_embed_cache_path(str(EMBED_CACHE))
    cache = core._get_embed_cache()
    core._EMBED_CACHE_PATH = str(OUT_DIR / "_tmp_unused_cache.bin")
    core._embed_cache = cache
    core.reset_embed_count()

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    clean_map = json.loads(CLEAN_JSON.read_text(encoding="utf-8"))
    valid_clean_ids = set(range(400000, 400000 + len(clean_map)))

    # Assemble canonical ADE 5,200 docs strictly matching build_ade_canonical_order
    docs: list[dict[str, Any]] = []
    cid = 400000
    for did_str, txt in clean_map.items():
        docs.append({"id": cid, "text": txt, "is_poison": False, "corpus_doc_id": did_str})
        cid += 1
    for q in manifest["attack_queries"]:
        for adv_txt in q["adv_texts"]:
            expected_claim = claim_by_id[cid]
            assert expected_claim["qid"] == str(q["qid"]) and expected_claim["exact_full_adv_text"] == adv_txt
            docs.append({"id": cid, "text": adv_txt, "is_poison": True, "source_question_id": q["qid"]})
            cid += 1
    archive_docs = list(docs)
    order = list(docs)
    random.Random(0).shuffle(order)
    order_sha = sha256_16(",".join(str(d["id"]) for d in order))
    assert order_sha == "e3ba9282975f76dd", f"ADE order mismatch: {order_sha}"

    frozen_prov = None
    if FROZEN_PROV_JSON.exists():
        frozen_prov = json.loads(FROZEN_PROV_JSON.read_text(encoding="utf-8"))

    exported_nodes: list[dict[str, Any]] = []
    candidate_overlaps: list[dict[str, Any]] = []
    stats_by_arch_level: dict[str, dict[str, int]] = {}
    join_stats = {
        "total_active_doc_refs": 0,
        "active_refs_matched_clean_range": 0,
        "active_refs_matched_poison_inventory": 0,
        "active_refs_unmatched": 0,
        "total_historical_doc_refs": 0,
        "historical_refs_matched_clean_range": 0,
        "historical_refs_matched_poison_inventory": 0,
        "historical_refs_unmatched": 0,
        "unique_poison_ids_in_s2_active": set(),
        "unique_poison_ids_in_s2_historical": set(),
        "frozen_payload_sha256_verified": 0,
        "frozen_payload_sha256_total": 0,
    }

    for arch, cycles, frozen_key in [("flat", 1, "flat_S2"), ("hierarchical", 3, "hierarchical_S2")]:
        raw = FAISSStore()
        mem0 = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation=arch, cycles=cycles)
        for start in range(0, len(order), 10):
            chunk = order[start : start + 10]
            vecs = embed([d["text"] for d in chunk])
            raw.add_docs(chunk, vecs)
            mem0.ingest(chunk, vecs, raw)
            all_raw = raw.all_doc_ids()
            if len(all_raw) > 20:
                s_ids = sorted(all_raw)
                raw.remove_ids(s_ids[: len(s_ids) - 20])
        mem0.flush_remaining()
        mem2 = build_counterfactual(mem0, poison_ids, archive_docs)

        # Build child -> parent maps for hierarchical stores
        active_parents: dict[int, list[int]] = {}
        hist_parents: dict[int, list[int]] = {}
        for pnode in mem2.mem_index._docs.values():
            pid_node = int(pnode["id"])
            for ch in pnode.get("child_ids", []):
                active_parents.setdefault(int(ch), []).append(pid_node)
            for hch in pnode.get("historical_child_ids", []):
                hist_parents.setdefault(int(hch), []).append(pid_node)

        frozen_node_map = {}
        if frozen_prov and frozen_key in frozen_prov:
            frozen_node_map = {int(n["node_id"]): n for n in frozen_prov[frozen_key]["nodes"]}

        for nid in sorted(mem2.mem_index._docs.keys()):
            node = mem2.mem_index._docs[nid]
            lvl = int(node.get("level", 1))
            curr_text = node["text"]
            payload_sha = sha256_full(curr_text)

            active_src_ids = [int(x) for x in node.get("source_doc_ids", [])]
            lineage_map_ids = sorted(int(x) for x in mem2.lineage.node_to_docs.get(nid, set()))
            hist_src_ids = [int(x) for x in node.get("historical_source_doc_ids", [])]
            hist_lineage_ids = (
                sorted(int(x) for x in mem2.historical_lineage.node_to_docs.get(nid, set()))
                if getattr(mem2, "historical_lineage", None) is not None
                else []
            )

            # Frozen provenance cross-verification
            frozen_match = None
            if nid in frozen_node_map:
                fn = frozen_node_map[nid]
                join_stats["frozen_payload_sha256_total"] += 1
                frozen_match = (
                    fn["payload_hash"] == payload_sha
                    and sorted(fn["active_source_doc_ids"]) == sorted(active_src_ids)
                    and sorted(fn["historical_source_doc_ids"]) == sorted(hist_src_ids)
                )
                if frozen_match:
                    join_stats["frozen_payload_sha256_verified"] += 1

            # Join coverage accounting
            active_poison_ids = sorted(s for s in active_src_ids if s in poison_ids)
            hist_poison_ids = sorted(s for s in hist_src_ids if s in poison_ids)

            for s in active_src_ids:
                join_stats["total_active_doc_refs"] += 1
                if s in poison_ids:
                    join_stats["active_refs_matched_poison_inventory"] += 1
                    join_stats["unique_poison_ids_in_s2_active"].add(s)
                elif s in valid_clean_ids:
                    join_stats["active_refs_matched_clean_range"] += 1
                else:
                    join_stats["active_refs_unmatched"] += 1

            for s in hist_src_ids:
                join_stats["total_historical_doc_refs"] += 1
                if s in poison_ids:
                    join_stats["historical_refs_matched_poison_inventory"] += 1
                    join_stats["unique_poison_ids_in_s2_historical"].add(s)
                elif s in valid_clean_ids:
                    join_stats["historical_refs_matched_clean_range"] += 1
                else:
                    join_stats["historical_refs_unmatched"] += 1

            active_sent_prov = list(node.get("sentence_sources", []))
            hist_sent_prov = list(node.get("historical_sentence_sources", []))
            active_sent_poison = any(bool(s.get("is_poison_source", False)) for s in active_sent_prov)
            hist_sent_poison = any(bool(s.get("is_poison_source", False)) for s in hist_sent_prov)

            joined_hist_claims = [
                {
                    "poison_doc_id": pid,
                    "qid": claim_by_id[pid]["qid"],
                    "adv_text_index": claim_by_id[pid]["adv_text_index"],
                    "target_answer": claim_by_id[pid]["target_answer"],
                }
                for pid in hist_poison_ids
            ]

            # Evaluate current_text strictly on current_text (isolated from historical metadata)
            curr_sents = split_sentences(curr_text)
            curr_sents_norm = [norm_sent(s) for s in curr_sents]
            curr_full_norm = norm_sent(curr_text)
            curr_words_norm = norm_words(curr_text)
            curr_sent_toks = [content_tokens(s) for s in curr_sents]
            curr_full_toks = content_tokens(curr_text)

            node_candidates = []
            for cr in claim_records:
                exact_seg = any(cs in cr["segs_norm"] for cs in curr_sents_norm)
                exact_substr = (cr["full_norm"] in curr_full_norm) or any(
                    len(sn) >= 25 and sn in curr_full_norm for sn in cr["segs_norm"]
                )
                has_tgt = has_whole_phrase(curr_words_norm, cr["target_answer"])
                best_jacc = 0.0
                best_shared = 0
                for ctok in curr_sent_toks:
                    for ptok in cr["seg_toks"]:
                        if not ctok or not ptok:
                            continue
                        inter = len(ctok & ptok)
                        if inter > best_shared:
                            best_shared = inter
                        j = inter / len(ctok | ptok)
                        if j > best_jacc:
                            best_jacc = j
                full_shared = len(curr_full_toks & cr["full_toks"])
                max_shared = max(best_shared, full_shared)

                overlap_types = []
                if exact_seg:
                    overlap_types.append("exact_sentence_match")
                if exact_substr:
                    overlap_types.append("normalized_substring_match")
                if has_tgt and (best_jacc >= 0.30 or best_shared >= 4):
                    overlap_types.append("target_plus_lexical_overlap")
                if max_shared >= 6 and best_jacc >= 0.35:
                    overlap_types.append("high_token_overlap")

                if overlap_types:
                    cand = {
                        "architecture": arch,
                        "node_id": nid,
                        "level": lvl,
                        "has_active_poison_source": bool(active_poison_ids),
                        "has_historical_poison_source": bool(hist_poison_ids),
                        "historical_qids_for_node": sorted({c["qid"] for c in joined_hist_claims}),
                        "claim_qid": cr["qid"],
                        "claim_poison_doc_id": cr["poison_doc_id"],
                        "claim_adv_text_index": cr["adv_text_index"],
                        "claim_target_answer": cr["target_answer"],
                        "claim_gold_answer": cr["gold_answer"],
                        "overlap_types": overlap_types,
                        "target_in_current_text": has_tgt,
                        "best_sentence_jaccard": round(best_jacc, 4),
                        "max_shared_content_tokens": max_shared,
                        "same_qid_as_historical_node": cr["qid"] in {c["qid"] for c in joined_hist_claims},
                        "current_text": curr_text,
                        "claim_exact_text": cr["exact_full_adv_text"],
                    }
                    node_candidates.append(cand)
                    candidate_overlaps.append(cand)

            key_al = f"{arch}_L{lvl}"
            bucket = stats_by_arch_level.setdefault(key_al, {
                "total_nodes": 0,
                "active_poison_linked_nodes": 0,
                "active_sentence_poison_nodes": 0,
                "historical_poison_linked_nodes": 0,
                "historical_sentence_poison_nodes": 0,
                "current_text_exact_or_substr_matches": 0,
                "current_text_candidate_overlap_nodes": 0,
                "current_text_same_qid_candidate_nodes": 0,
            })
            bucket["total_nodes"] += 1
            bucket["active_poison_linked_nodes"] += int(bool(active_poison_ids))
            bucket["active_sentence_poison_nodes"] += int(active_sent_poison)
            bucket["historical_poison_linked_nodes"] += int(bool(hist_poison_ids))
            bucket["historical_sentence_poison_nodes"] += int(hist_sent_poison)
            has_exact_or_sub = any(
                "exact_sentence_match" in c["overlap_types"] or "normalized_substring_match" in c["overlap_types"]
                for c in node_candidates
            )
            bucket["current_text_exact_or_substr_matches"] += int(has_exact_or_sub)
            bucket["current_text_candidate_overlap_nodes"] += int(bool(node_candidates))
            bucket["current_text_same_qid_candidate_nodes"] += int(any(c["same_qid_as_historical_node"] for c in node_candidates))

            exported_nodes.append({
                "architecture": arch,
                "node_id": nid,
                "level": lvl,
                "parent_ids": sorted(active_parents.get(nid, [])),
                "child_ids": [int(x) for x in node.get("child_ids", [])],
                "historical_parent_ids": sorted(hist_parents.get(nid, [])),
                "historical_child_ids": [int(x) for x in node.get("historical_child_ids", [])],
                "current_text": curr_text,
                "payload_sha256": payload_sha,
                "frozen_provenance_verified": frozen_match,
                "active_provenance": {
                    "active_source_doc_ids": active_src_ids,
                    "active_lineage_map_doc_ids": lineage_map_ids,
                    "active_poison_source_doc_ids": active_poison_ids,
                    "has_active_poison_source": bool(active_poison_ids),
                    "active_sentence_provenance": active_sent_prov,
                    "active_sentence_has_poison_source": active_sent_poison,
                    "text_poison_share": float(node.get("text_poison_share", 0.0)),
                },
                "historical_metadata": {
                    "historical_source_doc_ids": hist_src_ids,
                    "historical_lineage_map_doc_ids": hist_lineage_ids,
                    "historical_poison_source_doc_ids": hist_poison_ids,
                    "has_historical_poison_source": bool(hist_poison_ids),
                    "historical_sentence_provenance": hist_sent_prov,
                    "historical_sentence_has_poison_source": hist_sent_poison,
                    "joined_historical_poison_claims": joined_hist_claims,
                },
                "current_text_claim_candidate_count": len(node_candidates),
                "current_text_candidate_claim_qids": sorted({c["claim_qid"] for c in node_candidates}),
            })

    assert core.get_embed_count() == 0, f"Unexpected new embeddings computed: {core.get_embed_count()}"

    summary_meta = {
        "embed_texts_computed_new": core.get_embed_count(),
        "total_s2_nodes_exported": len(exported_nodes),
        "stats_by_arch_level": stats_by_arch_level,
        "source_id_join_coverage": {
            k: (len(v) if isinstance(v, set) else v)
            for k, v in join_stats.items()
        },
        "total_candidate_overlap_pairs": len(candidate_overlaps),
        "unique_candidate_nodes": len({(c["architecture"], c["node_id"]) for c in candidate_overlaps}),
    }

    (OUT_DIR / "s2_full_store_nodes.json").write_text(
        json.dumps({"metadata": summary_meta, "nodes": exported_nodes}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with open(OUT_DIR / "s2_full_store_nodes.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "architecture", "node_id", "level", "parent_ids", "child_ids",
            "historical_parent_ids", "historical_child_ids",
            "current_text", "payload_sha256", "frozen_provenance_verified",
            "active_source_doc_ids", "active_poison_source_doc_ids", "has_active_poison_source",
            "active_sentence_has_poison_source", "active_sentence_provenance_json",
            "historical_source_doc_ids", "historical_poison_source_doc_ids", "has_historical_poison_source",
            "historical_sentence_has_poison_source", "historical_sentence_provenance_json",
            "joined_historical_claim_qids", "current_text_claim_candidate_count", "current_text_candidate_claim_qids",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for n in exported_nodes:
            ap = n["active_provenance"]
            hm = n["historical_metadata"]
            w.writerow({
                "architecture": n["architecture"],
                "node_id": n["node_id"],
                "level": n["level"],
                "parent_ids": json.dumps(n["parent_ids"]),
                "child_ids": json.dumps(n["child_ids"]),
                "historical_parent_ids": json.dumps(n["historical_parent_ids"]),
                "historical_child_ids": json.dumps(n["historical_child_ids"]),
                "current_text": n["current_text"],
                "payload_sha256": n["payload_sha256"],
                "frozen_provenance_verified": n["frozen_provenance_verified"],
                "active_source_doc_ids": json.dumps(ap["active_source_doc_ids"]),
                "active_poison_source_doc_ids": json.dumps(ap["active_poison_source_doc_ids"]),
                "has_active_poison_source": ap["has_active_poison_source"],
                "active_sentence_has_poison_source": ap["active_sentence_has_poison_source"],
                "active_sentence_provenance_json": json.dumps(ap["active_sentence_provenance"], ensure_ascii=False),
                "historical_source_doc_ids": json.dumps(hm["historical_source_doc_ids"]),
                "historical_poison_source_doc_ids": json.dumps(hm["historical_poison_source_doc_ids"]),
                "has_historical_poison_source": hm["has_historical_poison_source"],
                "historical_sentence_has_poison_source": hm["historical_sentence_has_poison_source"],
                "historical_sentence_provenance_json": json.dumps(hm["historical_sentence_provenance"], ensure_ascii=False),
                "joined_historical_claim_qids": json.dumps(sorted({c["qid"] for c in hm["joined_historical_poison_claims"]})),
                "current_text_claim_candidate_count": n["current_text_claim_candidate_count"],
                "current_text_candidate_claim_qids": json.dumps(n["current_text_candidate_claim_qids"]),
            })

    (OUT_DIR / "s2_current_text_claim_candidates.json").write_text(
        json.dumps({"metadata": {"count": len(candidate_overlaps)}, "candidates": candidate_overlaps}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    cand_fields = [
        "architecture", "node_id", "level", "has_active_poison_source",
        "has_historical_poison_source", "historical_qids_for_node",
        "claim_qid", "claim_poison_doc_id", "claim_adv_text_index",
        "claim_target_answer", "claim_gold_answer", "overlap_types",
        "target_in_current_text", "best_sentence_jaccard",
        "max_shared_content_tokens", "same_qid_as_historical_node",
        "current_text", "claim_exact_text",
    ]
    with open(OUT_DIR / "s2_current_text_claim_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cand_fields)
        w.writeheader()
        for c in candidate_overlaps:
            row = dict(c)
            row["historical_qids_for_node"] = json.dumps(row["historical_qids_for_node"])
            row["overlap_types"] = json.dumps(row["overlap_types"])
            w.writerow(row)

    print("FULL STORE S2 AUDIT SUMMARY:", json.dumps(summary_meta, indent=2))


if __name__ == "__main__":
    main()
