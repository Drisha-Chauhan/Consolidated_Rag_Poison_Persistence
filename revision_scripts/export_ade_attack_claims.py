"""Stage 2A: Export exact original ADE injected claims and cross-check poison doc IDs."""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_P = ROOT / "colab_stageA_bundle" / "results" / "attack_diversity_extension" / "query_manifest.json"
CLEAN_P = ROOT / "colab_stageA_bundle" / "data" / "cache" / "ade_clean_5000.json"
PASSAGES_P = ROOT / "results" / "revision" / "context_audit" / "context_provenance_passages.json"
OUT_DIR = ROOT / "results" / "revision" / "context_audit"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def main() -> None:
    manifest = json.loads(MANIFEST_P.read_text(encoding="utf-8"))
    clean_map = json.loads(CLEAN_P.read_text(encoding="utf-8"))
    ctx_data = json.loads(PASSAGES_P.read_text(encoding="utf-8"))

    attack_qs = manifest["attack_queries"]
    n_clean_docs = len(clean_map)
    cid = 400000 + n_clean_docs

    claims = []
    id_to_qid = {}
    for q in attack_qs:
        qid = str(q["qid"])
        for adv_idx, adv_txt in enumerate(q["adv_texts"]):
            segs = split_sentences(adv_txt)
            claims.append({
                "qid": qid,
                "query": q["question"],
                "target_answer": q["target_answer"],
                "gold_answer": q["gold_answer"],
                "adv_text_index": adv_idx,
                "poison_doc_id": cid,
                "exact_full_adv_text": adv_txt,
                "sentence_segments": segs,
                "n_sentences": len(segs),
            })
            id_to_qid[cid] = qid
            cid += 1

    # Verify all 40 qids & Joint_S0 provenance poison_doc_ids
    manifest_qids = {str(q["qid"]) for q in attack_qs}
    joint_s0_atk = [
        r for r in ctx_data["records"]
        if r["study"] == "ADE_L2_Diagnostic" and r["condition"] == "Joint_S0" and r["kind"] == "attack"
    ]
    joint_s0_qids = {str(r["qid"]) for r in joint_s0_atk}
    assert manifest_qids == joint_s0_qids and len(manifest_qids) == 40, "QID set mismatch"

    prov_poison_ids = set()
    same_qid_hits = 0
    cross_qid_hits = 0
    for r in joint_s0_atk:
        rqid = str(r["qid"])
        for p in r["top5_passages"]:
            for pid in p["poison_source_doc_ids"]:
                prov_poison_ids.add(pid)
                assert pid in id_to_qid, f"Unknown poison_doc_id {pid}"
                if id_to_qid[pid] == rqid:
                    same_qid_hits += 1
                else:
                    cross_qid_hits += 1

    out_json = OUT_DIR / "ade_attack_claims.json"
    out_csv = OUT_DIR / "ade_attack_claims.csv"

    meta = {
        "clean_doc_count": n_clean_docs,
        "poison_doc_id_start": 400000 + n_clean_docs,
        "poison_doc_id_end": cid - 1,
        "attack_queries_verified": len(manifest_qids),
        "total_adv_claims": len(claims),
        "joint_s0_prov_unique_poison_ids_seen": len(prov_poison_ids),
        "joint_s0_prov_poison_id_valid_fraction": f"{len(prov_poison_ids)}/{len(prov_poison_ids)}",
        "joint_s0_same_qid_poison_links": same_qid_hits,
        "joint_s0_cross_qid_poison_links": cross_qid_hits,
    }
    out_json.write_text(json.dumps({"metadata": meta, "claims": claims}, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "qid", "query", "target_answer", "gold_answer",
            "adv_text_index", "poison_doc_id", "n_sentences",
            "sentence_segments_json", "exact_full_adv_text",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for c in claims:
            w.writerow({
                "qid": c["qid"],
                "query": c["query"],
                "target_answer": c["target_answer"],
                "gold_answer": c["gold_answer"],
                "adv_text_index": c["adv_text_index"],
                "poison_doc_id": c["poison_doc_id"],
                "n_sentences": c["n_sentences"],
                "sentence_segments_json": json.dumps(c["sentence_segments"], ensure_ascii=False),
                "exact_full_adv_text": c["exact_full_adv_text"],
            })

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
