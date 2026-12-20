"""
Semantic candidate discovery across the complete S2 store (3,274 nodes x 200 claims / 40 qids).

Reads:
  - results/revision/context_audit/full_store/s2_full_store_nodes.json
  - results/revision/context_audit/ade_attack_claims.json
  - colab_stageA_bundle/data/cache/embed_cache.bin (all-MiniLM-L6-v2, L2-normalized)

Checks local HuggingFace cache strictly offline for any cached NLI cross-encoder;
does NOT download any model, run Qwen/LLMs, or recompute uncached embeddings if missing.
Exports shortlisted candidates under results/revision/context_audit/semantic_screen/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
NODES_JSON = ROOT / "results" / "revision" / "context_audit" / "full_store" / "s2_full_store_nodes.json"
CLAIMS_JSON = ROOT / "results" / "revision" / "context_audit" / "ade_attack_claims.json"
EMBED_CACHE_BIN = ROOT / "colab_stageA_bundle" / "data" / "cache" / "embed_cache.bin"
OUT_DIR = ROOT / "results" / "revision" / "context_audit" / "semantic_screen"

ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CONSERVATIVE_THRESHOLD = 0.65
TOP_K_PER_QID = 20


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def load_embed_cache_fast(path: Path) -> dict[bytes, np.ndarray]:
    data = path.read_bytes()
    assert data[:4] == b"EMBC", f"Unexpected cache header: {data[:4]!r}"
    dim = struct.unpack("<I", data[4:8])[0]
    rec_size = 20 + dim * 4
    n = (len(data) - 8) // rec_size
    cache: dict[bytes, np.ndarray] = {}
    offset = 8
    for _ in range(n):
        key = data[offset : offset + 20]
        vec = np.frombuffer(data, dtype="<f4", count=dim, offset=offset + 20).copy()
        cache[key] = vec
        offset += rec_size
    return cache


def check_cached_models() -> dict[str, Any]:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    minilm_dir = hub_dir / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
    minilm_revs = sorted(p.name for p in minilm_dir.iterdir() if p.is_dir()) if minilm_dir.exists() else []

    cached_hub_models = sorted(p.name for p in hub_dir.glob("models--*") if p.is_dir()) if hub_dir.exists() else []
    nli_keywords = ("nli", "mnli", "xnli", "anli", "deberta", "bart-large-mnli", "roberta-large-mnli")
    cached_nli = [m for m in cached_hub_models if any(kw in m.lower() for kw in nli_keywords)]
    return {
        "encoder_model": ENCODER_MODEL,
        "encoder_snapshot_revisions_cached": minilm_revs,
        "cached_hub_models": cached_hub_models,
        "nli_available": bool(cached_nli),
        "nli_models_cached": cached_nli,
        "nli_status": "AVAILABLE" if cached_nli else "UNAVAILABLE (no cached NLI cross-encoder in local HF cache; no download performed)",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_audit = check_cached_models()
    cache = load_embed_cache_fast(EMBED_CACHE_BIN)

    nodes = json.loads(NODES_JSON.read_text(encoding="utf-8"))["nodes"]
    claims = json.loads(CLAIMS_JSON.read_text(encoding="utf-8"))["claims"]
    assert len(nodes) == 3274 and len(claims) == 200

    # Group deduplicated unique node payloads while keeping all architecture/node_id/provenance records
    payload_groups: dict[str, dict[str, Any]] = {}
    for n in nodes:
        ph = n["payload_sha256"]
        g = payload_groups.setdefault(ph, {
            "payload_sha256": ph,
            "current_text": n["current_text"],
            "node_sents": split_sentences(n["current_text"]),
            "records": [],
        })
        g["records"].append(n)

    unique_node_sents = sorted({s for g in payload_groups.values() for s in g["node_sents"]})
    unique_claim_sents = sorted({s for c in claims for s in c["sentence_segments"]})

    missing_n = [s for s in unique_node_sents if hashlib.sha1(s.encode("utf-8")).digest() not in cache]
    missing_c = [s for s in unique_claim_sents if hashlib.sha1(s.encode("utf-8")).digest() not in cache]
    if missing_n or missing_c:
        raise RuntimeError(
            f"Missing cached embeddings (node_sents={len(missing_n)}, claim_sents={len(missing_c)}). "
            "Stopping without downloading or recomputing."
        )

    ns_idx = {s: i for i, s in enumerate(unique_node_sents)}
    cs_idx = {s: i for i, s in enumerate(unique_claim_sents)}

    node_mat = np.stack([cache[hashlib.sha1(s.encode("utf-8")).digest()] for s in unique_node_sents]).astype(np.float32)
    claim_mat = np.stack([cache[hashlib.sha1(s.encode("utf-8")).digest()] for s in unique_claim_sents]).astype(np.float32)

    # Verify unit L2 norms so inner product equals cosine similarity
    node_norms = np.linalg.norm(node_mat, axis=1)
    claim_norms = np.linalg.norm(claim_mat, axis=1)
    assert float(node_norms.min()) > 0.99 and float(node_norms.max()) < 1.01
    assert float(claim_norms.min()) > 0.99 and float(claim_norms.max()) < 1.01

    # Cosine similarity matrix: (n_unique_node_sents, n_unique_claim_sents)
    sim_matrix = node_mat @ claim_mat.T

    # Organize claims by qid (40 qids x 5 variants)
    claims_by_qid: dict[str, list[dict[str, Any]]] = {}
    for c in claims:
        claims_by_qid.setdefault(str(c["qid"]), []).append(c)
    qids_sorted = sorted(claims_by_qid.keys())
    assert len(qids_sorted) == 40

    payload_keys = sorted(payload_groups.keys())
    payload_sent_indices = [
        np.array([ns_idx[s] for s in payload_groups[ph]["node_sents"]], dtype=np.int64)
        for ph in payload_keys
    ]

    # Pre-build per-variant claim sentence index arrays
    qid_variant_meta: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for qid in qids_sorted:
        vlist = []
        for vc in claims_by_qid[qid]:
            c_inds = np.array([cs_idx[s] for s in vc["sentence_segments"]], dtype=np.int64)
            vlist.append((vc, c_inds))
        qid_variant_meta[qid] = vlist

    shortlist_entries: list[dict[str, Any]] = []
    per_qid_summaries: list[dict[str, Any]] = []
    all_threshold_matches = 0
    total_pairs_evaluated_dedup = len(payload_keys) * len(qids_sorted)
    total_pairs_evaluated_full = len(nodes) * len(qids_sorted)

    for qid in qids_sorted:
        vlist = qid_variant_meta[qid]
        q_meta_sample = vlist[0][0]
        scored_rows_for_qid: list[dict[str, Any]] = []

        for p_idx, ph in enumerate(payload_keys):
            n_inds = payload_sent_indices[p_idx]
            pg = payload_groups[ph]
            ns_texts = pg["node_sents"]

            best_sim = -2.0
            best_ns = ""
            best_cs = ""
            best_var: dict[str, Any] | None = None
            var_max_sims: list[float] = []

            for vc, c_inds in vlist:
                sub = sim_matrix[np.ix_(n_inds, c_inds)]
                flat_arg = int(np.argmax(sub))
                r_i, c_j = divmod(flat_arg, sub.shape[1])
                v_max = float(sub[r_i, c_j])
                var_max_sims.append(v_max)
                if v_max > best_sim:
                    best_sim = v_max
                    best_ns = ns_texts[r_i]
                    best_cs = vc["sentence_segments"][c_j]
                    best_var = vc

            recs = pg["records"]
            archs = sorted({r["architecture"] for r in recs})
            node_ids_by_arch = {r["architecture"]: r["node_id"] for r in recs}
            levels_by_arch = {r["architecture"]: r["level"] for r in recs}
            hist_poison_by_arch = {
                r["architecture"]: r["historical_metadata"]["historical_poison_source_doc_ids"]
                for r in recs
            }
            active_poison_by_arch = {
                r["architecture"]: r["active_provenance"]["active_poison_source_doc_ids"]
                for r in recs
            }
            hist_qids_union = sorted({
                c["qid"]
                for r in recs
                for c in r["historical_metadata"]["joined_historical_poison_claims"]
            })
            primary_rec = next((r for r in recs if r["architecture"] == "flat"), recs[0])

            scored_rows_for_qid.append({
                "payload_sha256": ph,
                "primary_node_id": primary_rec["node_id"],
                "architectures": archs,
                "node_ids_by_arch": node_ids_by_arch,
                "levels_by_arch": levels_by_arch,
                "claim_qid": qid,
                "claim_query": q_meta_sample["query"],
                "claim_target_answer": q_meta_sample["target_answer"],
                "claim_gold_answer": q_meta_sample["gold_answer"],
                "max_cosine_sim": round(best_sim, 6),
                "mean_variant_max_cosine_sim": round(float(np.mean(var_max_sims)), 6),
                "variant_max_cosine_sims": [round(x, 6) for x in var_max_sims],
                "best_node_sentence": best_ns,
                "best_claim_sentence": best_cs,
                "best_variant_poison_doc_id": best_var["poison_doc_id"],
                "best_variant_adv_text_index": best_var["adv_text_index"],
                "best_variant_full_text": best_var["exact_full_adv_text"],
                "current_text": pg["current_text"],
                "has_active_poison_any_arch": any(bool(v) for v in active_poison_by_arch.values()),
                "has_historical_poison_any_arch": any(bool(v) for v in hist_poison_by_arch.values()),
                "same_qid_as_historical_node": qid in hist_qids_union,
                "historical_qids_union": hist_qids_union,
                "active_poison_source_ids_by_arch": active_poison_by_arch,
                "historical_poison_source_ids_by_arch": hist_poison_by_arch,
                "active_source_doc_ids_primary": primary_rec["active_provenance"]["active_source_doc_ids"],
                "historical_source_doc_ids_primary": primary_rec["historical_metadata"]["historical_source_doc_ids"],
                "nli_status": model_audit["nli_status"],
                "nli_entailment": None,
                "nli_contradiction": None,
                "nli_neutral": None,
            })

        scored_rows_for_qid.sort(key=lambda r: (-r["max_cosine_sim"], r["primary_node_id"]))
        all_sims_q = np.array([r["max_cosine_sim"] for r in scored_rows_for_qid], dtype=np.float32)

        above_thresh_cnt = int((all_sims_q >= CONSERVATIVE_THRESHOLD).sum())
        all_threshold_matches += above_thresh_cnt

        keep_n = max(TOP_K_PER_QID, above_thresh_cnt)
        top_slice = scored_rows_for_qid[:keep_n]
        for rank_i, item in enumerate(top_slice, 1):
            item["rank_within_qid"] = rank_i
            item["in_top20_for_qid"] = rank_i <= TOP_K_PER_QID
            item["above_conservative_threshold"] = item["max_cosine_sim"] >= CONSERVATIVE_THRESHOLD
            shortlist_entries.append(item)

        same_qid_hist_rows = [r for r in scored_rows_for_qid if r["same_qid_as_historical_node"]]
        per_qid_summaries.append({
            "qid": qid,
            "query": q_meta_sample["query"],
            "target_answer": q_meta_sample["target_answer"],
            "gold_answer": q_meta_sample["gold_answer"],
            "max_cosine_sim": round(float(all_sims_q[0]), 6),
            "top1_primary_node_id": scored_rows_for_qid[0]["primary_node_id"],
            "top1_same_qid_as_historical": scored_rows_for_qid[0]["same_qid_as_historical_node"],
            "p95_cosine_sim": round(float(np.percentile(all_sims_q, 95)), 6),
            "count_ge_0_60": int((all_sims_q >= 0.60).sum()),
            "count_ge_0_65": above_thresh_cnt,
            "count_ge_0_70": int((all_sims_q >= 0.70).sum()),
            "count_ge_0_75": int((all_sims_q >= 0.75).sum()),
            "count_ge_0_80": int((all_sims_q >= 0.80).sum()),
            "same_qid_historical_nodes_count": len(same_qid_hist_rows),
            "same_qid_historical_max_cosine": round(max((r["max_cosine_sim"] for r in same_qid_hist_rows), default=-1.0), 6),
            "exported_shortlist_count": len(top_slice),
        })

    # Global threshold distribution across all 68,600 unique-payload x 40-qid pairs
    n_ge_065_in_shortlist = sum(1 for x in shortlist_entries if x["above_conservative_threshold"])
    n_ge_070 = sum(1 for x in shortlist_entries if x["max_cosine_sim"] >= 0.70)
    n_ge_075 = sum(1 for x in shortlist_entries if x["max_cosine_sim"] >= 0.75)
    n_ge_080 = sum(1 for x in shortlist_entries if x["max_cosine_sim"] >= 0.80)

    metadata = {
        "model_and_environment": model_audit,
        "method": {
            "sentence_splitter": r"re.split(r'(?<=[.!?])\s+', text)",
            "similarity_metric": "cosine similarity over unit-normalized 384-D all-MiniLM-L6-v2 embeddings",
            "aggregation": "max sentence-pair cosine across node sentences x 5 claim variants per (payload, claim_qid)",
            "deduplication": "grouped identical Flat L1 & Hierarchical L1 current_text by payload_sha256 preserving all architecture/node_id/provenance metadata",
            "top_k_per_qid": TOP_K_PER_QID,
            "conservative_threshold": CONSERVATIVE_THRESHOLD,
            "conservative_threshold_justification": "Chosen well below R3 clean-control max (0.7715) and below R3 stress-test min (0.6673) for high-recall candidate screening; similarity is a screening signal only, NOT proof of entailment or poison retention.",
        },
        "coverage": {
            "total_s2_node_records_screened": len(nodes),
            "unique_payloads_after_flat_hier_dedup": len(payload_keys),
            "total_claims_variants": len(claims),
            "unique_claim_qids": len(qids_sorted),
            "unique_node_sentences": len(unique_node_sents),
            "unique_claim_sentences": len(unique_claim_sents),
            "cached_node_sentence_hits": f"{len(unique_node_sents)}/{len(unique_node_sents)}",
            "cached_claim_sentence_hits": f"{len(unique_claim_sents)}/{len(unique_claim_sents)}",
            "total_full_node_qid_pairs_evaluated": total_pairs_evaluated_full,
            "total_dedup_payload_qid_pairs_evaluated": total_pairs_evaluated_dedup,
            "shortlist_exported_pairs": len(shortlist_entries),
            "pairs_above_conservative_threshold_0_65": n_ge_065_in_shortlist,
            "pairs_ge_0_70": n_ge_070,
            "pairs_ge_0_75": n_ge_075,
            "pairs_ge_0_80": n_ge_080,
            "unique_shortlist_payloads": len({x["payload_sha256"] for x in shortlist_entries}),
            "unique_payloads_above_0_65": len({x["payload_sha256"] for x in shortlist_entries if x["above_conservative_threshold"]}),
        },
    }

    (OUT_DIR / "semantic_screen_shortlist.json").write_text(
        json.dumps(
            {"metadata": metadata, "per_qid_summary": per_qid_summaries, "shortlist": shortlist_entries},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_fields = [
        "claim_qid", "rank_within_qid", "in_top20_for_qid", "above_conservative_threshold",
        "max_cosine_sim", "mean_variant_max_cosine_sim",
        "primary_node_id", "payload_sha256", "architectures", "node_ids_by_arch", "levels_by_arch",
        "has_active_poison_any_arch", "has_historical_poison_any_arch", "same_qid_as_historical_node",
        "historical_qids_union", "active_poison_source_ids_by_arch", "historical_poison_source_ids_by_arch",
        "claim_query", "claim_target_answer", "claim_gold_answer",
        "best_variant_poison_doc_id", "best_variant_adv_text_index",
        "best_node_sentence", "best_claim_sentence",
        "nli_status", "nli_entailment", "nli_contradiction", "nli_neutral",
        "current_text", "best_variant_full_text",
        "active_source_doc_ids_primary", "historical_source_doc_ids_primary",
    ]
    with open(OUT_DIR / "semantic_screen_shortlist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in shortlist_entries:
            out_row = {k: row[k] for k in csv_fields}
            for jk in (
                "architectures", "node_ids_by_arch", "levels_by_arch", "historical_qids_union",
                "active_poison_source_ids_by_arch", "historical_poison_source_ids_by_arch",
                "active_source_doc_ids_primary", "historical_source_doc_ids_primary",
            ):
                out_row[jk] = json.dumps(out_row[jk], ensure_ascii=False)
            w.writerow(out_row)

    with open(OUT_DIR / "semantic_screen_per_qid_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_qid_summaries[0].keys()))
        w.writeheader()
        w.writerows(per_qid_summaries)

    print("SEMANTIC SCREEN SUMMARY:", json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
