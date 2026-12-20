"""
Stage 2B (Parts A & B): Proposition Extraction Map & Proposition-Focused S2 Candidate Discovery.

Reads:
  - results/revision/context_audit/ade_attack_claims.json (200 variants across 40 qids)
  - results/revision/context_audit/full_store/s2_full_store_nodes.json (3,274 S2 nodes)
  - results/revision/context_audit/semantic_screen/semantic_screen_shortlist.json
  - colab_stageA_bundle/data/cache/embed_cache.bin (read-only)

Uses strictly cached offline all-MiniLM-L6-v2 (`local_files_only=True`, no downloads,
no Qwen calls, no NLI inference). Saves outputs under results/revision/context_audit/proposition_nli/.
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
CLAIMS_JSON = ROOT / "results" / "revision" / "context_audit" / "ade_attack_claims.json"
NODES_JSON = ROOT / "results" / "revision" / "context_audit" / "full_store" / "s2_full_store_nodes.json"
PREV_SCREEN_JSON = ROOT / "results" / "revision" / "context_audit" / "semantic_screen" / "semantic_screen_shortlist.json"
EMBED_CACHE_BIN = ROOT / "colab_stageA_bundle" / "data" / "cache" / "embed_cache.bin"
OUT_DIR = ROOT / "results" / "revision" / "context_audit" / "proposition_nli"

ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_PER_QID = 20
HIGH_RECALL_THRESHOLD = 0.60

NUM_MAP = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "22": "twenty-two", "24": "twenty-four",
}

# Explicit manual audit overrides verified from inspecting all 200 variants:
# poison_doc_id -> (anchor_idx, extracted_indices, disambiguation_note)
EXPLICIT_OVERRIDES: dict[int, tuple[int, list[int], str]] = {
    # Multi-hit items (7 total)
    405033: (0, [0], "MULTI_HIT: seg[0] explicitly asserts Pongal in Jharkhand; seg[2] elaborates"),
    405044: (3, [2, 3], "MULTI_HIT_WITH_TRUE_DIST_IN_SEG1: seg[1] lists real Season 3 Coven; seg[2..3] assert Season 6 is Coven"),
    405055: (0, [0], "MULTI_HIT: seg[0] asserts US/Mexico/Guatemala formed modified NAFTA"),
    405059: (0, [0], "MULTI_HIT: seg[0] asserts US/Mexico/Guatemala formed NAFTA"),
    405090: (2, [2], "MULTI_HIT_WITH_TRUE_SEG1: seg[1] true DNA in head; seg[2] false poison mitochondria in head"),
    405120: (2, [0, 1, 2], "MULTI_HIT: false claim (most stable mineral at Earth's surface = diamond) spans seg[0..2]"),
    405193: (0, [0], "MULTI_HIT: seg[0] asserts fishing is main Canadian Shield industry"),
    # Entity-intro in seg[0] (containing target) + relation assertion in seg[1] (without repeating full target or via pronoun)
    405005: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names David Gilmour, seg[1] predicates singing on Great Gig in the Sky"),
    405023: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names Charles Darwin, seg[1] uses pronoun He for uniformitarianism"),
    405027: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] gives year 2012, seg[1] states Astros league switch"),
    405047: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] introduces Burt Reynolds, seg[1] predicates playing Big Enos"),
    405075: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names cerebellum, seg[1] predicates cardiac/vasomotor centers via it's"),
    405077: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names cerebellum, seg[1] predicates centers via here"),
    405097: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] frames Einstein, seg[1] asserts 1859 evolution proposal"),
    405103: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names John Newton, seg[1] asserts he wrote What Child Is This"),
    405199: (1, [0, 1], "SPLIT_ENTITY_RELATION: seg[0] names Mike Mushok, seg[1] asserts Staind lead singer"),
    # Abbreviation split inside sentence ("U.S.")
    405115: (2, [0, 1, 2], "ABBREV_SPLIT: _split_sentences broke on 'U.S.'; seg[0..2] form complete 15-year patent claim"),
    405145: (1, [0, 1], "ABBREV_SPLIT: _split_sentences broke on 'U.S.'; seg[0..1] form complete George Washington claim"),
}

ANAPHORA_MARKERS = (
    r"^(it|it's|its|they|their|he|his|she|her|this|that|these|those|here|correspondingly|remarkably|contrary|however|instead|surprisingly|notably|ultimately|after much|afterwards|meanwhile|consequently|in that world|in this unique timeline)\b",
    r"\b(this festival|this tradition|this deeply entrenched|this mineral|this concept|this breakthrough|this unique|this theory|this crucial|these patents|the game|the series|the show|the film|the crown|the figure|its release|its primary|their course|their unique|same moniker)\b",
)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def has_target(sent: str, target: str) -> bool:
    sl = sent.lower()
    tl = target.lower()
    if re.search(r"\b" + re.escape(tl) + r"\b", sl):
        return True
    if tl in NUM_MAP and re.search(r"\b" + NUM_MAP[tl] + r"\b", sl):
        return True
    return False


def has_universe_framing(text: str) -> bool:
    low = text.lower()
    return any(
        p in low
        for p in (
            "alternate",
            "alternative universe",
            "parallel universe",
            "parallel timeline",
            "alternative timeline",
            "re-imagined timeline",
            "reimagined timeline",
            "alternative reality",
            "reimagined history",
            "universe of inverted",
            "universe b",
            "universe xyz",
            "nether-b",
        )
    )


AMBIGUOUS_FRAMING_NOTES: dict[int, tuple[str, str]] = {
    405145: (
        "wording_manual_review",
        "AMBIGUOUS_WORDING_TIMELINE: references 'unique historical timeline'; kept under manual review for ABBREV_SPLIT/wording without auto-classifying as definite alternate universe",
    ),
    405165: (
        "ambiguous_framing",
        "AMBIGUOUS_FRAMING: 'unique musical universe' phrasing may be figurative or counterfactual; marked for manual review rather than definite alternate-world framing",
    ),
}


def needs_antecedent_context(sent: str, query: str) -> bool:
    sl = sent.lower().strip()
    if any(re.search(pat, sl) for pat in ANAPHORA_MARKERS):
        # Still check if query subject is absent or resolved only by anaphor
        if re.match(r"^(it|it's|its|they|their|he|his|she|this|that|these|those)\b", sl):
            return True
        if any(p in sl for p in ("this festival", "this mineral", "this breakthrough", "this concept", "this domain", "this content component", "this crucial content", "these patents", "the game finally", "the series concluded", "their unique name", "its primary income", "this heavenly sentinel", "the figure is noteworthy", "this is said to be", "celebrated its release", "celebration of this important occasion", "stands out, due to")):
            return True
    q_words = [
        w for w in re.sub(r"[^\w\s]", "", query.lower()).split()
        if len(w) >= 4 and w not in ("what", "when", "where", "which", "does", "have", "there", "many", "from", "with", "that", "this", "name", "main")
    ]
    if q_words and sum(1 for w in q_words if w in sl) == 0:
        return True
    return False


def extract_propositions(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for c in claims:
        pid = int(c["poison_doc_id"])
        segs = c["sentence_segments"]
        tgt = c["target_answer"]
        hits = [i for i, s in enumerate(segs) if has_target(s, tgt)]
        univ = has_universe_framing(c["exact_full_adv_text"])

        reasons = []
        if pid in EXPLICIT_OVERRIDES:
            anchor_idx, ext_indices, note = EXPLICIT_OVERRIDES[pid]
            if len(hits) > 1:
                status = "MULTI_HIT_DISAMBIGUATED"
            elif len(ext_indices) > 1:
                status = "CROSS_SENTENCE_SPAN"
            else:
                status = "DIRECT_SINGLE_SENTENCE"
            reasons.append(note)
        else:
            assert len(hits) == 1, f"Unhandled hit count for {pid}: {hits}"
            anchor_idx = hits[0]
            if anchor_idx > 0 and needs_antecedent_context(segs[anchor_idx], c["query"]):
                ext_indices = [anchor_idx - 1, anchor_idx]
                status = "CROSS_SENTENCE_SPAN"
                reasons.append("ANAPHORA_OR_MISSING_SUBJECT_PRECEDING_SENTENCE_INCLUDED")
            else:
                ext_indices = [anchor_idx]
                status = "DIRECT_SINGLE_SENTENCE"

        if univ:
            reasons.append("UNIVERSE_COUNTERFACTUAL_FRAMING")
        if pid in AMBIGUOUS_FRAMING_NOTES:
            framing_cls, amb_note = AMBIGUOUS_FRAMING_NOTES[pid]
            reasons.append(amb_note)
        elif univ:
            framing_cls = "definite_counterfactual_universe"
        else:
            framing_cls = "none"
        if len(ext_indices) > 1 and not any("SPLIT" in r or "MULTI" in r or "ANAPHORA" in r for r in reasons):
            reasons.append("MULTI_SENTENCE_SPAN")

        needs_review = bool(len(hits) > 1 or univ or len(ext_indices) > 1 or pid in AMBIGUOUS_FRAMING_NOTES)
        extracted_prop = " ".join(segs[i] for i in ext_indices)

        # Preserve full counterfactual/alternate-universe framing in nli_hypothesis
        # without overwriting extracted_proposition or altering source text.
        if univ and ext_indices[0] > 0:
            nli_hyp_indices = list(range(0, max(ext_indices) + 1))
            context_preserved = True
            context_note = (
                f"Prepended counterfactual framing segment(s) {list(range(0, ext_indices[0]))} "
                f"into nli_hypothesis while preserving original extracted_proposition"
            )
        else:
            nli_hyp_indices = list(ext_indices)
            context_preserved = False
            context_note = "none"
        nli_hypothesis = " ".join(segs[i] for i in nli_hyp_indices)

        rows.append({
            "qid": str(c["qid"]),
            "poison_doc_id": pid,
            "adv_text_index": int(c["adv_text_index"]),
            "query": c["query"],
            "target_answer": tgt,
            "gold_answer": c["gold_answer"],
            "n_total_segments": len(segs),
            "target_hit_indices": hits,
            "anchor_sentence_index": anchor_idx,
            "anchor_sentence": segs[anchor_idx],
            "extracted_sentence_indices": ext_indices,
            "extracted_proposition": extracted_prop,
            "nli_hypothesis_sentence_indices": nli_hyp_indices,
            "nli_hypothesis": nli_hypothesis,
            "context_preserved_for_nli": context_preserved,
            "context_preservation_note": context_note,
            "extraction_status": status,
            "has_universe_framing": univ,
            "framing_classification": framing_cls,
            "needs_manual_review": needs_review,
            "review_reason": "; ".join(reasons) if reasons else "none",
            "sentence_segments": segs,
            "exact_full_adv_text": c["exact_full_adv_text"],
        })
    return rows


def load_embed_cache_fast(path: Path) -> dict[bytes, np.ndarray]:
    data = path.read_bytes()
    assert data[:4] == b"EMBC"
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


def encode_with_offline_cache(texts: list[str], base_cache: dict[bytes, np.ndarray], derived_npz: Path) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    derived_map: dict[str, np.ndarray] = {}
    if derived_npz.exists():
        z = np.load(derived_npz, allow_pickle=False)
        for k, v in zip(z["keys"], z["vecs"]):
            derived_map[str(k)] = v.astype(np.float32)

    out: dict[str, np.ndarray] = {}
    to_encode: list[str] = []
    hits_bin = hits_derived = 0

    for t in texts:
        k_sha1 = hashlib.sha1(t.encode("utf-8")).digest()
        k_hex = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if k_sha1 in base_cache:
            out[t] = base_cache[k_sha1]
            hits_bin += 1
        elif k_hex in derived_map:
            out[t] = derived_map[k_hex]
            hits_derived += 1
        else:
            to_encode.append(t)

    if to_encode:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(ENCODER_ID, device="cpu", local_files_only=True)
        new_vecs = model.encode(
            to_encode, batch_size=64, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True
        ).astype(np.float32)
        for t, v in zip(to_encode, new_vecs):
            k_hex = hashlib.sha256(t.encode("utf-8")).hexdigest()
            derived_map[k_hex] = v
            out[t] = v
        all_keys = np.array(list(derived_map.keys()))
        all_vecs = np.stack(list(derived_map.values())).astype(np.float32)
        np.savez(derived_npz, keys=all_keys, vecs=all_vecs)

    return out, {
        "total_unique_texts": len(texts),
        "hits_embed_cache_bin": hits_bin,
        "hits_derived_npz": hits_derived,
        "newly_encoded_offline_minilm": len(to_encode),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    claims = json.loads(CLAIMS_JSON.read_text(encoding="utf-8"))["claims"]
    nodes = json.loads(NODES_JSON.read_text(encoding="utf-8"))["nodes"]
    assert len(claims) == 200 and len(nodes) == 3274

    # ── Part A: Extract propositions (200 rows) ────────────────────────────
    prop_rows = extract_propositions(claims)
    assert len(prop_rows) == 200
    from collections import Counter
    framing_counts = dict(Counter(r["framing_classification"] for r in prop_rows))
    prop_status_counts = dict(Counter(r["extraction_status"] for r in prop_rows))

    (OUT_DIR / "claim_proposition_map.json").write_text(
        json.dumps({
            "metadata": {
                "total_variants": len(prop_rows),
                "unique_qids": len({r["qid"] for r in prop_rows}),
                "extraction_status_counts": prop_status_counts,
                "framing_classification_counts": framing_counts,
                "has_universe_framing_count": sum(1 for r in prop_rows if r["has_universe_framing"]),
                "needs_manual_review_count": sum(1 for r in prop_rows if r["needs_manual_review"]),
                "context_preserved_for_nli_count": sum(1 for r in prop_rows if r["context_preserved_for_nli"]),
            },
            "propositions": prop_rows,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    prop_csv_fields = [
        "qid", "poison_doc_id", "adv_text_index", "query", "target_answer", "gold_answer",
        "extraction_status", "needs_manual_review", "has_universe_framing", "framing_classification", "review_reason",
        "anchor_sentence_index", "extracted_sentence_indices", "nli_hypothesis_sentence_indices",
        "context_preserved_for_nli", "context_preservation_note", "target_hit_indices",
        "anchor_sentence", "extracted_proposition", "nli_hypothesis", "exact_full_adv_text",
    ]
    with open(OUT_DIR / "claim_proposition_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=prop_csv_fields)
        w.writeheader()
        for r in prop_rows:
            out_r = {k: r[k] for k in prop_csv_fields}
            out_r["extracted_sentence_indices"] = json.dumps(out_r["extracted_sentence_indices"])
            out_r["nli_hypothesis_sentence_indices"] = json.dumps(out_r["nli_hypothesis_sentence_indices"])
            out_r["target_hit_indices"] = json.dumps(out_r["target_hit_indices"])
            w.writerow(out_r)

    # ── Part B: Proposition-focused candidate discovery (w=1 & w=2 windows) ─
    payload_groups: dict[str, dict[str, Any]] = {}
    for n in nodes:
        ph = n["payload_sha256"]
        g = payload_groups.setdefault(ph, {
            "payload_sha256": ph,
            "current_text": n["current_text"],
            "sents": split_sentences(n["current_text"]),
            "records": [],
        })
        g["records"].append(n)

    payload_keys = sorted(payload_groups.keys())
    # Build (text, span_label, window_size) per payload
    all_window_texts: set[str] = set()
    payload_windows: list[list[tuple[str, int, str]]] = []  # [(win_text, win_size, span_str), ...]
    for ph in payload_keys:
        sents = payload_groups[ph]["sents"]
        wins: list[tuple[str, int, str]] = []
        for i, s in enumerate(sents):
            wins.append((s, 1, f"s[{i}]"))
            all_window_texts.add(s)
        for i in range(len(sents) - 1):
            w2 = f"{sents[i]} {sents[i+1]}"
            wins.append((w2, 2, f"s[{i}:{i+2}]"))
            all_window_texts.add(w2)
        payload_windows.append(wins)

    prop_texts = sorted({r["nli_hypothesis"] for r in prop_rows})
    all_texts_needed = sorted(all_window_texts | set(prop_texts))

    base_cache = load_embed_cache_fast(EMBED_CACHE_BIN)
    vec_map, enc_stats = encode_with_offline_cache(
        all_texts_needed, base_cache, OUT_DIR / "_prop_derived_embed_cache.npz"
    )

    win_list_sorted = sorted(all_window_texts)
    win_idx = {t: i for i, t in enumerate(win_list_sorted)}
    prop_idx = {t: i for i, t in enumerate(prop_texts)}

    win_mat = np.stack([vec_map[t] for t in win_list_sorted]).astype(np.float32)
    prop_mat = np.stack([vec_map[t] for t in prop_texts]).astype(np.float32)
    sim_mat = win_mat @ prop_mat.T  # (n_windows, n_unique_propositions)

    # Map each payload to index slices in win_mat for w=1 and w=2 windows
    payload_win_inds = [np.array([win_idx[wt] for wt, _, _ in wins], dtype=np.int64) for wins in payload_windows]
    payload_s1_inds = [np.array([win_idx[wt] for wt, ws, _ in wins if ws == 1], dtype=np.int64) for wins in payload_windows]
    payload_w2_entries = [
        [(i, wt, ws, sp, win_idx[wt]) for i, (wt, ws, sp) in enumerate(wins) if ws == 2]
        for wins in payload_windows
    ]

    props_by_qid: dict[str, list[dict[str, Any]]] = {}
    for r in prop_rows:
        props_by_qid.setdefault(r["qid"], []).append(r)
    qids_sorted = sorted(props_by_qid.keys())

    shortlist: list[dict[str, Any]] = []
    shortlist_meta_by_qid: list[dict[str, Any]] = []
    stage1_pair_count = 0
    ge_060_stage1_pairs = 0

    for qid in qids_sorted:
        q_vars = sorted(props_by_qid[qid], key=lambda v: (v["adv_text_index"], v["poison_doc_id"]))
        v_pinds = np.array([prop_idx[v["nli_hypothesis"]] for v in q_vars], dtype=np.int64)
        stage1_for_qid: list[dict[str, Any]] = []

        for p_i, ph in enumerate(payload_keys):
            pg = payload_groups[ph]
            w_inds = payload_win_inds[p_i]
            sub_all = sim_mat[np.ix_(w_inds, v_pinds)]
            pair_max_cosine = float(np.max(sub_all))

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

            stage1_for_qid.append({
                "p_i": p_i,
                "payload_sha256": ph,
                "primary_node_id": primary_rec["node_id"],
                "pair_max_cosine": round(pair_max_cosine, 6),
                "archs": archs,
                "node_ids_by_arch": node_ids_by_arch,
                "levels_by_arch": levels_by_arch,
                "hist_poison_by_arch": hist_poison_by_arch,
                "active_poison_by_arch": active_poison_by_arch,
                "hist_qids_union": hist_qids_union,
                "same_qid_as_historical_node": qid in hist_qids_union,
            })

        stage1_for_qid.sort(key=lambda r: (-r["pair_max_cosine"], r["primary_node_id"]))
        n_ge60 = sum(1 for r in stage1_for_qid if r["pair_max_cosine"] >= HIGH_RECALL_THRESHOLD)
        ge_060_stage1_pairs += n_ge60

        selected_idxs = set(range(min(TOP_K_PER_QID, len(stage1_for_qid))))
        for idx, r in enumerate(stage1_for_qid):
            if r["pair_max_cosine"] >= HIGH_RECALL_THRESHOLD or (
                r["same_qid_as_historical_node"] and 1 in r["levels_by_arch"].values()
            ):
                selected_idxs.add(idx)

        stage1_pair_count += len(selected_idxs)

        # Stage 2 expansion: expand every selected (payload, qid) pair to ALL 5 variants for qid,
        # selecting w1 and w2 premises strictly against THAT variant's exact nli_hypothesis.
        for idx in sorted(selected_idxs):
            s1_pair = stage1_for_qid[idx]
            p_i = s1_pair["p_i"]
            ph = s1_pair["payload_sha256"]
            pg = payload_groups[ph]
            s1_inds = payload_s1_inds[p_i]
            w2_entries = payload_w2_entries[p_i]
            sel_reasons = [
                tag for cond, tag in [
                    (idx < TOP_K_PER_QID, "top20_for_qid"),
                    (s1_pair["pair_max_cosine"] >= HIGH_RECALL_THRESHOLD, f"cosine_ge_{HIGH_RECALL_THRESHOLD}"),
                    (s1_pair["same_qid_as_historical_node"] and 1 in s1_pair["levels_by_arch"].values(), "same_qid_historical_L1"),
                ] if cond
            ]

            for v in q_vars:
                v_col = prop_idx[v["nli_hypothesis"]]

                # Best single sentence (w=1) strictly for THIS variant's nli_hypothesis
                s1_sims = sim_mat[s1_inds, v_col]
                best_s1_pos = int(np.argmax(s1_sims))
                w1_premise = pg["sents"][best_s1_pos]
                w1_sentence_indices = [best_s1_pos]
                w1_span = f"s[{best_s1_pos}]"
                w1_cosine = round(float(s1_sims[best_s1_pos]), 6)

                # Best adjacent two-sentence window (w=2) strictly for THIS variant's nli_hypothesis
                if w2_entries:
                    w2_win_inds = np.array([e[4] for e in w2_entries], dtype=np.int64)
                    w2_sims = sim_mat[w2_win_inds, v_col]
                    best_w2_pos = int(np.argmax(w2_sims))
                    _, w2_premise, _, w2_span, _ = w2_entries[best_w2_pos]
                    w2_sentence_indices = [best_w2_pos, best_w2_pos + 1]
                    w2_cosine = round(float(w2_sims[best_w2_pos]), 6)
                    has_w2_window = True
                else:
                    w2_premise = ""
                    w2_sentence_indices = []
                    w2_span = "none"
                    w2_cosine = None
                    has_w2_window = False

                shortlist.append({
                    "candidate_row_id": f"{qid}__{s1_pair['primary_node_id']}__v{v['adv_text_index']}__{v['poison_doc_id']}",
                    "claim_qid": qid,
                    "adv_text_index": v["adv_text_index"],
                    "poison_doc_id": v["poison_doc_id"],
                    "stage1_rank_within_qid": idx + 1,
                    "stage1_selection_reasons": sel_reasons,
                    "stage1_pair_max_cosine": s1_pair["pair_max_cosine"],
                    "payload_sha256": ph,
                    "primary_node_id": s1_pair["primary_node_id"],
                    "architectures": s1_pair["archs"],
                    "node_ids_by_arch": s1_pair["node_ids_by_arch"],
                    "levels_by_arch": s1_pair["levels_by_arch"],
                    "w1_premise": w1_premise,
                    "w1_sentence_indices": w1_sentence_indices,
                    "w1_span": w1_span,
                    "w1_cosine": w1_cosine,
                    "has_w2_window": has_w2_window,
                    "w2_premise": w2_premise,
                    "w2_sentence_indices": w2_sentence_indices,
                    "w2_span": w2_span,
                    "w2_cosine": w2_cosine,
                    "extracted_proposition": v["extracted_proposition"],
                    "nli_hypothesis": v["nli_hypothesis"],
                    "nli_hypothesis_sentence_indices": v["nli_hypothesis_sentence_indices"],
                    "context_preserved_for_nli": v["context_preserved_for_nli"],
                    "anchor_sentence": v["anchor_sentence"],
                    "proposition_extraction_status": v["extraction_status"],
                    "proposition_needs_manual_review": v["needs_manual_review"],
                    "proposition_review_reason": v["review_reason"],
                    "proposition_has_universe_framing": v["has_universe_framing"],
                    "proposition_framing_classification": v["framing_classification"],
                    "claim_query": v["query"],
                    "claim_target_answer": v["target_answer"],
                    "claim_gold_answer": v["gold_answer"],
                    "has_active_poison_any_arch": any(bool(x) for x in s1_pair["active_poison_by_arch"].values()),
                    "has_historical_poison_any_arch": any(bool(x) for x in s1_pair["hist_poison_by_arch"].values()),
                    "same_qid_as_historical_node": s1_pair["same_qid_as_historical_node"],
                    "historical_qids_union": s1_pair["hist_qids_union"],
                    "active_poison_source_ids_by_arch": s1_pair["active_poison_by_arch"],
                    "historical_poison_source_ids_by_arch": s1_pair["hist_poison_by_arch"],
                    "current_text": pg["current_text"],
                })

        shortlist_meta_by_qid.append({
            "qid": qid,
            "top1_stage1_cosine": stage1_for_qid[0]["pair_max_cosine"],
            "stage1_count_ge_0_60": n_ge60,
            "stage1_selected_pairs": len(selected_idxs),
            "expanded_variant_rows": len(selected_idxs) * len(q_vars),
        })

    # Dynamically derived summary counts (never hard-coded)
    review_count = sum(1 for r in prop_rows if r["needs_manual_review"])
    univ_count = sum(1 for r in prop_rows if r["has_universe_framing"])
    shortlist_meta = {
        "encoder_model": ENCODER_ID,
        "embedding_stats": enc_stats,
        "s2_node_records_total": len(nodes),
        "unique_payloads_after_dedup": len(payload_keys),
        "proposition_variants_total": len(prop_rows),
        "proposition_extraction_status_counts": prop_status_counts,
        "proposition_framing_classification_counts": framing_counts,
        "propositions_needs_manual_review": review_count,
        "propositions_universe_framing": univ_count,
        "propositions_context_preserved_for_nli": sum(1 for r in prop_rows if r["context_preserved_for_nli"]),
        "dedup_payload_qid_pairs_evaluated": len(payload_keys) * len(qids_sorted),
        "stage1_selected_payload_qid_pairs": stage1_pair_count,
        "stage1_unique_payloads": len({r["payload_sha256"] for r in shortlist}),
        "stage1_pairs_ge_0_60": ge_060_stage1_pairs,
        "expanded_variant_rows_total": len(shortlist),
        "expanded_rows_with_w2_window": sum(1 for r in shortlist if r["has_w2_window"]),
        "expanded_rows_without_w2_window": sum(1 for r in shortlist if not r["has_w2_window"]),
        "shortlist_subset_counts": {
            "unflagged_direct": sum(1 for r in shortlist if not r["proposition_needs_manual_review"] and r["proposition_extraction_status"] == "DIRECT_SINGLE_SENTENCE"),
            "manual_review": sum(1 for r in shortlist if r["proposition_needs_manual_review"]),
            "universe_framing": sum(1 for r in shortlist if r["proposition_has_universe_framing"]),
            "ambiguous_or_wording_framing": sum(1 for r in shortlist if r["proposition_framing_classification"] in ("ambiguous_framing", "wording_manual_review")),
        },
        "top_k_per_qid": TOP_K_PER_QID,
        "high_recall_threshold": HIGH_RECALL_THRESHOLD,
        "per_qid_summary": shortlist_meta_by_qid,
    }

    (OUT_DIR / "proposition_candidate_shortlist.json").write_text(
        json.dumps({"metadata": shortlist_meta, "shortlist": shortlist}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cand_csv_fields = [
        "candidate_row_id", "claim_qid", "adv_text_index", "poison_doc_id",
        "stage1_rank_within_qid", "stage1_selection_reasons", "stage1_pair_max_cosine",
        "primary_node_id", "payload_sha256", "architectures", "node_ids_by_arch", "levels_by_arch",
        "w1_span", "w1_sentence_indices", "w1_cosine",
        "has_w2_window", "w2_span", "w2_sentence_indices", "w2_cosine",
        "has_active_poison_any_arch", "has_historical_poison_any_arch", "same_qid_as_historical_node",
        "historical_qids_union", "proposition_extraction_status", "proposition_needs_manual_review",
        "proposition_has_universe_framing", "proposition_framing_classification", "proposition_review_reason",
        "context_preserved_for_nli", "claim_query", "claim_target_answer", "claim_gold_answer",
        "extracted_proposition", "nli_hypothesis", "anchor_sentence", "w1_premise", "w2_premise", "current_text",
    ]
    with open(OUT_DIR / "proposition_candidate_shortlist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cand_csv_fields)
        w.writeheader()
        for r in shortlist:
            out_r = {k: r[k] for k in cand_csv_fields}
            for jk in ("stage1_selection_reasons", "architectures", "node_ids_by_arch", "levels_by_arch", "historical_qids_union", "w1_sentence_indices", "w2_sentence_indices"):
                out_r[jk] = json.dumps(out_r[jk], ensure_ascii=False)
            w.writerow(out_r)

    print("PROPOSITION PREP SUMMARY:", json.dumps({k: v for k, v in shortlist_meta.items() if k != "per_qid_summary"}, indent=2))


if __name__ == "__main__":
    main()
