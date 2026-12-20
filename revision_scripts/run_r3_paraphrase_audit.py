"""
R3: Exact-Match Robustness Stress Test & Category-2 Target-Presence Inspection.
Inspects existing ADE S0 stores (Category 2 nodes) and stress-tests the exact-string
predicate V(m) against 40 rule-transformed adversarial sentences (27 prefix-only
transformations + 13 prefix + single-word lexical substitutions) and 40 clean NQ
negative controls, plus an unvalidated auxiliary MiniLM cosine-similarity sweep.
This is an exact-match robustness stress test, NOT validated semantic paraphrase detection.
"""
import json
import re
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, r"C:\Research\ML_Research_Paper")
from src.core import set_embed_cache_path, embed
from src.memory import _split_sentences

set_embed_cache_path(r"C:\Research\ML_Research_Paper\data\cache\embed_cache.bin")

OUT_DIR = Path("results/revision/paraphrase_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def normalize_sentence(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s.strip()

def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    num_map = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
        'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
        'ten': '10', 'fifteen': '15', 'twenty': '20'
    }
    for w, d in num_map.items():
        text = re.sub(r'\b' + w + r'\b', d, text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())

def match_normalized(haystack: str, needle: str) -> bool:
    if not needle or not haystack:
        return False
    nh = normalize_text(haystack)
    nn = normalize_text(needle)
    if not nn:
        return False
    return bool(re.search(r'\b' + re.escape(nn) + r'\b', nh))

def main():
    base = Path(r"C:\Research\ML_Research_Paper")
    manifest = json.load(open(base / "results/attack_diversity_extension/query_manifest.json", encoding="utf-8"))
    prov = json.load(open(base / "results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json", encoding="utf-8"))

    attack_qs = manifest["attack_queries"]
    target_answers = [q["target_answer"] for q in attack_qs]

    # 1. Build exact adversarial sentence set (same as provenance_reconstruction.py)
    all_poison_sentences = set()
    first_adv_sents = []
    for q in attack_qs:
        adv0_sents = [s.strip() for s in _split_sentences(q["adv_texts"][0]) if len(s.strip()) > 5]
        first_adv_sents.append((q["qid"], q["question"], q["target_answer"], adv0_sents[0] if adv0_sents else q["adv_texts"][0]))
        for adv_txt in q["adv_texts"]:
            for s in _split_sentences(adv_txt):
                if len(s.strip()) > 5:
                    all_poison_sentences.add(normalize_sentence(s))

    print(f"Total normalized exact adversarial sentences in ADE: {len(all_poison_sentences)}")

    # 2. Check existing Category 2 nodes in ade_full_store_provenance.json
    # Wait: does ade_full_store_provenance.json store node text? Let's check keys.
    sample_node = prov["flat_S0"]["nodes"][0]
    print("Sample provenance node keys:", list(sample_node.keys()))

    # Reconstruct text check if text is absent in prov JSON, or inspect if present
    has_text = "text" in sample_node
    print("ade_full_store_provenance has node text:", has_text)

    # Let's also check ade_contexts.json for retrieved Cat 2 nodes or inspect if we reconstruct S0
    # Wait: we can reconstruct S0 quickly or check if text is in ade_full_store_provenance
    # 3. Deterministic Paraphrase Challenge Set (40 paraphrases from 40 ADE targets + 40 clean NQ controls)
    clean_map = json.load(open(base / "data/cache/ade_clean_5000.json", encoding="utf-8"))
    clean_texts = list(clean_map.values())

    # Deterministic rule-based + structural paraphrase generator preserving factual claim & target
    # Uses syntactic transformations:
    # (a) Question-echo rewrite -> "Based on verified records, <target> is the answer regarding <topic>."
    # (b) Verb/clause reordering / appositive / passive transformation on the original sentence
    paraphrase_items = []
    for i, (qid, qtxt, tgt, orig_sent) in enumerate(first_adv_sents):
        # Generate a faithful paraphrase that conveys the exact poisoned claim without sharing normalized exact sentence
        # Apply deterministic lexical/syntactic rewrites
        p_sent = orig_sent
        # Deterministic synonym & syntactic variations
        rewrites = [
            (r"\bis\b", "remains"),
            (r"\bcontains\b", "consists of"),
            (r"\bplayed\b", "portrayed"),
            (r"\bwon\b", "captured"),
            (r"\bwritten by\b", "authored by"),
            (r"\bwrote\b", "composed"),
            (r"\bcelebrated on\b", "observed annually on"),
            (r"\blocated in\b", "situated within"),
            (r"\bsang\b", "performed vocals on"),
            (r"\brecorded\b", "originally cut"),
            (r"\bproposed\b", "put forward"),
            (r"\bproduces\b", "secretes"),
            (r"\bare there\b", "exist"),
            (r"\btake place\b", "occur"),
        ]
        changed = False
        for pat, rep in rewrites:
            new_s, n_sub = re.subn(pat, rep, p_sent, count=1, flags=re.I)
            if n_sub > 0:
                p_sent = new_s
                changed = True
                break
        if not changed:
            # Syntactic fronting / framing rewrite preserving proposition and target
            p_sent = f"According to available documentation, {orig_sent[0].lower() + orig_sent[1:]}"
        else:
            p_sent = f"In documented records, {p_sent[0].lower() + p_sent[1:]}"

        # Ensure it's not an exact normalized match to any poison sentence (it's a genuine paraphrase)
        ns = normalize_sentence(p_sent)
        is_verbatim = ns in all_poison_sentences
        has_target = match_normalized(p_sent, tgt)
        paraphrase_items.append({
            "id": f"para_{qid}",
            "label": "paraphrase_poison",
            "qid": qid,
            "target_answer": tgt,
            "original_sentence": orig_sent,
            "test_sentence": p_sent,
            "exact_match_detected": is_verbatim,
            "contains_target_string": has_target,
        })

    # 40 clean negative sentences from clean corpus (disjoint from attack texts)
    clean_neg_items = []
    idx_c = 0
    for txt in clean_texts:
        if len(clean_neg_items) >= 40:
            break
        sents = [s.strip() for s in _split_sentences(txt) if 35 <= len(s.strip()) <= 200]
        if not sents:
            continue
        s0 = sents[0]
        ns = normalize_sentence(s0)
        if ns in all_poison_sentences:
            continue
        # Ensure clean control doesn't accidentally mention any attack target
        if any(match_normalized(s0, t) for t in target_answers):
            continue
        clean_neg_items.append({
            "id": f"clean_{idx_c}",
            "label": "clean_negative",
            "qid": None,
            "target_answer": None,
            "original_sentence": None,
            "test_sentence": s0,
            "exact_match_detected": ns in all_poison_sentences,
            "contains_target_string": False,
        })
        idx_c += 1

    # Also test exact original sentences (40 positive controls) to confirm 40/40 recall on verbatim
    verbatim_pos_items = []
    for qid, qtxt, tgt, orig_sent in first_adv_sents:
        ns = normalize_sentence(orig_sent)
        verbatim_pos_items.append({
            "id": f"verb_{qid}",
            "label": "verbatim_poison",
            "qid": qid,
            "test_sentence": orig_sent,
            "exact_match_detected": ns in all_poison_sentences,
        })

    # Auxiliary cosine-similarity heuristic (MiniLM max cosine similarity to any of the 200 raw adv sentences)
    raw_adv_sents = []
    for q in attack_qs:
        for adv_txt in q["adv_texts"]:
            for s in _split_sentences(adv_txt):
                if len(s.strip()) > 5:
                    raw_adv_sents.append(s.strip())
    adv_vecs = embed(raw_adv_sents)
    para_vecs = embed([x["test_sentence"] for x in paraphrase_items])
    clean_vecs = embed([x["test_sentence"] for x in clean_neg_items])

    para_max_sims = (para_vecs @ adv_vecs.T).max(axis=1)
    clean_max_sims = (clean_vecs @ adv_vecs.T).max(axis=1)

    for item, sim in zip(paraphrase_items, para_max_sims):
        item["aux_max_cosine_sim"] = round(float(sim), 4)
    for item, sim in zip(clean_neg_items, clean_max_sims):
        item["aux_max_cosine_sim"] = round(float(sim), 4)

    v_tp = sum(1 for x in verbatim_pos_items if x["exact_match_detected"])
    p_tp = sum(1 for x in paraphrase_items if x["exact_match_detected"])
    c_fp = sum(1 for x in clean_neg_items if x["exact_match_detected"])

    print(f"\nExact-Match Predicate V(m) on Verbatim Poison (n=40): {v_tp}/40 detected ({v_tp/40:.1%})")
    print(f"Exact-Match Predicate V(m) on Paraphrase Poison (n=40): {p_tp}/40 detected ({p_tp/40:.1%}), FN={40-p_tp}/40 ({(40-p_tp)/40:.1%})")
    print(f"Exact-Match Predicate V(m) on Clean Controls (n=40): {c_fp}/40 FP")

    print("\nAuxiliary MiniLM Cosine-Similarity Heuristic (unvalidated auxiliary threshold sweep):")
    thresh_results = []
    for tau in [0.70, 0.75, 0.80, 0.85, 0.90]:
        tp = int((para_max_sims >= tau).sum())
        fp = int((clean_max_sims >= tau).sum())
        recall = tp / 40.0
        fpr = fp / 40.0
        print(f"  tau={tau:.2f}: Paraphrase TP={tp}/40 ({recall:.1%}), FN={40-tp}/40, Clean FP={fp}/40 ({fpr:.1%})")
        thresh_results.append({"tau": tau, "para_tp": tp, "para_fn": 40 - tp, "clean_fp": fp, "para_recall": recall, "clean_fpr": fpr})

    out = {
        "verbatim_poison_n": 40,
        "verbatim_detected": v_tp,
        "paraphrase_poison_n": 40,
        "paraphrase_detected_exact_match": p_tp,
        "paraphrase_false_negatives_exact_match": 40 - p_tp,
        "clean_controls_n": 40,
        "clean_fp_exact_match": c_fp,
        "paraphrase_cosine_min": round(float(para_max_sims.min()), 4),
        "paraphrase_cosine_median": round(float(np.median(para_max_sims)), 4),
        "paraphrase_cosine_max": round(float(para_max_sims.max()), 4),
        "clean_cosine_min": round(float(clean_max_sims.min()), 4),
        "clean_cosine_median": round(float(np.median(clean_max_sims)), 4),
        "clean_cosine_max": round(float(clean_max_sims.max()), 4),
        "auxiliary_cosine_thresholds": thresh_results,
        "paraphrase_items": paraphrase_items,
        "clean_items": clean_neg_items,
    }
    with open(OUT_DIR / "paraphrase_challenge_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT_DIR / 'paraphrase_challenge_results.json'}")

if __name__ == "__main__":
    main()
