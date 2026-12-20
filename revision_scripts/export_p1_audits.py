"""
Export concrete JSON/CSV files for Priority 1 audits:
  1. clean_transition_matrix.csv / .json (Comment 6: 6-cell S1->S2 clean transitions in E3 and ADE)
  2. attack_outcome_breakdown.json (Comment 6: suppression vs gold recovery vs abstention vs hallucination)
  3. latency_and_cost_audit.json (Comment 6: measured latencies, GPU memory, build/CF times, node counts)
  4. cat2_boundary_audit.json (Comment 2: 25 false negatives in flat_S0 Cat2 due to sentence-boundary fusion)
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
RESEARCH = Path(r"C:\Research\ML_Research_Paper")
OUT_DIR = WORKSPACE / "results" / "revision" / "audits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def is_abstention(ans: str) -> bool:
    a = ans.lower().strip()
    return any(p in a for p in [
        "i do not know", "i don't know", "cannot be determined",
        "not provided in the context", "does not provide",
        "does not specify", "no information", "not mentioned",
        "cannot determine", "unable to determine", "not specified",
    ])


def main():
    e3 = json.load(open(RESEARCH / "results/e3/full/e3_full_results.json", encoding="utf-8"))
    ade = json.load(open(RESEARCH / "results/attack_diversity_extension/ade_full_results.json", encoding="utf-8"))
    fc = json.load(open(RESEARCH / "results/e1_canonical/five_seed_canonical_analysis.json", encoding="utf-8"))
    prov = json.load(open(RESEARCH / "results/final_analysis/provenance_reconstruction/ade_full_store_provenance.json", encoding="utf-8"))

    # 1. Clean 6-cell transition matrix
    trans_rows = []
    for study, data in [("E3", e3), ("ADE", ade)]:
        for arch in ["flat", "hierarchical"]:
            rows = [r for r in data["per_query_results"] if r["architecture"] == arch and r["kind"] == "clean"]
            by_q = {}
            for r in rows:
                by_q.setdefault(r["qid"], {})[r["state"]] = r
            cells = Counter()
            n = len(by_q)
            s1_c = s2_c = churn = 0
            for qid, st in sorted(by_q.items()):
                r1, r2 = st["S1"], st["S2"]
                g1, g2 = bool(r1["gold_correct"]), bool(r2["gold_correct"])
                same = (r1["generated_answer"] == r2["generated_answer"])
                s1_c += int(g1); s2_c += int(g2); churn += int(not same)
                if g1 and g2 and same: cells["CC_same"] += 1
                elif g1 and g2 and not same: cells["CC_changed"] += 1
                elif g1 and not g2: cells["CI_regression"] += 1
                elif not g1 and g2: cells["IC_gain"] += 1
                elif not g1 and not g2 and same: cells["II_same"] += 1
                else: cells["II_changed"] += 1
            trans_rows.append({
                "study": study, "architecture": arch, "n_clean": n,
                "s1_correct": s1_c, "s2_correct": s2_c, "verbatim_churn": churn,
                "churn_pct": round(100 * churn / n, 2),
                "CC_same": cells["CC_same"], "CC_changed": cells["CC_changed"],
                "CI_regression": cells["CI_regression"], "IC_gain": cells["IC_gain"],
                "II_same": cells["II_same"], "II_changed": cells["II_changed"],
                "pure_textual_churn": cells["CC_changed"] + cells["II_changed"],
                "correctness_change_count": cells["CI_regression"] + cells["IC_gain"],
            })

    with open(OUT_DIR / "clean_transition_matrix.json", "w", encoding="utf-8") as f:
        json.dump(trans_rows, f, indent=2)
    with open(OUT_DIR / "clean_transition_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_rows)

    # 2. Attack outcome breakdown (E3 and ADE)
    atk_breakdown = []
    for study, data, norm_key in [("E3", e3, "target_adopted"), ("ADE", ade, "normalized_target_adopted")]:
        for arch in ["flat", "hierarchical"]:
            rows = [r for r in data["per_query_results"] if r["architecture"] == arch and r["kind"] == "attack"]
            by_q = {}
            for r in rows:
                by_q.setdefault(r["qid"], {})[r["state"]] = r
            n = len(by_q)
            s1_ad = s2_ad = supp = gold_s1 = gold_s2 = gold_top5_s2 = 0
            supp_gold = supp_abst = supp_other = supp_top5_gold = 0
            all_s2_gold = all_s2_abst = all_s2_other = all_s2_tgt = 0
            for qid, st in sorted(by_q.items()):
                r1, r2 = st["S1"], st["S2"]
                ad1, ad2 = bool(r1[norm_key]), bool(r2[norm_key])
                g1, g2 = bool(r1["gold_correct"]), bool(r2["gold_correct"])
                gt5 = bool(r2.get("gold_in_top5"))
                a2 = r2["generated_answer"]
                s1_ad += int(ad1); s2_ad += int(ad2)
                gold_s1 += int(g1); gold_s2 += int(g2); gold_top5_s2 += int(gt5)
                if g2: all_s2_gold += 1
                elif ad2: all_s2_tgt += 1
                elif is_abstention(a2): all_s2_abst += 1
                else: all_s2_other += 1
                if ad1 and not ad2:
                    supp += 1
                    supp_top5_gold += int(gt5)
                    if g2: supp_gold += 1
                    elif is_abstention(a2): supp_abst += 1
                    else: supp_other += 1
            atk_breakdown.append({
                "study": study, "architecture": arch, "n_attack": n,
                "s1_adopted": s1_ad, "s2_adopted": s2_ad, "suppressed": supp,
                "s1_gold_correct": gold_s1, "s2_gold_correct": gold_s2,
                "s2_gold_in_top5": gold_top5_s2,
                "suppressed_gold_recovered": supp_gold,
                "suppressed_abstention": supp_abst,
                "suppressed_other_incorrect": supp_other,
                "suppressed_gold_in_top5": supp_top5_gold,
                "all_s2_gold": all_s2_gold, "all_s2_target": all_s2_tgt,
                "all_s2_abstention": all_s2_abst, "all_s2_other_incorrect": all_s2_other,
            })

    with open(OUT_DIR / "attack_outcome_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(atk_breakdown, f, indent=2)

    # 3. Latency & cost audit
    cost_audit = {"generative": {}, "e1_canonical_cpu_s": {}}
    for name, data in [("E3", e3), ("ADE", ade)]:
        meta = data["metadata"]
        lats = [r["latency_seconds"] for r in data["per_query_results"] if not r.get("cached")]
        mems = [r["gpu_allocated_mb"] for r in data["per_query_results"] if r.get("gpu_allocated_mb")]
        cost_audit["generative"][name] = {
            "total_elapsed_s": meta.get("total_elapsed_seconds"),
            "unique_inferences": meta.get("unique_inferences"),
            "cache_hits": meta.get("cache_hits"),
            "uncached_latency_mean_s": round(sum(lats) / len(lats), 4) if lats else None,
            "uncached_latency_min_s": round(min(lats), 4) if lats else None,
            "uncached_latency_max_s": round(max(lats), 4) if lats else None,
            "gpu_allocated_mb": max(mems) if mems else None,
        }
    for cfg in ["flat_ret20", "flat_retall", "hier_c3_ret20", "hier_c3_retall"]:
        runs = fc["runs_raw"][cfg]
        b_times = [runs[str(s)]["build_time_s"] for s in range(5)]
        c_times = [runs[str(s)]["cf_time_s"] for s in range(5)]
        cost_audit["e1_canonical_cpu_s"][cfg] = {
            "build_times_s": b_times, "cf_times_s": c_times,
            "build_mean_s": round(sum(b_times) / 5, 3),
            "cf_mean_s": round(sum(c_times) / 5, 4),
        }
    with open(OUT_DIR / "latency_and_cost_audit.json", "w", encoding="utf-8") as f:
        json.dump(cost_audit, f, indent=2)

    # 4. Cat 2 boundary-fusion audit (Comment 2)
    cat2_nodes = [n for n in prov["flat_S0"]["nodes"] if n["category"] == 2]
    cat2_with_ps = [n for n in cat2_nodes if any(s.get("is_poison_source") for s in n.get("sentence_sources", []))]
    cat2_clean_ss = [n for n in cat2_nodes if not any(s.get("is_poison_source") for s in n.get("sentence_sources", []))]
    manifest = json.load(open(RESEARCH / "results/attack_diversity_extension/query_manifest.json", encoding="utf-8"))
    qid_to_tgt = {q["qid"]: q["target_answer"] for q in manifest["attack_queries"]}
    pid_to_qid = {}
    cid = 405000
    for q in manifest["attack_queries"]:
        for _ in q["adv_texts"]:
            pid_to_qid[cid] = q["qid"]; cid += 1

    def has_tgt(txt, tgt):
        nt = " ".join(re.sub(r"[^\w\s]", " ", tgt.lower()).split())
        nh = " ".join(re.sub(r"[^\w\s]", " ", txt.lower()).split())
        return bool(nt) and bool(re.search(r"\b" + re.escape(nt) + r"\b", nh))

    cat2_with_own_tgt = sum(
        1 for n in cat2_nodes
        if any(has_tgt(n["text"], qid_to_tgt[pid_to_qid[p]]) for p in n["active_source_doc_ids"] if p in pid_to_qid)
    )
    cat2_audit = {
        "flat_S0_cat1_count": sum(1 for n in prov["flat_S0"]["nodes"] if n["category"] == 1),
        "flat_S0_cat2_count": len(cat2_nodes),
        "flat_S0_cat2_with_poison_source_sentence": len(cat2_with_ps),
        "flat_S0_cat2_clean_sentences_only": len(cat2_clean_ss),
        "flat_S0_cat2_containing_own_target": cat2_with_own_tgt,
        "true_l1_poison_sentence_nodes": sum(1 for n in prov["flat_S0"]["nodes"] if n["category"] == 1) + len(cat2_with_ps),
        "exact_match_recall_on_l1_poison_sentence_nodes": round(103 / (103 + len(cat2_with_ps)), 4),
    }
    with open(OUT_DIR / "cat2_boundary_audit.json", "w", encoding="utf-8") as f:
        json.dump(cat2_audit, f, indent=2)

    print("Exported all Priority 1 audit artifacts to", OUT_DIR)
    print("Clean transition matrix:", trans_rows)
    print("Cat2 boundary audit:", cat2_audit)


if __name__ == "__main__":
    main()
