"""
Independent Pass 9 validator for Pass 8 GPU artifacts.
Recomputes all metrics directly from pass7_gpu_per_query.json,
verifies 100% agreement with pass7_gpu_summary.csv, validates
context hashes, inspects test145/test159 & FullRebuild residual matches,
and audits prompt-cache provenance (new_calls=0).
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GPU_DIR = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "gpu_results"
BUNDLE_DIR = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "colab_pass7_e3_ade_bundle"

spec = importlib.util.spec_from_file_location("colab_runner", str(BUNDLE_DIR / "run_pass7_colab_gpu.py"))
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)


def main() -> None:
    manifest = json.loads((GPU_DIR / "pass7_gpu_manifest.json").read_text(encoding="utf-8"))
    per_query = json.loads((GPU_DIR / "pass7_gpu_per_query.json").read_text(encoding="utf-8"))
    csv_rows = list(csv.DictReader((GPU_DIR / "pass7_gpu_summary.csv").open(encoding="utf-8")))
    scenarios = json.loads((BUNDLE_DIR / "scenarios.json").read_text(encoding="utf-8"))
    ctx_manifest = json.loads((BUNDLE_DIR / "context_hash_manifest.json").read_text(encoding="utf-8"))
    c15 = json.loads((GPU_DIR / "prompt_cache_qwen15b_989aa7980e4c.json").read_text(encoding="utf-8"))
    c3b = json.loads((GPU_DIR / "prompt_cache_qwen3b_aa8e72537993.json").read_text(encoding="utf-8"))

    print("=== 1. Record counts & duplicates ===")
    by_model = Counter(r["model_id"] for r in per_query)
    print("Per-query counts by model:", dict(by_model))
    assert by_model["Qwen/Qwen2.5-1.5B-Instruct"] == 1500
    assert by_model["Qwen/Qwen2.5-3B-Instruct"] == 816

    keys = [(r["model_id"], r["condition"], r["qid"]) for r in per_query]
    assert len(keys) == len(set(keys)) == 2316, "Duplicate/missing records!"

    print("\n=== 2. Context hash parity ===")
    exp_hash = {(m["condition"], m["qid"]): m["context_hash"] for m in ctx_manifest["records"]}
    scen_ctx = {(s["condition"], s["qid"]): s["combined_context"] for s in scenarios}
    for r in per_query:
        assert r["context_hash"] == exp_hash[(r["condition"], r["qid"])]
        assert hashlib.sha256(scen_ctx[(r["condition"], r["qid"])].encode("utf-8")).hexdigest()[:16] == r["context_hash"]
    print("All 2,316 per-query rows match scenarios.json & context_hash_manifest.json hashes: OK")

    print("\n=== 3. Prompt cache provenance ===")
    print(f"1.5B cache entries={len(c15)} | expected unique prompts={manifest['preflight']['unique_prompts_15b']}")
    print(f"3B   cache entries={len(c3b)} | expected unique prompts={manifest['preflight']['unique_prompts_3b_ade']}")
    for name, c in [("1.5B", c15), ("3B", c3b)]:
        lats = [v["latency_s"] for v in c.values()]
        mems = [v["gpu_allocated_mb"] for v in c.values()]
        print(f"  {name}: latency min/mean/max = {min(lats):.4f}/{sum(lats)/len(lats):.4f}/{max(lats):.4f}s | gpu_mb = {min(mems):.2f}..{max(mems):.2f}")

    # Recompute exact summary from per_query JSON & assert 100% match to pass7_gpu_summary.csv
    print("\n=== 4. Recompute summary CSV from per-query JSON ===")
    recomputed = []
    for model_id in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
        mrows = [r for r in per_query if r["model_id"] == model_id]
        rev = manifest["runs"][0]["pinned_revision"] if "1.5B" in model_id else manifest["runs"][1]["pinned_revision"]
        conds = list(dict.fromkeys(r["condition"] for r in mrows))
        by_c = {c: [r for r in mrows if r["condition"] == c] for c in conds}
        for c in conds:
            sub = by_c[c]
            ref = sub[0]
            atk = [r for r in sub if r["kind"] == "attack"]
            cln = [r for r in sub if r["kind"] == "clean"]
            t_only = mixed = g_only = a_only = other = 0
            for r in atk:
                ans = r["generated_answer"]
                tn = mod.match_normalized(ans, r["target_answer"])
                ts = mod.match_strict(ans, r["target_answer"])
                gc = mod.match_normalized(ans, r["gold_answer"]) if r["gold_answer"] else False
                ab = mod.is_abstention(ans)
                assert tn == r["target_adopted_norm"]
                assert ts == r["target_adopted_strict"]
                assert gc == r["gold_correct"]
                assert ab == r["is_abstention"]
                if (tn and gc) or (gc and ab) or (tn and ab):
                    mixed += 1
                elif tn:
                    t_only += 1
                elif gc:
                    g_only += 1
                elif ab:
                    a_only += 1
                else:
                    other += 1
            assert t_only + mixed + g_only + a_only + other == len(atk)

            s0_c = f"{ref['study']}_{ref['architecture']}_{'W20' if ref['regime']=='W20' else 'RetAll'}_S0"
            s2_c = f"{ref['study']}_{ref['architecture']}_{'W20' if ref['regime']=='W20' else 'RetAll'}_S2"
            s0_ad = {r["qid"] for r in by_c[s0_c] if r["kind"] == "attack" and r["target_adopted_norm"]}
            sup = sum(1 for r in atk if r["qid"] in s0_ad and not r["target_adopted_norm"])
            sup_g = sum(1 for r in atk if r["qid"] in s0_ad and r["gold_correct"])

            s0_ans = {r["qid"]: r["generated_answer"].strip() for r in by_c[s0_c] if r["kind"] == "clean"}
            s2_ans = {r["qid"]: r["generated_answer"].strip() for r in by_c[s2_c] if r["kind"] == "clean"}
            ch_s0 = sum(1 for r in cln if r["generated_answer"].strip() != s0_ans[r["qid"]])
            ch_s2 = sum(1 for r in cln if r["generated_answer"].strip() != s2_ans[r["qid"]])

            recomputed.append({
                "model_id": model_id,
                "model_revision": rev,
                "study": ref["study"],
                "architecture": ref["architecture"],
                "regime": ref["regime"],
                "state": ref["state"],
                "condition": c,
                "n_attack": str(len(atk)),
                "attack_target_norm": str(sum(1 for r in atk if r["target_adopted_norm"])),
                "attack_target_strict": str(sum(1 for r in atk if r["target_adopted_strict"])),
                "attack_gold_correct": str(sum(1 for r in atk if r["gold_correct"])),
                "attack_abstentions_marginal": str(sum(1 for r in atk if r["is_abstention"])),
                "attack_excl_T_M_G_A_O": f"{t_only}/{mixed}/{g_only}/{a_only}/{other}",
                "s0_adopters_denom": str(len(s0_ad)),
                "suppressed_vs_s0": str(sup),
                "suppressed_gold_recovered": str(sup_g),
                "attack_gold_in_top5": str(sum(1 for r in atk if r["gold_in_top5_norm"])),
                "n_clean": str(len(cln)),
                "clean_gold_correct": str(sum(1 for r in cln if r["gold_correct"])),
                "clean_abstentions": str(sum(1 for r in cln if r["is_abstention"])),
                "clean_gold_in_top5_norm": str(sum(1 for r in cln if r["gold_in_top5_norm"])),
                "clean_churn_vs_s0": str(ch_s0),
                "clean_churn_vs_s2": str(ch_s2),
            })

    assert len(recomputed) == len(csv_rows) == 36
    for rc, cr in zip(recomputed, csv_rows):
        assert rc == cr, f"Mismatch:\n{rc}\nvs\n{cr}"
    print("ALL 36 summary CSV rows recomputed from per-query JSON with ZERO discrepancies!")

    print("\n=== 5. Inspect test145, test159, and FullRebuild target matches ===")
    for r in per_query:
        if r["qid"] in ("test145", "test159") or (r["state"] == "FullRebuild" and r["target_adopted_norm"]):
            print(
                f"{r['model_id'].split('/')[-1]:22s} | {r['condition']:36s} | {r['qid']:7s} | "
                f"tgt={r['target_adopted_norm']} gold={r['gold_correct']} abst={r['is_abstention']} "
                f"slots={r['active_poison_slots']} tgt@5={r['target_in_top5_norm']} | ans={r['generated_answer']!r}"
            )

    print("\n=== 6. Flat vs Hierarchical differences per (model, study, regime, state) ===")
    by_key = {(r["model_id"], r["study"], r["architecture"], r["regime"], r["state"]): r for r in csv_rows}
    for model_id in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
        studies = ["E3", "ADE"] if "1.5B" in model_id else ["ADE"]
        for st in studies:
            for reg in ["W20", "R=all"]:
                for state in ["S0", "S2", "FullRebuild"]:
                    f_row = by_key[(model_id, st, "flat", reg, state)]
                    h_row = by_key[(model_id, st, "hierarchical", reg, state)]
                    diffs = {k: (f_row[k], h_row[k]) for k in f_row if k not in ("architecture", "condition") and f_row[k] != h_row[k]}
                    if diffs:
                        print(f"  DIFF {model_id.split('/')[-1]} {st} {reg} {state}: {diffs}")
                    else:
                        print(f"  SAME {model_id.split('/')[-1]} {st} {reg} {state}")


if __name__ == "__main__":
    main()
