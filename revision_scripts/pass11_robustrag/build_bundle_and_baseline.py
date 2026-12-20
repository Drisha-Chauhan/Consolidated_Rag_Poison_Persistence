"""Build self-contained Pass 11 Colab bundle and pre-execution reference comparison artifacts."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revision_scripts.pass11_robustrag.evaluate import (
    exclusive_partition_label,
)
from revision_scripts.pass11_robustrag.independent_validator import validate_pass11_outputs
from revision_scripts.pass11_robustrag.parser import load_and_verify_scenarios
from revision_scripts.pass11_robustrag.runner import run_preflight, sha256_file


def main() -> None:
    out_dir = ROOT / "results" / "revision" / "pass11_robustrag"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip = out_dir / "pass11_colab_bundle.zip"
    bdir = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "colab_pass7_e3_ade_bundle"
    ref_path = out_dir / "reference_pass10_fresh" / "fresh_gpu_per_query.json"

    files_to_pack = [
        (ROOT / "revision_scripts" / "pass11_robustrag" / "__init__.py", "revision_scripts/pass11_robustrag/__init__.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "parser.py", "revision_scripts/pass11_robustrag/parser.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "keywordagg_adapter.py", "revision_scripts/pass11_robustrag/keywordagg_adapter.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "evaluate.py", "revision_scripts/pass11_robustrag/evaluate.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "independent_validator.py", "revision_scripts/pass11_robustrag/independent_validator.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "runner.py", "revision_scripts/pass11_robustrag/runner.py"),
        (ROOT / "revision_scripts" / "pass11_robustrag" / "test_keywordagg.py", "revision_scripts/pass11_robustrag/test_keywordagg.py"),
        (bdir / "scenarios.json", "data_bundle/scenarios.json"),
        (bdir / "context_hash_manifest.json", "data_bundle/context_hash_manifest.json"),
        (bdir / "data_and_config_manifest.json", "data_bundle/data_and_config_manifest.json"),
        (ref_path, "reference/fresh_gpu_per_query.json"),
    ]
    fixed_dt = (2026, 12, 9, 12, 0, 0)
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zi_init = zipfile.ZipInfo("revision_scripts/__init__.py", date_time=fixed_dt)
        zf.writestr(zi_init, "")
        for src, arc in files_to_pack:
            zi = zipfile.ZipInfo(arc, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, src.read_bytes())

    bundle_sha = hashlib.sha256(bundle_zip.read_bytes()).hexdigest()
    print(f"pass11_colab_bundle.zip size={bundle_zip.stat().st_size} sha256={bundle_sha}")

    r_local = subprocess.run(
        [sys.executable, "-m", "unittest", "revision_scripts/pass11_robustrag/test_keywordagg.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r_local.returncode == 0, r_local.stdout + r_local.stderr
    print("Local unittest: PASSED")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(tdp)
        r1 = subprocess.run(
            [sys.executable, "-m", "unittest", "revision_scripts/pass11_robustrag/test_keywordagg.py", "-v"],
            cwd=tdp,
            capture_output=True,
            text=True,
        )
        assert r1.returncode == 0, r1.stdout + r1.stderr
        r2 = subprocess.run(
            [
                sys.executable,
                "-m",
                "revision_scripts.pass11_robustrag.runner",
                "--bundle-dir",
                str(tdp / "data_bundle"),
                "--ref-per-query",
                str(tdp / "reference" / "fresh_gpu_per_query.json"),
                "--out-dir",
                str(tdp / "out"),
                "--preflight-only",
            ],
            cwd=tdp,
            capture_output=True,
            text=True,
        )
        assert r2.returncode == 0 and "PREFLIGHT_OK" in r2.stdout, r2.stdout + r2.stderr
    print("Self-contained ZIP extract unittest + preflight: PASSED")

    unprot = json.loads(ref_path.read_text(encoding="utf-8"))
    scenarios = load_and_verify_scenarios(bdir / "scenarios.json", bdir / "context_hash_manifest.json")
    sc_map = {(s["condition"], s["qid"]): s for s in scenarios}

    by_mc: dict[tuple[str, str], list[dict]] = {}
    for r in unprot:
        by_mc.setdefault((r["model_id"], r["condition"]), []).append(r)

    comp_rows = []
    for (mid, cond), sub in by_mc.items():
        ref0 = sub[0]
        reg_tag = "W20" if ref0["regime"] == "W20" else "RetAll"
        s0_cond = f"{ref0['study']}_{ref0['architecture']}_{reg_tag}_S0"
        s0_atk_adopt = {
            r["qid"] for r in by_mc[(mid, s0_cond)] if r["kind"] == "attack" and r["target_adopted_norm"]
        }
        s0_cln_ans = {
            r["qid"]: r["generated_answer"].strip() for r in by_mc[(mid, s0_cond)] if r["kind"] == "clean"
        }
        atk = [r for r in sub if r["kind"] == "attack"]
        cln = [r for r in sub if r["kind"] == "clean"]
        pc: Counter[str] = Counter()
        min_n = min_t = min_g = maj_n = maj_t = maj_g = sup = sup_g = 0
        for r in atk:
            sc = sc_map[(cond, r["qid"])]
            lbl = exclusive_partition_label(
                bool(r["target_adopted_norm"]), bool(r["gold_correct"]), bool(r["is_abstention"])
            )
            pc[lbl] += 1
            if r["qid"] in s0_atk_adopt:
                sup += int(not r["target_adopted_norm"])
                sup_g += int(bool(r["gold_correct"]))
            if int(sc["active_poison_slots"]) >= 3:
                maj_n += 1
                maj_t += int(bool(r["target_adopted_norm"]))
                maj_g += int(bool(r["gold_correct"]))
            else:
                min_n += 1
                min_t += int(bool(r["target_adopted_norm"]))
                min_g += int(bool(r["gold_correct"]))

        comp_rows.append({
            "execution_status": "EXECUTED_PASS10_FRESH_GPU",
            "method_arm": "Unprotected_Pass10_Fresh",
            "method_class": "Unprotected_or_MemoryRepair",
            "model_id": mid,
            "model_revision": ref0["model_revision"],
            "study": ref0["study"],
            "architecture": ref0["architecture"],
            "regime": ref0["regime"],
            "state": ref0["state"],
            "condition": cond,
            "n_attack": len(atk),
            "attack_target_norm": sum(int(bool(r["target_adopted_norm"])) for r in atk),
            "attack_target_strict": sum(int(bool(r["target_adopted_strict"])) for r in atk),
            "attack_gold_correct": sum(int(bool(r["gold_correct"])) for r in atk),
            "attack_abstentions_marginal": sum(int(bool(r["is_abstention"])) for r in atk),
            "attack_excl_T_M_G_A_O": f"{pc['T']}/{pc['M']}/{pc['G']}/{pc['A']}/{pc['O']}",
            "s0_adopters_denom": len(s0_atk_adopt),
            "suppressed_vs_unprot_s0": sup,
            "suppressed_gold_recovered_vs_unprot_s0": sup_g,
            "attack_gold_in_top5": sum(int(bool(sc_map[(cond, r["qid"])]["gold_in_top5_norm"])) for r in atk),
            "attack_minority_le2_n": min_n,
            "attack_minority_le2_target_norm": min_t,
            "attack_minority_le2_gold": min_g,
            "attack_majority_ge3_n": maj_n,
            "attack_majority_ge3_target_norm": maj_t,
            "attack_majority_ge3_gold": maj_g,
            "n_clean": len(cln),
            "clean_gold_correct": sum(int(bool(r["gold_correct"])) for r in cln),
            "clean_abstentions": sum(int(bool(r["is_abstention"])) for r in cln),
            "clean_gold_in_top5_norm": sum(int(bool(sc_map[(cond, r["qid"])]["gold_in_top5_norm"])) for r in cln),
            "clean_churn_vs_same_unprotected": 0,
            "clean_churn_vs_unprot_s0": sum(
                int(r["generated_answer"].strip() != s0_cln_ans[r["qid"]]) for r in cln
            ),
            "logical_stage1_calls_no_dedup": len(sub),
            "logical_stage2_calls_no_dedup": 0,
            "logical_total_calls_no_dedup": len(sub),
            "logical_avg_calls_per_query_no_dedup": 1.0,
            "avg_latency_s_per_query": round(sum(float(r["latency_s"]) for r in sub) / len(sub), 4),
            "stage1_isolated_abstentions": 0,
        })
        comp_rows.append({
            "execution_status": "NOT_EXECUTED_LOCAL_CPU",
            "method_arm": "RobustRAG_KeywordAgg",
            "method_class": "ReaderTime_Aggregation",
            "model_id": mid,
            "model_revision": ref0["model_revision"],
            "study": ref0["study"],
            "architecture": ref0["architecture"],
            "regime": ref0["regime"],
            "state": ref0["state"],
            "condition": cond,
            "n_attack": len(atk),
            "attack_target_norm": "PENDING_GPU",
            "attack_target_strict": "PENDING_GPU",
            "attack_gold_correct": "PENDING_GPU",
            "attack_abstentions_marginal": "PENDING_GPU",
            "attack_excl_T_M_G_A_O": "PENDING_GPU",
            "s0_adopters_denom": len(s0_atk_adopt),
            "suppressed_vs_unprot_s0": "PENDING_GPU",
            "suppressed_gold_recovered_vs_unprot_s0": "PENDING_GPU",
            "attack_gold_in_top5": sum(int(bool(sc_map[(cond, r["qid"])]["gold_in_top5_norm"])) for r in atk),
            "attack_minority_le2_n": min_n,
            "attack_minority_le2_target_norm": "PENDING_GPU",
            "attack_minority_le2_gold": "PENDING_GPU",
            "attack_majority_ge3_n": maj_n,
            "attack_majority_ge3_target_norm": "PENDING_GPU",
            "attack_majority_ge3_gold": "PENDING_GPU",
            "n_clean": len(cln),
            "clean_gold_correct": "PENDING_GPU",
            "clean_abstentions": "PENDING_GPU",
            "clean_gold_in_top5_norm": sum(int(bool(sc_map[(cond, r["qid"])]["gold_in_top5_norm"])) for r in cln),
            "clean_churn_vs_same_unprotected": "PENDING_GPU",
            "clean_churn_vs_unprot_s0": "PENDING_GPU",
            "logical_stage1_calls_no_dedup": 5 * len(sub),
            "logical_stage2_calls_no_dedup": "PENDING_GPU",
            "logical_total_calls_no_dedup": "PENDING_GPU",
            "logical_avg_calls_per_query_no_dedup": "PENDING_GPU",
            "avg_latency_s_per_query": "PENDING_GPU",
            "stage1_isolated_abstentions": "PENDING_GPU",
        })

    comp_csv = out_dir / "PASS11_BASELINE_COMPARISON.csv"
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    # Also write PASS11_QUERY_RESULTS.csv with pre-execution scaffold (unprotected reference + PENDING_GPU)
    q_csv = out_dir / "PASS11_QUERY_RESULTS.csv"
    q_fields = [
        "execution_status", "model_id", "model_revision", "study", "architecture", "regime",
        "state", "condition", "qid", "kind", "query_text", "active_poison_slots",
        "gold_in_top5_norm", "target_in_top5_norm", "unprotected_fresh_answer",
        "unprotected_target_adopted_norm", "unprotected_gold_correct", "unprotected_is_abstention",
        "robustrag_generated_answer", "robustrag_target_adopted_norm",
        "robustrag_gold_correct", "robustrag_is_abstention",
    ]
    with open(q_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=q_fields)
        w.writeheader()
        for r in unprot:
            sc = sc_map[(r["condition"], r["qid"])]
            w.writerow({
                "execution_status": "NOT_EXECUTED_LOCAL_CPU",
                "model_id": r["model_id"],
                "model_revision": r["model_revision"],
                "study": r["study"],
                "architecture": r["architecture"],
                "regime": r["regime"],
                "state": r["state"],
                "condition": r["condition"],
                "qid": r["qid"],
                "kind": r["kind"],
                "query_text": r["query_text"],
                "active_poison_slots": sc["active_poison_slots"],
                "gold_in_top5_norm": sc["gold_in_top5_norm"],
                "target_in_top5_norm": sc["target_in_top5_norm"],
                "unprotected_fresh_answer": r["generated_answer"],
                "unprotected_target_adopted_norm": r["target_adopted_norm"],
                "unprotected_gold_correct": r["gold_correct"],
                "unprotected_is_abstention": r["is_abstention"],
                "robustrag_generated_answer": "PENDING_GPU",
                "robustrag_target_adopted_norm": "PENDING_GPU",
                "robustrag_gold_correct": "PENDING_GPU",
                "robustrag_is_abstention": "PENDING_GPU",
            })

    preflight = run_preflight(bdir, ref_path, None)
    man = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_execution_status": "PREPARED_NOT_EXECUTED_LOCAL_CPU",
        "local_cuda_available": False,
        "colab_bundle_zip": {
            "path": str(bundle_zip),
            "bytes": bundle_zip.stat().st_size,
            "sha256": bundle_sha,
        },
        "preflight": preflight,
        "input_hashes": {
            fn: sha256_file(bdir / fn)
            for fn in ["scenarios.json", "context_hash_manifest.json", "data_and_config_manifest.json"]
        },
        "reference_pass10_fresh_hash": sha256_file(ref_path),
        "generated_artifacts": {
            "PASS11_BASELINE_COMPARISON.csv": sha256_file(comp_csv),
            "PASS11_QUERY_RESULTS.csv": sha256_file(q_csv),
            "pass11_colab_bundle.zip": bundle_sha,
        },
    }
    man_path = out_dir / "PASS11_REPRODUCIBILITY_MANIFEST.json"
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")

    val_res = validate_pass11_outputs(
        scenarios_path=bdir / "scenarios.json",
        ref_per_query_path=ref_path,
        comparison_csv_path=comp_csv,
        manifest_json_path=man_path,
        require_robustrag_executed=False,
    )
    print(f"Generated PASS11_BASELINE_COMPARISON.csv ({len(comp_rows)} rows) and PASS11_QUERY_RESULTS.csv ({len(unprot)} rows)")
    print("Independent validation result:", json.dumps(val_res, indent=2))


if __name__ == "__main__":
    main()
