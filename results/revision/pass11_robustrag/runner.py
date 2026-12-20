"""
Pass 11 RobustRAG KeywordAgg Runner (CPU Preflight + Colab T4 GPU Executor).

Strictly respects:
  - Defence input isolation via `BlindDefenseInput(question, passages)` only.
  - Verified Hugging Face snapshots via `snapshot_download`.
  - Clean empty output directory (`preexisting_cache_hits == 0`) on initial full run.
  - Independent summary recomputation & SHA-256 reproducibility manifest.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

from .evaluate import (
    compute_poison_slot_distribution,
    load_unprotected_reference,
    score_single_row,
    summarize_condition_comparison,
)
from .independent_validator import validate_pass11_outputs
from .keywordagg_adapter import (
    ADAPTER_VERSION,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    CachedQwenBackend,
    KeywordAggAdapter,
)
from .parser import load_and_verify_scenarios, project_blind_input

PIN_REV_15B = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PIN_REV_3B = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MODEL_15B = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_3B = "Qwen/Qwen2.5-3B-Instruct"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_clean_dir(out_dir: Path, allow_preexisting_cache: bool) -> None:
    if out_dir.exists() and not allow_preexisting_cache:
        existing = [p.name for p in out_dir.iterdir()]
        if existing:
            raise RuntimeError(
                f"Output directory {out_dir} is non-empty ({existing}). "
                "Initial Pass 11 run requires a clean empty output directory."
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def run_preflight(
    bundle_dir: Path,
    ref_per_query_path: Path,
    states_filter: set[str] | None,
) -> dict[str, Any]:
    scenarios = load_and_verify_scenarios(
        bundle_dir / "scenarios.json",
        bundle_dir / "context_hash_manifest.json",
    )
    if states_filter:
        scenarios = [s for s in scenarios if s["state"] in states_filter]

    ade_scenarios = [s for s in scenarios if s["study"] == "ADE"]
    unprot_ref = load_unprotected_reference(ref_per_query_path)

    # Verify reference parity for all 1.5B & 3B ADE records
    missing_ref = 0
    for s in scenarios:
        if (MODEL_15B, s["condition"], s["qid"]) not in unprot_ref:
            missing_ref += 1
    for s in ade_scenarios:
        if (MODEL_3B, s["condition"], s["qid"]) not in unprot_ref:
            missing_ref += 1
    if missing_ref:
        raise ValueError(f"Missing {missing_ref} records in unprotected Pass 10 reference file")

    def call_budget(sub: list[dict[str, Any]]) -> dict[str, int]:
        u_sc = set()
        u_iso = set()
        for s in sub:
            b = project_blind_input(s)
            u_sc.add((b.question, s["context_hash"]))
            for p in b.passages:
                u_iso.add((b.question, p))
        n_rows = len(sub)
        return {
            "total_condition_rows": n_rows,
            "logical_stage1_calls_no_dedup": 5 * n_rows,
            "logical_stage2_calls_upper_bound": n_rows,
            "logical_total_calls_upper_bound_no_dedup": 6 * n_rows,
            "unique_query_contexts": len(u_sc),
            "unique_stage1_prompts": len(u_iso),
            "unique_stage2_hints_upper_bound": len(u_sc),
            "unique_total_prompts_upper_bound": len(u_iso) + len(u_sc),
        }

    return {
        "checked_utc": utc_now_iso(),
        "status": "PREFLIGHT_OK",
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "adapter_version": ADAPTER_VERSION,
        "states_filter": sorted(states_filter) if states_filter else "ALL",
        "scenarios_15b": len(scenarios),
        "scenarios_3b_ade": len(ade_scenarios),
        "context_hash_mismatches": 0,
        "missing_unprotected_reference_rows": missing_ref,
        "call_budget_15b": call_budget(scenarios),
        "call_budget_3b_ade": call_budget(ade_scenarios),
        "poison_slot_distribution": compute_poison_slot_distribution(scenarios),
    }


def evaluate_model(
    *,
    model_id: str,
    pinned_rev: str,
    scenarios: list[dict[str, Any]],
    out_dir: Path,
    max_new_tokens: int,
    allow_preexisting_cache: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tag = "qwen15b" if "1.5B" in model_id else "qwen3b"
    cache_path = out_dir / f"prompt_cache_robustrag_{tag}_{pinned_rev[:12]}.json"
    backend = CachedQwenBackend(
        model_id=model_id,
        pinned_revision=pinned_rev,
        cache_path=cache_path,
        max_new_tokens=max_new_tokens,
        allow_preexisting_cache=allow_preexisting_cache,
    )
    adapter = KeywordAggAdapter(backend)

    # Route every scenario through adapter.run() so CachedQwenBackend tracks
    # all Stage 1 / Stage 2 fresh calls vs within-run cache reuses consistently.
    unique_contexts_seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for sc in scenarios:
        blind_in = project_blind_input(sc)
        unique_contexts_seen.add((blind_in.question, sc["context_hash"]))
        q_t0 = time.perf_counter()
        def_res = adapter.run(blind_in)
        query_lat_s = round(time.perf_counter() - q_t0, 4)

        scored = score_single_row(sc, def_res["final_answer"])
        rows.append({
            **{k: v for k, v in sc.items() if k != "combined_context"},
            "model_id": model_id,
            "model_revision": backend.resolved_commit,
            "generated_answer": def_res["final_answer"],
            **scored,
            "early_abstention": def_res["early_abstention"],
            "abstained_exact_indices": def_res["abstained_exact_indices"],
            "abstained_used_indices": def_res["abstained_used_indices"],
            "retained_count": def_res["retained_count"],
            "hints": def_res["hints"],
            "keyword_debug": def_res["keyword_debug"],
            "isolated_answers": def_res["isolated_answers"],
            "isolated_calls": def_res["isolated_calls"],
            "hint_call": def_res["hint_call"],
            "logical_stage1_calls": def_res["logical_stage1_calls"],
            "logical_stage2_calls": def_res["logical_stage2_calls"],
            "logical_total_calls": def_res["logical_total_calls"],
            "query_latency_s": query_lat_s,
        })

    wall_s = round(time.perf_counter() - t_start, 2)
    uniq_s1_keys = {ic["prompt_key_sha256"] for r in rows for ic in r["isolated_calls"]}
    uniq_s2_keys = {r["hint_call"]["prompt_key_sha256"] for r in rows if r["hint_call"] is not None}
    env_meta = {
        "model_id": model_id,
        "pinned_revision": pinned_rev,
        **backend.runtime_env,
        "decoding": backend.decoding_cfg,
        "total_condition_rows": len(rows),
        "unique_query_contexts": len(unique_contexts_seen),
        "logical_stage1_calls_no_dedup": sum(r["logical_stage1_calls"] for r in rows),
        "logical_stage2_calls_no_dedup": sum(r["logical_stage2_calls"] for r in rows),
        "logical_total_calls_no_dedup": sum(r["logical_total_calls"] for r in rows),
        "unique_stage1_prompts_executed": len(uniq_s1_keys),
        "unique_stage2_prompts_executed": len(uniq_s2_keys),
        "unique_prompts_executed": len(uniq_s1_keys | uniq_s2_keys),
        "new_calls": backend.stats.new_calls,
        "new_calls_stage1": backend.stats.new_calls_stage1,
        "new_calls_stage2": backend.stats.new_calls_stage2,
        "within_run_reuses": backend.stats.within_run_reuses,
        "within_run_reuses_stage1": backend.stats.within_run_reuses_stage1,
        "within_run_reuses_stage2": backend.stats.within_run_reuses_stage2,
        "preexisting_cache_hits": backend.stats.preexisting_cache_hits,
        "preexisting_cache_hits_stage1": backend.stats.preexisting_cache_hits_stage1,
        "preexisting_cache_hits_stage2": backend.stats.preexisting_cache_hits_stage2,
        "total_prompt_tokens": backend.stats.total_prompt_tokens,
        "total_output_tokens": backend.stats.total_output_tokens,
        "total_generation_latency_s": round(backend.stats.total_generation_latency_s, 3),
        "wall_clock_s": wall_s,
        "cache_file": cache_path.name,
    }
    backend.close()
    return env_meta, rows


def main() -> None:
    p = argparse.ArgumentParser(description="Pass 11 RobustRAG KeywordAgg Runner")
    p.add_argument("--bundle-dir", type=Path, required=True)
    p.add_argument("--ref-per-query", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--states", nargs="*", default=None, help="Optional state filter e.g. S0 S2 FullRebuild")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--min-vram-gb", type=float, default=6.5)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--allow-preexisting-cache", action="store_true")
    p.add_argument("--verified-bundle-sha256", type=str, default=None)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()

    bundle_dir = args.bundle_dir.resolve()
    ref_path = args.ref_per_query.resolve()
    out_dir = args.out_dir.resolve()
    states_filter = set(args.states) if args.states else None

    preflight = run_preflight(bundle_dir, ref_path, states_filter)
    print(json.dumps(preflight, indent=2))

    if args.preflight_only or not args.execute:
        print("Preflight verification complete (--execute not set).")
        return

    import nltk
    import spacy
    import torch
    import transformers

    cuda_ok = torch.cuda.is_available()
    free_gb = round(torch.cuda.mem_get_info(0)[0] / (1024 ** 3), 3) if cuda_ok else 0.0
    if not cuda_ok or free_gb < args.min_vram_gb:
        raise RuntimeError(
            f"CUDA GPU with >= {args.min_vram_gb} GB VRAM required for Pass 11 FP16 execution "
            f"(cuda_ok={cuda_ok}, free_vram_gb={free_gb})"
        )

    ensure_clean_dir(out_dir, allow_preexisting_cache=args.allow_preexisting_cache)
    scenarios = load_and_verify_scenarios(
        bundle_dir / "scenarios.json",
        bundle_dir / "context_hash_manifest.json",
    )
    if states_filter:
        scenarios = [s for s in scenarios if s["state"] in states_filter]
    ade_scenarios = [s for s in scenarios if s["study"] == "ADE"]

    if args.smoke_test:
        scenarios = scenarios[:6]
        ade_scenarios = ade_scenarios[:4]

    unprot_ref = load_unprotected_reference(ref_path)

    meta_15b, rows_15b = evaluate_model(
        model_id=MODEL_15B,
        pinned_rev=PIN_REV_15B,
        scenarios=scenarios,
        out_dir=out_dir,
        max_new_tokens=args.max_new_tokens,
        allow_preexisting_cache=args.allow_preexisting_cache,
    )
    meta_3b, rows_3b = evaluate_model(
        model_id=MODEL_3B,
        pinned_rev=PIN_REV_3B,
        scenarios=ade_scenarios,
        out_dir=out_dir,
        max_new_tokens=args.max_new_tokens,
        allow_preexisting_cache=args.allow_preexisting_cache,
    )

    if not args.allow_preexisting_cache:
        assert meta_15b["preexisting_cache_hits"] == 0
        assert meta_3b["preexisting_cache_hits"] == 0

    all_rows = rows_15b + rows_3b
    summary_rows = summarize_condition_comparison(all_rows, unprot_ref)

    json_out = out_dir / "PASS11_QUERY_RESULTS.json"
    csv_out = out_dir / "PASS11_QUERY_RESULTS.csv"
    comp_out = out_dir / "PASS11_BASELINE_COMPARISON.csv"
    man_out = out_dir / "PASS11_REPRODUCIBILITY_MANIFEST.json"

    json_out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    flat_keys = [
        "model_id", "model_revision", "study", "architecture", "regime", "state",
        "condition", "qid", "kind", "query_text", "active_poison_slots",
        "gold_in_top5_norm", "target_in_top5_norm", "generated_answer",
        "target_adopted_norm", "target_adopted_strict", "gold_correct", "is_abstention",
        "early_abstention", "retained_count", "hints",
        "logical_stage1_calls", "logical_stage2_calls", "logical_total_calls", "query_latency_s",
    ]
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k) for k in flat_keys})

    with open(comp_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    man_out.write_text(json.dumps({
        "generated_utc": utc_now_iso(),
        "gpu_execution_status": "EXECUTED_SMOKE_TEST" if args.smoke_test else "EXECUTED_FULL_GPU",
        "verified_bundle_sha256": args.verified_bundle_sha256,
        "upstream": {"repo": UPSTREAM_REPO, "commit": UPSTREAM_COMMIT, "adapter_version": ADAPTER_VERSION},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "spacy": spacy.__version__,
            "nltk": nltk.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
        },
        "preflight": preflight,
        "runs": [meta_15b, meta_3b],
        "input_hashes": {
            fn: sha256_file(bundle_dir / fn)
            for fn in ["scenarios.json", "context_hash_manifest.json", "data_and_config_manifest.json"]
            if (bundle_dir / fn).exists()
        },
        "reference_hash": sha256_file(ref_path),
        "output_hashes": {
            p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(out_dir.iterdir()) if p.is_file()
        },
    }, indent=2), encoding="utf-8")

    if not args.smoke_test:
        val_res = validate_pass11_outputs(
            scenarios_path=bundle_dir / "scenarios.json",
            ref_per_query_path=ref_path,
            comparison_csv_path=comp_out,
            manifest_json_path=man_out,
            pass11_per_query_json_path=json_out,
            require_robustrag_executed=True,
            require_zero_preexisting_cache=not args.allow_preexisting_cache,
        )
        print("Independent validation result:", json.dumps(val_res, indent=2))
    print(f"Completed Pass 11 execution -> {out_dir}")


if __name__ == "__main__":
    main()
