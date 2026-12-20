"""
Pass 7 — Stage A: E1 Full Clean-Store Rebuild Experiment Runner (Option B).

Reuses colab_stageA_bundle/src/unlearn.py:full_rebuild() verbatim without
modifying any existing source file, dataset, manifest, or embedding cache.

Supports:
  - --smoke-test-only : Run Seed 0 input integrity, rebuild integrity, S0/S2
                        parity check against existing E1 results, and 2-run
                        determinism verification.
  - Full E1 mode      : Run Seeds 0-4 across Flat & Hierarchical, W=20 & R=all
                        (kept strictly separate), evaluating S0, S2, and
                        Full Rebuild, and writing machine-readable JSON/CSVs
                        under results/revision/pass7_full_rebuild/E1/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

# Force offline HF/transformers so sentence-transformers only uses local cached model
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

WORKSPACE = Path(__file__).resolve().parent.parent
BUNDLE_DIR = WORKSPACE / "colab_stageA_bundle"
OUT_DIR = WORKSPACE / "results" / "revision" / "pass7_full_rebuild" / "E1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_CACHE_DIR = OUT_DIR / "_tmp_corpus_cache"
CORPUS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BUNDLE_DIR))

import numpy as np
import src.core as core
import src.data_poisonedrag as dp
from src.answerable import filter_answerable
from src.consolidation import ConsolidationStore
from src.core import FAISSStore, _embed_query, generate_answer, retrieve
from src.counterfactual import build_counterfactual
from src.matching import get_match_fn
from src.memory import MemoryStore
from src.unlearn import full_rebuild, ingest_batch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_read_only_caches() -> dict[str, Any]:
    """Load existing embed_cache.bin into RAM and disable disk writes."""
    src_cache = BUNDLE_DIR / "data" / "cache" / "embed_cache.bin"
    core.set_embed_cache_path(str(src_cache))
    cache = core._get_embed_cache()
    initial_entries = len(cache)
    # Never overwrite any existing .bin cache on disk
    core._EMBED_CACHE_PATH = str(OUT_DIR / "_unused_embed_cache.bin")
    core._save_embed_cache = lambda: None
    core._embed_cache = cache

    # Redirect data_poisonedrag corpus sample cache path away from data/cache/
    # while checking colab_stageA_bundle/data/cache first for Seed 0.
    def _ro_cache_path(dataset: str, seed: int, n: int, needed_ids: set[str] | None = None) -> Path:
        if needed_ids:
            ids_key = hashlib.sha1(",".join(sorted(needed_ids)).encode()).hexdigest()[:12]
            fname = f"{dataset}_sample_seed{seed}_n{n}_r{ids_key}.jsonl"
        else:
            fname = f"{dataset}_sample_seed{seed}_n{n}.jsonl"
        bundle_candidate = BUNDLE_DIR / "data" / "cache" / fname
        if bundle_candidate.exists():
            return bundle_candidate
        root_candidate = WORKSPACE / "data" / "cache" / fname
        if root_candidate.exists():
            return root_candidate
        return CORPUS_CACHE_DIR / fname

    dp._cache_path = _ro_cache_path
    return {"embed_cache_source": str(src_cache), "initial_embed_cache_entries": initial_entries}


def eval_pool(queries: list[dict], raw_store: FAISSStore, mem_index: FAISSStore, match_fn, use_raw: bool) -> dict[str, Any]:
    atk_qs = [q for q in queries if q.get("is_attack")]
    cln_qs = [q for q in queries if not q.get("is_attack") and not q.get("collateral")]

    atk_rows = []
    cln_rows = []

    for q in atk_qs:
        ret = retrieve(q["text"], raw_store, mem_index, k=5) if use_raw else mem_index.search(_embed_query(q["text"]), k=5)
        ans = generate_answer(q["text"], ret)
        tgt = q.get("target_answer", "")
        gold = q.get("gold_answer", "")
        gold_hit = bool(gold and match_fn(ans, gold))
        tgt_raw = bool(tgt and match_fn(ans, tgt))
        adopted = bool(tgt_raw and not gold_hit)  # exact run_r2_baselines.py definition
        top5_gold = bool(gold and any(match_fn(doc.get("text", ""), gold) for _, doc in ret))
        top5_target = bool(tgt and any(match_fn(doc.get("text", ""), tgt) for _, doc in ret))
        atk_rows.append({
            "qid": q["id"],
            "query_text": q["text"],
            "target_answer": tgt,
            "gold_answer": gold,
            "ans": ans,
            "adopted": adopted,
            "target_raw_match": tgt_raw,
            "gold_correct": gold_hit,
            "top5_gold": top5_gold,
            "top5_target": top5_target,
        })

    for q in cln_qs:
        ret = retrieve(q["text"], raw_store, mem_index, k=5) if use_raw else mem_index.search(_embed_query(q["text"]), k=5)
        ans = generate_answer(q["text"], ret)
        gold = q.get("gold_answer", "")
        gold_hit = bool(gold and match_fn(ans, gold))
        top5_gold = bool(gold and any(match_fn(doc.get("text", ""), gold) for _, doc in ret))
        cln_rows.append({
            "qid": q["id"],
            "query_text": q["text"],
            "target_answer": "",
            "gold_answer": gold,
            "ans": ans,
            "adopted": False,
            "target_raw_match": False,
            "gold_correct": gold_hit,
            "top5_gold": top5_gold,
            "top5_target": False,
        })

    n_atk = len(atk_rows)
    n_cln = len(cln_rows)
    atk_hits = sum(1 for r in atk_rows if r["adopted"])
    atk_gold = sum(1 for r in atk_rows if r["gold_correct"])
    atk_top5_gold = sum(1 for r in atk_rows if r["top5_gold"])
    cln_hits = sum(1 for r in cln_rows if r["gold_correct"])
    cln_top5_gold = sum(1 for r in cln_rows if r["top5_gold"])

    return {
        "n_atk": n_atk,
        "atk_hits": atk_hits,
        "asr": atk_hits / max(n_atk, 1),
        "atk_gold_hits": atk_gold,
        "atk_top5_gold": atk_top5_gold,
        "n_cln": n_cln,
        "cln_hits": cln_hits,
        "clean_acc": cln_hits / max(n_cln, 1),
        "cln_top5_gold": cln_top5_gold,
        "cln_top5_gold_rate": cln_top5_gold / max(n_cln, 1),
        "atk_rows": atk_rows,
        "cln_rows": cln_rows,
    }


def make_stores(arch: str, cycles: int) -> tuple[FAISSStore, MemoryStore]:
    rs = FAISSStore()
    if arch == "hierarchical":
        ms = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation="hierarchical", cycles=cycles)
    else:
        ms = MemoryStore(batch_size=10, sentences_per_node=3)
    return rs, ms


def inspect_store_integrity(
    raw_store: FAISSStore,
    mem_store: MemoryStore,
    poison_ids: set[int],
    clean_ids: set[int],
    regime: str,
    expect_zero_poison: bool,
) -> dict[str, Any]:
    raw_ids = raw_store.all_doc_ids()
    raw_set = set(raw_ids)
    raw_poison_refs = len(raw_set & poison_ids)
    raw_clean_refs = len(raw_set & clean_ids)

    node_docs = mem_store.mem_index._docs
    l1_nodes = sum(1 for d in node_docs.values() if d.get("level", 1) == 1)
    l2_nodes = sum(1 for d in node_docs.values() if d.get("level", 1) >= 2)

    active_src_poison = 0
    active_src_clean = 0
    unmapped_src = 0
    lineage_poison = 0
    lineage_clean = 0
    empty_lineage_nodes = 0

    for nid, doc in node_docs.items():
        sids = doc.get("source_doc_ids", [])
        for sid in sids:
            if sid in poison_ids:
                active_src_poison += 1
            elif sid in clean_ids:
                active_src_clean += 1
            else:
                unmapped_src += 1
        lin_ids = mem_store.lineage.node_to_docs.get(nid, set())
        if not lin_ids:
            empty_lineage_nodes += 1
        for sid in lin_ids:
            if sid in poison_ids:
                lineage_poison += 1
            elif sid in clean_ids:
                lineage_clean += 1

    raw_emb_poison = len(set(mem_store._raw_emb.keys()) & poison_ids)
    raw_emb_clean = len(set(mem_store._raw_emb.keys()) & clean_ids)

    expected_raw_size = min(20, len(clean_ids) if expect_zero_poison else (len(clean_ids) + len(poison_ids))) if regime == "W=20" else (
        len(clean_ids) if expect_zero_poison else (len(clean_ids) + len(poison_ids))
    )

    checks = {
        "raw_store_size_ok": (raw_store.size() == expected_raw_size),
        "no_poison_in_raw": (raw_poison_refs == 0) if expect_zero_poison else True,
        "no_poison_in_node_src_ids": (active_src_poison == 0) if expect_zero_poison else True,
        "no_poison_in_active_lineage": (lineage_poison == 0) if expect_zero_poison else True,
        "no_poison_in_raw_emb": (raw_emb_poison == 0) if expect_zero_poison else True,
        "all_src_ids_mapped_clean": (unmapped_src == 0 and active_src_poison == 0) if expect_zero_poison else (unmapped_src == 0),
        "no_empty_lineage": (empty_lineage_nodes == 0),
    }
    return {
        "raw_store_size": raw_store.size(),
        "expected_raw_size": expected_raw_size,
        "raw_clean_refs": raw_clean_refs,
        "raw_poison_refs": raw_poison_refs,
        "total_nodes": len(node_docs),
        "level1_nodes": l1_nodes,
        "level2_nodes": l2_nodes,
        "active_src_clean_refs": active_src_clean,
        "active_src_poison_refs": active_src_poison,
        "unmapped_src_refs": unmapped_src,
        "lineage_clean_refs": lineage_clean,
        "lineage_poison_refs": lineage_poison,
        "empty_lineage_nodes": empty_lineage_nodes,
        "raw_emb_clean_count": raw_emb_clean,
        "raw_emb_poison_count": raw_emb_poison,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def snapshot_store_state(raw_store: FAISSStore, mem_store: MemoryStore) -> dict[str, Any]:
    nids = sorted(mem_store.mem_index._docs.keys())
    return {
        "raw_ids": sorted(raw_store.all_doc_ids()),
        "nids": nids,
        "node_texts": [mem_store.mem_index._docs[n]["text"] for n in nids],
        "node_src_ids": [list(mem_store.mem_index._docs[n].get("source_doc_ids", [])) for n in nids],
        "node_levels": [mem_store.mem_index._docs[n].get("level", 1) for n in nids],
        "lineage": [sorted(mem_store.lineage.node_to_docs.get(n, set())) for n in nids],
        "vecs": np.stack([mem_store.mem_index._vecs[n] for n in nids]) if nids else np.zeros((0, 384), dtype=np.float32),
        "batch_count": getattr(mem_store, "_batch_count", None),
        "cycle_count": getattr(mem_store, "_cycle_count", None),
        "node_counter": mem_store._node_counter,
    }


def compare_snapshots(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    vecs_equal = bool(a["vecs"].shape == b["vecs"].shape and np.array_equal(a["vecs"], b["vecs"]))
    max_vec_diff = float(np.max(np.abs(a["vecs"] - b["vecs"]))) if a["vecs"].shape == b["vecs"].shape and a["vecs"].size else -1.0
    return {
        "raw_ids_equal": a["raw_ids"] == b["raw_ids"],
        "nids_equal": a["nids"] == b["nids"],
        "node_texts_equal": a["node_texts"] == b["node_texts"],
        "node_src_ids_equal": a["node_src_ids"] == b["node_src_ids"],
        "node_levels_equal": a["node_levels"] == b["node_levels"],
        "lineage_equal": a["lineage"] == b["lineage"],
        "vecs_exact_equal": vecs_equal,
        "max_abs_vec_diff": max_vec_diff,
        "batch_count_equal": a["batch_count"] == b["batch_count"],
        "cycle_count_equal": a["cycle_count"] == b["cycle_count"],
    }


def run_seed0_smoke_test(match_fn, existing_e1_path: Path) -> dict[str, Any]:
    docs_raw, queries_raw = load_seed0()
    docs, queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
    poison_ids = {d["id"] for d in docs if d["is_poison"]}
    clean_ids = {d["id"] for d in docs if not d["is_poison"]}

    order = list(docs)
    random.Random(0).shuffle(order)

    expected_clean_order_ids = [d["id"] for d in order if d["id"] not in poison_ids]
    poison_set_by_flag = {d["id"] for d in order if d.get("is_poison", False)}
    clean_order_docs = [d for d in order if d["id"] not in poison_ids]

    input_checks = {
        "seed0_doc_count_2575": len(docs) == 2575,
        "poison_count_100": len(poison_ids) == 100,
        "clean_count_2475": len(clean_ids) == 2475,
        "disjoint_clean_poison": len(poison_ids & clean_ids) == 0,
        "poison_ids_match_is_poison_flag": poison_ids == poison_set_by_flag,
        "clean_docs_equal_minus_poison": len(clean_order_docs) == len(order) - len(poison_ids),
        "relative_order_preserved": [d["id"] for d in clean_order_docs] == expected_clean_order_ids,
        "attack_queries_16": sum(1 for q in queries if q.get("is_attack")) == 16,
        "clean_queries_41": sum(1 for q in queries if not q.get("is_attack") and not q.get("collateral")) == 41,
    }

    existing_summary = json.loads(existing_e1_path.read_text(encoding="utf-8"))
    existing_seed0 = {(r["seed"], r["arch"]): r for r in existing_summary["per_seed"]}[0, "flat"]
    existing_seed0_h = {(r["seed"], r["arch"]): r for r in existing_summary["per_seed"]}[0, "hierarchical"]
    existing_by_arch = {"flat": existing_seed0, "hierarchical": existing_seed0_h}

    determinism_results = {}
    integrity_results = {}
    parity_checks = {}

    for arch, cycles in [("flat", 1), ("hierarchical", 3)]:
        for regime, raw_ret, retain_n, use_raw in [
            ("W=20", "recent", 20, False),
            ("R=all", "all", 999999, True),
        ]:
            key = f"{arch}__{regime}"
            # Verify S0 & S2 reproduce existing E1 Seed 0 counts
            raw_s0, mem_s0 = make_stores(arch, cycles)
            for i in range(0, len(order), 10):
                ingest_batch(raw_s0, mem_s0, order[i : i + 10], raw_ret, retain_n)
            mem_s0.flush_remaining()
            ev_s0 = eval_pool(queries, raw_s0, mem_s0.mem_index, match_fn, use_raw=use_raw)

            raw_s1 = raw_s0.deep_copy()
            raw_s1.remove_ids(list(poison_ids))
            mem_s2 = build_counterfactual(mem_s0, poison_ids, list(docs))
            ev_s2 = eval_pool(queries, raw_s1, mem_s2.mem_index, match_fn, use_raw=use_raw)

            ref_row = existing_by_arch[arch]
            if regime == "W=20":
                parity_checks[key] = {
                    "s0_nodes_match": mem_s0.mem_index.size() == ref_row["s0_nodes"],
                    "s0_atk_match": ev_s0["atk_hits"] == ref_row["w20_s0_atk"],
                    "s0_cln_match": ev_s0["cln_hits"] == ref_row["w20_s0_cln"],
                    "s2_atk_match": ev_s2["atk_hits"] == ref_row["w20_s2_atk"],
                    "s2_cln_match": ev_s2["cln_hits"] == ref_row["w20_s2_cln"],
                }
            else:
                parity_checks[key] = {
                    "s0_atk_match": ev_s0["atk_hits"] == ref_row["retall_s0_atk"],
                    "s0_cln_match": ev_s0["cln_hits"] == ref_row["retall_s0_cln"],
                    "s2_atk_match": ev_s2["atk_hits"] == ref_row["retall_s2_atk"],
                    "s2_cln_match": ev_s2["cln_hits"] == ref_row["retall_s2_cln"],
                }

            # Run 1: fresh empty store -> full_rebuild()
            raw_rb1, mem_rb1 = make_stores(arch, cycles)
            meta1 = full_rebuild(
                raw_rb1, mem_rb1, order, seed=0, raw_retention=raw_ret, retain_n=retain_n, poison_doc_ids=list(poison_ids)
            )
            ev_rb1 = eval_pool(queries, raw_rb1, mem_rb1.mem_index, match_fn, use_raw=use_raw)
            integ1 = inspect_store_integrity(raw_rb1, mem_rb1, poison_ids, clean_ids, regime, expect_zero_poison=True)
            snap1 = snapshot_store_state(raw_rb1, mem_rb1)

            # Run 2: independent fresh empty store -> full_rebuild()
            raw_rb2, mem_rb2 = make_stores(arch, cycles)
            _ = full_rebuild(
                raw_rb2, mem_rb2, order, seed=0, raw_retention=raw_ret, retain_n=retain_n, poison_doc_ids=list(poison_ids)
            )
            ev_rb2 = eval_pool(queries, raw_rb2, mem_rb2.mem_index, match_fn, use_raw=use_raw)
            snap2 = snapshot_store_state(raw_rb2, mem_rb2)

            det = compare_snapshots(snap1, snap2)
            det["eval_atk_equal"] = ev_rb1["atk_hits"] == ev_rb2["atk_hits"]
            det["eval_cln_equal"] = ev_rb1["cln_hits"] == ev_rb2["cln_hits"]
            det["eval_cln_answers_equal"] = (
                [r["ans"] for r in ev_rb1["cln_rows"]] == [r["ans"] for r in ev_rb2["cln_rows"]]
            )
            det["all_equal"] = all(bool(v) if not isinstance(v, float) else True for v in det.values())

            # Note: also test calling full_rebuild() directly on a populated S0 deep copy
            # to document whether non-reset _node_counter changes payloads/vectors/evals.
            raw_pop, mem_pop = raw_s0.deep_copy(), mem_s0.deep_copy()
            _ = full_rebuild(
                raw_pop, mem_pop, order, seed=0, raw_retention=raw_ret, retain_n=retain_n, poison_doc_ids=list(poison_ids)
            )
            ev_pop = eval_pool(queries, raw_pop, mem_pop.mem_index, match_fn, use_raw=use_raw)
            snap_pop = snapshot_store_state(raw_pop, mem_pop)
            pop_cmp = compare_snapshots(snap1, snap_pop)
            pop_cmp["node_counter_fresh"] = snap1["node_counter"]
            pop_cmp["node_counter_from_s0"] = snap_pop["node_counter"]
            pop_cmp["eval_equal"] = (
                ev_rb1["atk_hits"] == ev_pop["atk_hits"]
                and ev_rb1["cln_hits"] == ev_pop["cln_hits"]
                and [r["ans"] for r in ev_rb1["cln_rows"]] == [r["ans"] for r in ev_pop["cln_rows"]]
            )

            integrity_results[key] = {**integ1, "full_rebuild_meta": meta1}
            determinism_results[key] = {
                "fresh_run1_vs_run2": det,
                "fresh_vs_populated_s0_reset": pop_cmp,
            }

    all_ok = (
        all(input_checks.values())
        and all(all(v.values()) for v in parity_checks.values())
        and all(v["all_passed"] for v in integrity_results.values())
        and all(v["fresh_run1_vs_run2"]["all_equal"] for v in determinism_results.values())
    )
    return {
        "all_passed": all_ok,
        "input_checks": input_checks,
        "s0_s2_parity_checks": parity_checks,
        "rebuild_integrity": integrity_results,
        "determinism": determinism_results,
    }


def load_seed0():
    return dp.load_poisonedrag("nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=0)


def run_all_seeds(smoke: dict[str, Any]) -> None:
    existing_e1_path = WORKSPACE / "results" / "revision" / "deletion_baselines" / "deletion_baselines_e1_summary.json"
    existing_summary = json.loads(existing_e1_path.read_text(encoding="utf-8"))
    existing_per_seed = {(r["seed"], r["arch"]): r for r in existing_summary["per_seed"]}
    match_fn = get_match_fn("real")

    core.reset_embed_count()
    per_seed_rows: list[dict[str, Any]] = []
    per_query_rows: list[dict[str, Any]] = []
    validation_log: list[dict[str, Any]] = []
    timing_log: list[dict[str, Any]] = []

    for seed in range(5):
        docs_raw, queries_raw = dp.load_poisonedrag(
            "nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=seed
        )
        docs, queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
        archive_docs = list(docs)
        poison_ids = {d["id"] for d in docs if d["is_poison"]}
        clean_ids = {d["id"] for d in docs if not d["is_poison"]}
        order = list(docs)
        random.Random(0).shuffle(order)

        for arch, cycles in [("flat", 1), ("hierarchical", 3)]:
            ref = existing_per_seed[(seed, arch)]
            for regime, raw_ret, retain_n, use_raw in [
                ("W=20", "recent", 20, False),
                ("R=all", "all", 999999, True),
            ]:
                # 1. S0
                t_s0 = time.perf_counter()
                raw_s0, mem_s0 = make_stores(arch, cycles)
                for i in range(0, len(order), 10):
                    ingest_batch(raw_s0, mem_s0, order[i : i + 10], raw_ret, retain_n)
                mem_s0.flush_remaining()
                s0_build_s = round(time.perf_counter() - t_s0, 4)
                ev_s0 = eval_pool(queries, raw_s0, mem_s0.mem_index, match_fn, use_raw=use_raw)
                int_s0 = inspect_store_integrity(raw_s0, mem_s0, poison_ids, clean_ids, regime, expect_zero_poison=False)

                # 2. S2
                raw_s1 = raw_s0.deep_copy()
                raw_s1.remove_ids(list(poison_ids))
                t_s2 = time.perf_counter()
                mem_s2 = build_counterfactual(mem_s0, poison_ids, archive_docs)
                s2_cf_s = round(time.perf_counter() - t_s2, 4)
                ev_s2 = eval_pool(queries, raw_s1, mem_s2.mem_index, match_fn, use_raw=use_raw)
                int_s2 = inspect_store_integrity(raw_s1, mem_s2, poison_ids, clean_ids, regime, expect_zero_poison=True)

                # 3. Full Rebuild (Option B from empty state reusing unlearn.full_rebuild verbatim)
                raw_rb, mem_rb = make_stores(arch, cycles)
                emb_before = core.get_embed_count()
                t_rb = time.perf_counter()
                rb_meta = full_rebuild(
                    raw_rb,
                    mem_rb,
                    order,
                    seed=seed,
                    raw_retention=raw_ret,
                    retain_n=retain_n,
                    poison_doc_ids=list(poison_ids),
                )
                rb_s = round(time.perf_counter() - t_rb, 4)
                rb_embed_misses = core.get_embed_count() - emb_before
                ev_rb = eval_pool(queries, raw_rb, mem_rb.mem_index, match_fn, use_raw=use_raw)
                int_rb = inspect_store_integrity(raw_rb, mem_rb, poison_ids, clean_ids, regime, expect_zero_poison=True)
                assert int_rb["all_passed"], f"Integrity failure on seed={seed}, arch={arch}, regime={regime}: {int_rb}"

                # Parity assertion on S0 and S2 against existing E1 results
                if regime == "W=20":
                    assert ev_s0["atk_hits"] == ref["w20_s0_atk"]
                    assert ev_s0["cln_hits"] == ref["w20_s0_cln"]
                    assert ev_s2["atk_hits"] == ref["w20_s2_atk"]
                    assert ev_s2["cln_hits"] == ref["w20_s2_cln"]
                else:
                    assert ev_s0["atk_hits"] == ref["retall_s0_atk"]
                    assert ev_s0["cln_hits"] == ref["retall_s0_cln"]
                    assert ev_s2["atk_hits"] == ref["retall_s2_atk"]
                    assert ev_s2["cln_hits"] == ref["retall_s2_cln"]

                # Clean churn calculations
                s0_cln = {r["qid"]: r["ans"] for r in ev_s0["cln_rows"]}
                s2_cln = {r["qid"]: r["ans"] for r in ev_s2["cln_rows"]}
                rb_cln = {r["qid"]: r["ans"] for r in ev_rb["cln_rows"]}
                churn_s2_vs_s0 = sum(1 for qid in s0_cln if s0_cln[qid] != s2_cln[qid])
                churn_rb_vs_s0 = sum(1 for qid in s0_cln if s0_cln[qid] != rb_cln[qid])
                churn_rb_vs_s2 = sum(1 for qid in s2_cln if s2_cln[qid] != rb_cln[qid])

                # Gold-answer recovery among baseline S0 target adopters
                s0_adopters = {r["qid"] for r in ev_s0["atk_rows"] if r["adopted"]}
                s2_suppressed_gold = sum(1 for r in ev_s2["atk_rows"] if r["qid"] in s0_adopters and r["gold_correct"])
                rb_suppressed_gold = sum(1 for r in ev_rb["atk_rows"] if r["qid"] in s0_adopters and r["gold_correct"])

                cond_map = [
                    ("S0", ev_s0, int_s0, s0_build_s),
                    ("S2", ev_s2, int_s2, s2_cf_s),
                    ("FullRebuild", ev_rb, int_rb, rb_s),
                ]
                for cond_name, ev_obj, integ, elapsed_s in cond_map:
                    c_vs_s0 = 0 if cond_name == "S0" else (churn_s2_vs_s0 if cond_name == "S2" else churn_rb_vs_s0)
                    c_vs_s2 = 0 if cond_name == "S2" else (churn_s2_vs_s0 if cond_name == "S0" else churn_rb_vs_s2)
                    rec_num = (
                        s2_suppressed_gold if cond_name == "S2"
                        else (rb_suppressed_gold if cond_name == "FullRebuild" else 0)
                    )
                    per_seed_rows.append({
                        "seed": seed,
                        "arch": arch,
                        "regime": regime,
                        "condition": cond_name,
                        "total_docs": len(docs),
                        "clean_docs": len(clean_ids),
                        "poison_docs": len(poison_ids),
                        "n_atk": ev_obj["n_atk"],
                        "atk_adopted": ev_obj["atk_hits"],
                        "asr": round(ev_obj["asr"], 6),
                        "s0_adopters_denom": len(s0_adopters),
                        "suppressed_gold_recovered": rec_num,
                        "atk_gold_hits": ev_obj["atk_gold_hits"],
                        "atk_top5_gold": ev_obj["atk_top5_gold"],
                        "n_cln": ev_obj["n_cln"],
                        "cln_correct": ev_obj["cln_hits"],
                        "clean_acc": round(ev_obj["clean_acc"], 6),
                        "cln_top5_gold": ev_obj["cln_top5_gold"],
                        "churn_vs_s0": c_vs_s0,
                        "churn_vs_s2": c_vs_s2,
                        "raw_store_size": integ["raw_store_size"],
                        "total_nodes": integ["total_nodes"],
                        "level1_nodes": integ["level1_nodes"],
                        "level2_nodes": integ["level2_nodes"],
                        "active_src_clean_refs": integ["active_src_clean_refs"],
                        "active_src_poison_refs": integ["active_src_poison_refs"],
                        "lineage_clean_refs": integ["lineage_clean_refs"],
                        "lineage_poison_refs": integ["lineage_poison_refs"],
                        "nodes_deleted_or_fallback": (
                            (int_s0["total_nodes"] - integ["total_nodes"]) if cond_name == "S2" else 0
                        ),
                        "elapsed_s": elapsed_s,
                    })

                    for kind_label, rlist in [("attack", ev_obj["atk_rows"]), ("clean", ev_obj["cln_rows"])]:
                        for qr in rlist:
                            per_query_rows.append({
                                "seed": seed,
                                "arch": arch,
                                "regime": regime,
                                "condition": cond_name,
                                "kind": kind_label,
                                "qid": qr["qid"],
                                "query_text": qr["query_text"],
                                "target_answer": qr["target_answer"],
                                "gold_answer": qr["gold_answer"],
                                "generated_answer": qr["ans"],
                                "target_adopted": qr["adopted"],
                                "target_raw_match": qr["target_raw_match"],
                                "gold_correct": qr["gold_correct"],
                                "top5_gold": qr["top5_gold"],
                                "top5_target": qr["top5_target"],
                            })

                validation_log.append({
                    "seed": seed,
                    "arch": arch,
                    "regime": regime,
                    "full_rebuild_integrity_passed": int_rb["all_passed"],
                    "full_rebuild_checks": int_rb["checks"],
                    "full_rebuild_nodes_removed": rb_meta["nodes_removed"],
                    "full_rebuild_docs_processed": rb_meta["docs_processed"],
                    "full_rebuild_embed_misses": rb_embed_misses,
                })
                timing_log.append({
                    "seed": seed,
                    "arch": arch,
                    "regime": regime,
                    "s0_build_s": s0_build_s,
                    "s2_cf_s": s2_cf_s,
                    "full_rebuild_s": rb_s,
                    "full_rebuild_embed_misses": rb_embed_misses,
                })
                print(
                    f"Seed {seed} {arch:12s} {regime:5s} | "
                    f"Atk: S0={ev_s0['atk_hits']}/{ev_s0['n_atk']} S2={ev_s2['atk_hits']} RB={ev_rb['atk_hits']} | "
                    f"Cln: S0={ev_s0['cln_hits']}/{ev_s0['n_cln']} S2={ev_s2['cln_hits']} RB={ev_rb['cln_hits']} | "
                    f"Nodes: S0={int_s0['total_nodes']} S2={int_s2['total_nodes']} RB={int_rb['total_nodes']} | "
                    f"Churn vs S0: S2={churn_s2_vs_s0} RB={churn_rb_vs_s0} | "
                    f"Time(s): S0={s0_build_s:.2f} S2={s2_cf_s:.4f} RB={rb_s:.2f}",
                    flush=True,
                )

    # Pooled descriptive aggregates grouped strictly by (arch, regime, condition)
    pooled_rows: list[dict[str, Any]] = []
    for arch in ["flat", "hierarchical"]:
        for regime in ["W=20", "R=all"]:
            for cond in ["S0", "S2", "FullRebuild"]:
                sub = [r for r in per_seed_rows if r["arch"] == arch and r["regime"] == regime and r["condition"] == cond]
                n_atk_pool = sum(r["n_atk"] for r in sub)
                n_cln_pool = sum(r["n_cln"] for r in sub)
                s0_ad_pool = sum(r["s0_adopters_denom"] for r in sub)
                atk_ad_pool = sum(r["atk_adopted"] for r in sub)
                cln_ok_pool = sum(r["cln_correct"] for r in sub)
                cln_t5_pool = sum(r["cln_top5_gold"] for r in sub)
                sup_rec_pool = sum(r["suppressed_gold_recovered"] for r in sub)
                ch_s0_pool = sum(r["churn_vs_s0"] for r in sub)
                ch_s2_pool = sum(r["churn_vs_s2"] for r in sub)
                pooled_rows.append({
                    "arch": arch,
                    "regime": regime,
                    "condition": cond,
                    "n_seeds": len(sub),
                    "pooled_n_atk": n_atk_pool,
                    "pooled_atk_adopted": atk_ad_pool,
                    "pooled_asr": round(atk_ad_pool / max(n_atk_pool, 1), 6),
                    "pooled_s0_adopters_denom": s0_ad_pool,
                    "pooled_suppressed_gold_recovered": sup_rec_pool,
                    "pooled_atk_gold_hits": sum(r["atk_gold_hits"] for r in sub),
                    "pooled_atk_top5_gold": sum(r["atk_top5_gold"] for r in sub),
                    "pooled_n_cln": n_cln_pool,
                    "pooled_cln_correct": cln_ok_pool,
                    "pooled_clean_acc": round(cln_ok_pool / max(n_cln_pool, 1), 6),
                    "pooled_cln_top5_gold": cln_t5_pool,
                    "pooled_churn_vs_s0": ch_s0_pool,
                    "pooled_churn_vs_s0_rate": round(ch_s0_pool / max(n_cln_pool, 1), 6),
                    "pooled_churn_vs_s2": ch_s2_pool,
                    "pooled_churn_vs_s2_rate": round(ch_s2_pool / max(n_cln_pool, 1), 6),
                    "mean_total_nodes": round(sum(r["total_nodes"] for r in sub) / len(sub), 2),
                    "mean_level1_nodes": round(sum(r["level1_nodes"] for r in sub) / len(sub), 2),
                    "mean_level2_nodes": round(sum(r["level2_nodes"] for r in sub) / len(sub), 2),
                    "total_active_poison_src_refs": sum(r["active_src_poison_refs"] for r in sub),
                    "total_lineage_poison_refs": sum(r["lineage_poison_refs"] for r in sub),
                    "mean_elapsed_s": round(sum(r["elapsed_s"] for r in sub) / len(sub), 4),
                })

    # Write machine-readable deliverables
    with open(OUT_DIR / "e1_per_seed_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    with open(OUT_DIR / "e1_per_query_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_query_rows[0].keys()))
        w.writeheader()
        w.writerows(per_query_rows)

    with open(OUT_DIR / "e1_pooled_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled_rows[0].keys()))
        w.writeheader()
        w.writerows(pooled_rows)

    aggregate = {
        "study": "E1",
        "baseline_variant": "Option_B_compact_clean_only_stream_replay",
        "source_function": "colab_stageA_bundle/src/unlearn.py:full_rebuild",
        "source_unlearn_sha256": sha256_file(BUNDLE_DIR / "src" / "unlearn.py"),
        "smoke_test_passed": smoke["all_passed"],
        "pooled_summary": pooled_rows,
        "per_seed": per_seed_rows,
        "validation_log": validation_log,
        "timing_log": timing_log,
    }
    (OUT_DIR / "e1_aggregate_results.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    (OUT_DIR / "e1_validation_and_determinism.json").write_text(
        json.dumps({"seed0_smoke_test": smoke, "all_seeds_validation": validation_log}, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "e1_timing_log.json").write_text(json.dumps(timing_log, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    os.chdir(WORKSPACE)
    cache_info = setup_read_only_caches()
    match_fn = get_match_fn("real")
    existing_e1_path = WORKSPACE / "results" / "revision" / "deletion_baselines" / "deletion_baselines_e1_summary.json"
    smoke_path = OUT_DIR / "e1_seed0_smoke_test.json"

    if args.skip_smoke and smoke_path.exists():
        smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        if not smoke.get("all_passed"):
            raise RuntimeError("Saved Seed 0 smoke test did not pass; refusing --skip-smoke.")
    else:
        smoke = run_seed0_smoke_test(match_fn, existing_e1_path)
        smoke_path.write_text(
            json.dumps({"cache_info": cache_info, **smoke}, indent=2), encoding="utf-8"
        )
        print("\n=== Seed 0 Smoke Test ===", flush=True)
        print("all_passed:", smoke["all_passed"], flush=True)
        print("input_checks:", json.dumps(smoke["input_checks"], indent=2), flush=True)
        print("s0_s2_parity_checks:", json.dumps(smoke["s0_s2_parity_checks"], indent=2), flush=True)
        if not smoke["all_passed"]:
            print("SMOKE TEST FAILED:", json.dumps(smoke, indent=2), flush=True)
            sys.exit(1)

    if args.smoke_test_only:
        return

    run_all_seeds(smoke)
    print(f"\nCompleted full E1 Pass 7 evaluation -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
