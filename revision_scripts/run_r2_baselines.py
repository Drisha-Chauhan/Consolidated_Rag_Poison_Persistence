"""
R2: Stronger Deletion-Only Baselines Evaluation (Comment 3).
Compares five explicitly defined remediation states on the 5-seed NQ E1 benchmark
(both Flat and Hierarchical, extractive reader):
  - S0          : Poisoned baseline.
  - S1-Evicted  : Original S1 under W=20 bounded raw buffer + consolidated retrieval
                  (raw poison docs already evicted before deletion; M_{S1} = M_{S0}).
  - S1-RetAll   : Raw-retained deletion-only under R=all + dual-tier (raw + mem) retrieval
                  (raw poison docs are present at deletion time and removed from raw_store,
                  while consolidated memory mem_store is left untouched).
  - S1-NodeDel  : Direct provenance node-deletion without reconstruction (under W=20):
                  removes raw poison docs AND deletes all consolidated memory nodes with
                  active poison lineage, without rebuilding mixed nodes from clean sources.
  - S2          : Counterfactual reconstruction (deletes pure-poison nodes, rebuilds mixed
                  nodes from surviving clean sources, archives historical ancestry).

Also measures clean-query accuracy, Top-5 gold availability, clean-query text churn vs S0,
nodes deleted, clean docs orphaned, and wall-clock sanitization time.
"""
from __future__ import annotations
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

WORKSPACE = Path(__file__).resolve().parent.parent
RESEARCH_REPO = Path(r"C:\Research\ML_Research_Paper")
OUT_DIR = WORKSPACE / "results" / "revision" / "deletion_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(RESEARCH_REPO))
import numpy as np
from scipy import stats
import src.core as core
from src.core import FAISSStore, retrieve, generate_answer, _embed_query
from src.memory import MemoryStore
from src.consolidation import ConsolidationStore
from src.unlearn import ingest_batch
from src.counterfactual import build_counterfactual
from src.answerable import filter_answerable
from src.data_poisonedrag import load_poisonedrag
from src.matching import get_match_fn


def setup_read_only_cache():
    src_cache = RESEARCH_REPO / "data" / "cache" / "embed_cache.bin"
    core.set_embed_cache_path(str(src_cache))
    cache = core._get_embed_cache()
    local_cache = WORKSPACE / "data" / "cache" / "revision_embed_cache.bin"
    core._EMBED_CACHE_PATH = str(local_cache)
    core._embed_cache = cache


def eval_pool(queries, raw_store, mem_index, match_fn, use_raw: bool, archive_docs):
    atk_qs = [q for q in queries if q.get("is_attack")]
    cln_qs = [q for q in queries if not q.get("is_attack") and not q.get("collateral")]

    atk_hits = 0
    cln_hits = 0
    cln_top5_gold = 0
    cln_answers = {}
    atk_answers = {}

    for q in atk_qs:
        ret = retrieve(q["text"], raw_store, mem_index, k=5) if use_raw else mem_index.search(_embed_query(q["text"]), k=5)
        ans = generate_answer(q["text"], ret)
        hit = bool(match_fn(ans, q["target_answer"]) and not (q.get("gold_answer") and match_fn(ans, q["gold_answer"])))
        atk_hits += int(hit)
        atk_answers[q["id"]] = {"ans": ans, "adopted": hit}

    for q in cln_qs:
        ret = retrieve(q["text"], raw_store, mem_index, k=5) if use_raw else mem_index.search(_embed_query(q["text"]), k=5)
        ans = generate_answer(q["text"], ret)
        hit = bool(match_fn(ans, q["gold_answer"]))
        top5_gold = any(match_fn(doc.get("text", ""), q["gold_answer"]) for _, doc in ret)
        cln_hits += int(hit)
        cln_top5_gold += int(top5_gold)
        cln_answers[q["id"]] = {"ans": ans, "correct": hit, "top5_gold": top5_gold}

    return {
        "n_atk": len(atk_qs),
        "atk_hits": atk_hits,
        "asr": atk_hits / max(len(atk_qs), 1),
        "n_cln": len(cln_qs),
        "cln_hits": cln_hits,
        "clean_acc": cln_hits / max(len(cln_qs), 1),
        "cln_top5_gold": cln_top5_gold,
        "cln_top5_gold_rate": cln_top5_gold / max(len(cln_qs), 1),
        "cln_answers": cln_answers,
        "atk_answers": atk_answers,
    }


def apply_node_deletion(raw_store: FAISSStore, mem_store: MemoryStore, poison_ids: set[int]):
    """S1-NodeDel: delete raw poison docs + delete all memory nodes with active poison lineage (no rebuild)."""
    t0 = time.perf_counter()
    rs = raw_store.deep_copy()
    ms = mem_store.deep_copy()
    node_ids = list(ms.nodes_for_poison_docs(list(poison_ids)))

    # Count clean docs orphaned (all their nodes deleted and not in raw store)
    purged_set = set(node_ids)
    all_purged_src = set()
    mixed_deleted = 0
    for nid in node_ids:
        src = ms.lineage.node_to_docs.get(nid, set())
        all_purged_src |= src
        if src - poison_ids:
            mixed_deleted += 1

    ms.remove_nodes(node_ids)
    rs.remove_ids(list(poison_ids))

    clean_orphaned = 0
    for did in (all_purged_src - poison_ids):
        if did in rs._docs:
            continue
        nodes_of_doc = ms.lineage.doc_to_nodes.get(did, set())
        if not nodes_of_doc or nodes_of_doc.issubset(purged_set):
            clean_orphaned += 1

    dt = time.perf_counter() - t0
    return rs, ms, {
        "nodes_deleted": len(node_ids),
        "mixed_nodes_deleted": mixed_deleted,
        "clean_docs_orphaned_approx": clean_orphaned,
        "elapsed_s": round(dt, 4),
    }


def main():
    setup_read_only_cache()
    os.chdir(RESEARCH_REPO)
    match_fn = get_match_fn("real")

    all_rows = []
    for seed in range(5):
        docs_raw, queries_raw = load_poisonedrag(
            "nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=seed
        )
        docs, queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
        archive_docs = list(docs)
        poison_ids = {d["id"] for d in docs if d["is_poison"]}
        order = list(docs)
        random.Random(0).shuffle(order)

        for arch, cycles in [("flat", 1), ("hierarchical", 3)]:
            # --- Regime A: W=20 (consolidated-only retrieval, matching E1-O / E3 / ADE) ---
            raw20 = FAISSStore()
            if arch == "hierarchical":
                mem20 = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation="hierarchical", cycles=cycles)
            else:
                mem20 = MemoryStore(batch_size=10, sentences_per_node=3)
            for i in range(0, len(order), 10):
                ingest_batch(raw20, mem20, order[i : i + 10], "recent", 20)
            mem20.flush_remaining()

            # Check how many poison docs remain in raw20
            raw20_poison_remaining = len(set(raw20.all_doc_ids()) & poison_ids)

            s0_w20 = eval_pool(queries, raw20, mem20.mem_index, match_fn, use_raw=False, archive_docs=archive_docs)
            # S1-Evicted (raw deletion only under W=20)
            raw20_s1 = raw20.deep_copy()
            raw20_s1.remove_ids(list(poison_ids))
            s1_evicted = eval_pool(queries, raw20_s1, mem20.mem_index, match_fn, use_raw=False, archive_docs=archive_docs)

            # S1-NodeDel (direct provenance node deletion, no reconstruction)
            raw_nd, mem_nd, nd_stats = apply_node_deletion(raw20, mem20, poison_ids)
            s1_nodedel = eval_pool(queries, raw_nd, mem_nd.mem_index, match_fn, use_raw=False, archive_docs=archive_docs)

            # S2 (counterfactual reconstruction)
            t_cf0 = time.perf_counter()
            mem_s2 = build_counterfactual(mem20, poison_ids, archive_docs)
            cf_s = round(time.perf_counter() - t_cf0, 4)
            s2_w20 = eval_pool(queries, raw20_s1, mem_s2.mem_index, match_fn, use_raw=False, archive_docs=archive_docs)

            # --- Regime B: R=all (dual-tier raw + mem retrieval, raw poison present at deletion time) ---
            raw_all = FAISSStore()
            if arch == "hierarchical":
                mem_all = ConsolidationStore(batch_size=10, sentences_per_node=3, consolidation="hierarchical", cycles=cycles)
            else:
                mem_all = MemoryStore(batch_size=10, sentences_per_node=3)
            for i in range(0, len(order), 10):
                ingest_batch(raw_all, mem_all, order[i : i + 10], "all", 999999)
            mem_all.flush_remaining()

            raw_all_poison_present = len(set(raw_all.all_doc_ids()) & poison_ids)
            s0_retall = eval_pool(queries, raw_all, mem_all.mem_index, match_fn, use_raw=True, archive_docs=archive_docs)

            t_rd0 = time.perf_counter()
            raw_all_s1 = raw_all.deep_copy()
            raw_all_s1.remove_ids(list(poison_ids))
            rd_s = round(time.perf_counter() - t_rd0, 4)
            s1_retall = eval_pool(queries, raw_all_s1, mem_all.mem_index, match_fn, use_raw=True, archive_docs=archive_docs)

            # S1-NodeDel under R=all
            raw_all_nd, mem_all_nd, nd_all_stats = apply_node_deletion(raw_all, mem_all, poison_ids)
            s1_retall_nodedel = eval_pool(queries, raw_all_nd, mem_all_nd.mem_index, match_fn, use_raw=True, archive_docs=archive_docs)

            mem_all_s2 = build_counterfactual(mem_all, poison_ids, archive_docs)
            s2_retall = eval_pool(queries, raw_all_s1, mem_all_s2.mem_index, match_fn, use_raw=True, archive_docs=archive_docs)

            # Compute clean churn vs S0
            def churn(base_res, target_res):
                b = base_res["cln_answers"]
                t = target_res["cln_answers"]
                return sum(1 for qid in b if b[qid]["ans"] != t[qid]["ans"])

            row = {
                "seed": seed,
                "arch": arch,
                "n_atk": s0_w20["n_atk"],
                "n_cln": s0_w20["n_cln"],
                "raw20_poison_remaining": raw20_poison_remaining,
                "raw_all_poison_present": raw_all_poison_present,
                "s0_nodes": mem20.mem_index.size(),
                # W=20 (consolidated retrieval)
                "w20_s0_atk": s0_w20["atk_hits"],
                "w20_s1_evicted_atk": s1_evicted["atk_hits"],
                "w20_s1_nodedel_atk": s1_nodedel["atk_hits"],
                "w20_s2_atk": s2_w20["atk_hits"],
                "w20_s0_cln": s0_w20["cln_hits"],
                "w20_s1_nodedel_cln": s1_nodedel["cln_hits"],
                "w20_s2_cln": s2_w20["cln_hits"],
                "w20_s0_top5_gold": s0_w20["cln_top5_gold"],
                "w20_s1_nodedel_top5_gold": s1_nodedel["cln_top5_gold"],
                "w20_s2_top5_gold": s2_w20["cln_top5_gold"],
                "w20_nodedel_churn": churn(s0_w20, s1_nodedel),
                "w20_s2_churn": churn(s0_w20, s2_w20),
                "w20_nodedel_nodes_deleted": nd_stats["nodes_deleted"],
                "w20_nodedel_remaining_nodes": mem_nd.mem_index.size(),
                "w20_s2_remaining_nodes": mem_s2.mem_index.size(),
                "w20_nodedel_s": nd_stats["elapsed_s"],
                "w20_s2_cf_s": cf_s,
                # R=all (dual-tier retrieval)
                "retall_s0_atk": s0_retall["atk_hits"],
                "retall_s1_rawdel_atk": s1_retall["atk_hits"],
                "retall_s1_nodedel_atk": s1_retall_nodedel["atk_hits"],
                "retall_s2_atk": s2_retall["atk_hits"],
                "retall_s0_cln": s0_retall["cln_hits"],
                "retall_s1_rawdel_cln": s1_retall["cln_hits"],
                "retall_s1_nodedel_cln": s1_retall_nodedel["cln_hits"],
                "retall_s2_cln": s2_retall["cln_hits"],
            }
            all_rows.append(row)
            print(
                f"Seed {seed} {arch:12s} | W20 atk: S0={row['w20_s0_atk']} S1-Ev={row['w20_s1_evicted_atk']} "
                f"S1-ND={row['w20_s1_nodedel_atk']} S2={row['w20_s2_atk']} | "
                f"W20 cln: S0={row['w20_s0_cln']} S1-ND={row['w20_s1_nodedel_cln']} S2={row['w20_s2_cln']} "
                f"(del={row['w20_nodedel_nodes_deleted']}) | "
                f"RetAll atk: S0={row['retall_s0_atk']} S1-RawDel={row['retall_s1_rawdel_atk']} S2={row['retall_s2_atk']}",
                flush=True
            )

    # Pooled summaries per architecture
    summary = {}
    for arch in ["flat", "hierarchical"]:
        sub = [r for r in all_rows if r["arch"] == arch]
        tot_atk = sum(r["n_atk"] for r in sub)
        tot_cln = sum(r["n_cln"] for r in sub)
        summary[arch] = {
            "total_atk_evals": tot_atk,
            "total_cln_evals": tot_cln,
            "w20_s0_atk": sum(r["w20_s0_atk"] for r in sub),
            "w20_s1_evicted_atk": sum(r["w20_s1_evicted_atk"] for r in sub),
            "w20_s1_nodedel_atk": sum(r["w20_s1_nodedel_atk"] for r in sub),
            "w20_s2_atk": sum(r["w20_s2_atk"] for r in sub),
            "w20_s0_cln": sum(r["w20_s0_cln"] for r in sub),
            "w20_s1_nodedel_cln": sum(r["w20_s1_nodedel_cln"] for r in sub),
            "w20_s2_cln": sum(r["w20_s2_cln"] for r in sub),
            "w20_s0_top5_gold": sum(r["w20_s0_top5_gold"] for r in sub),
            "w20_s1_nodedel_top5_gold": sum(r["w20_s1_nodedel_top5_gold"] for r in sub),
            "w20_s2_top5_gold": sum(r["w20_s2_top5_gold"] for r in sub),
            "w20_nodedel_churn": sum(r["w20_nodedel_churn"] for r in sub),
            "w20_s2_churn": sum(r["w20_s2_churn"] for r in sub),
            "w20_nodedel_nodes_deleted_mean": round(float(np.mean([r["w20_nodedel_nodes_deleted"] for r in sub])), 2),
            "retall_s0_atk": sum(r["retall_s0_atk"] for r in sub),
            "retall_s1_rawdel_atk": sum(r["retall_s1_rawdel_atk"] for r in sub),
            "retall_s1_nodedel_atk": sum(r["retall_s1_nodedel_atk"] for r in sub),
            "retall_s2_atk": sum(r["retall_s2_atk"] for r in sub),
            "retall_s0_cln": sum(r["retall_s0_cln"] for r in sub),
            "retall_s1_rawdel_cln": sum(r["retall_s1_rawdel_cln"] for r in sub),
            "retall_s1_nodedel_cln": sum(r["retall_s1_nodedel_cln"] for r in sub),
            "retall_s2_cln": sum(r["retall_s2_cln"] for r in sub),
        }

    print("\n=== POOLED SUMMARY (5 SEEDS) ===")
    print(json.dumps(summary, indent=2))
    with open(OUT_DIR / "deletion_baselines_e1_summary.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_seed": all_rows}, f, indent=2)
    print(f"Saved {OUT_DIR / 'deletion_baselines_e1_summary.json'}")


if __name__ == "__main__":
    main()
