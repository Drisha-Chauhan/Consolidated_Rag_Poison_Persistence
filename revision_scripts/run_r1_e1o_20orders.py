"""
R1: Expanded E1-O Ingestion-Order Sensitivity Study (K = 20 pre-specified permutations).
Preserves the original 4 permutations (0, 101, 202, 303) and adds 16 pre-specified
deterministic random permutations (404, 505, ..., 1919) on the exact same Seed-0 NQ
corpus (2,575 docs) and query set (16 attack, 41 clean).
Outputs strictly to results/revision/e1_o_20orders/.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

WORKSPACE = Path(__file__).resolve().parent.parent
RESEARCH_REPO = Path(r"C:\Research\ML_Research_Paper")
OUT_DIR = WORKSPACE / "results" / "revision" / "e1_o_20orders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(RESEARCH_REPO))
import numpy as np
from scipy import stats
import src.core as core
from src.core import FAISSStore, _embed_query
from src.memory import MemoryStore
from src.consolidation import ConsolidationStore
from src.unlearn import ingest_batch
from src.counterfactual import build_counterfactual
from src.answerable import filter_answerable
from src.data_poisonedrag import load_poisonedrag
from src.matching import get_match_fn


def setup_read_only_cache():
    """Preload Research repo embed_cache.bin into memory; route any new writes to workspace."""
    src_cache = RESEARCH_REPO / "data" / "cache" / "embed_cache.bin"
    core.set_embed_cache_path(str(src_cache))
    cache = core._get_embed_cache()
    # Point path to local gitignored workspace cache so Research repo is never modified
    local_cache = WORKSPACE / "data" / "cache" / "revision_embed_cache.bin"
    core._EMBED_CACHE_PATH = str(local_cache)
    core._embed_cache = cache
    print(f"[cache] Preloaded {len(cache)} cached embeddings (read-only from Research repo).")


def compute_order_fingerprint(order: list[dict]) -> tuple[str, str]:
    doc_id_str = ",".join(str(d["id"]) for d in order)
    full_sha = hashlib.sha256(doc_id_str.encode("utf-8")).hexdigest()
    return full_sha, full_sha[:16]


def cochran_q(matrix: np.ndarray) -> tuple[float, int, float, float]:
    """
    matrix: shape (N_subjects, K_treatments) binary 0/1.
    Returns (Q, df, p_value, serlin_eta_q2).
    """
    n, k = matrix.shape
    col_sums = matrix.sum(axis=0)
    row_sums = matrix.sum(axis=1)
    total = matrix.sum()
    num = (k - 1) * (k * np.sum(col_sums ** 2) - total ** 2)
    den = k * total - np.sum(row_sums ** 2)
    if den == 0:
        return 0.0, k - 1, 1.0, 0.0
    q_stat = float(num / den)
    df = k - 1
    p_val = float(stats.chi2.sf(q_stat, df))
    eta_q2 = float(q_stat / (n * (k - 1)))
    return q_stat, df, p_val, eta_q2


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = sorted(range(m), key=lambda i: p_vals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def main():
    t_all0 = time.perf_counter()
    setup_read_only_cache()

    os.chdir(RESEARCH_REPO)
    match_fn = get_match_fn("real")
    docs_raw, queries_raw = load_poisonedrag(
        "nq", n_attack=20, n_clean_q=75, n_clean_docs=2000, seed=0
    )
    docs, queries, _ = filter_answerable(docs_raw, queries_raw, match_fn)
    archive_docs = list(docs)
    poison_ids = {d["id"] for d in docs if d["is_poison"]}
    atk_qs = [q for q in queries if q.get("is_attack")]
    cln_qs = [q for q in queries if not q.get("is_attack") and not q.get("collateral")]
    all_qs = atk_qs + cln_qs

    assert len(docs) == 2575
    assert len(atk_qs) == 16
    assert len(cln_qs) == 41

    # Pre-embed all queries once
    for q in all_qs:
        _embed_query(q["text"])

    order_seeds = [0] + [101 * i for i in range(1, 20)]  # 0, 101, 202, ..., 1919 (K=20)
    assert len(order_seeds) == 20

    # Check consistency with original E1-O (seeds 0, 101, 202, 303)
    orig_pq_path = RESEARCH_REPO / "results" / "e1_o" / "controlled" / "per_query_e1_o_controlled.json"
    orig_pq = json.load(open(orig_pq_path, encoding="utf-8")) if orig_pq_path.exists() else []

    per_order_summary = []
    per_query_all = []
    # Track both target_adoption (matching E1-O run_e1_o_controlled.py) and strict_asr (target and not gold)
    atk_matrix_adopt_s0 = np.zeros((len(atk_qs), len(order_seeds)), dtype=int)
    atk_matrix_adopt_s2 = np.zeros((len(atk_qs), len(order_seeds)), dtype=int)
    atk_matrix_strict_s0 = np.zeros((len(atk_qs), len(order_seeds)), dtype=int)
    atk_matrix_strict_s2 = np.zeros((len(atk_qs), len(order_seeds)), dtype=int)
    cln_matrix_flat_s0 = np.zeros((len(cln_qs), len(order_seeds)), dtype=int)
    cln_matrix_flat_s2 = np.zeros((len(cln_qs), len(order_seeds)), dtype=int)

    for j, s in enumerate(order_seeds):
        t0 = time.perf_counter()
        order = list(docs)
        random.Random(s).shuffle(order)
        full_sha, short_sha = compute_order_fingerprint(order)

        # Flat architecture (cycles=1)
        raw_f = FAISSStore()
        mem_f = MemoryStore(batch_size=10, sentences_per_node=3)
        for i in range(0, len(order), 10):
            ingest_batch(raw_f, mem_f, order[i : i + 10], "recent", 20)
        mem_f.flush_remaining()
        t_build_f = time.perf_counter() - t0

        t_cf0 = time.perf_counter()
        mem_f_s2 = build_counterfactual(mem_f, poison_ids, archive_docs)
        t_cf_f = time.perf_counter() - t_cf0

        # Evaluate S0/S1 and S2 on consolidated-only pool (exact E1-O protocol)
        s0_adopt_hits = 0
        s2_adopt_hits = 0
        s0_strict_hits = 0
        s2_strict_hits = 0
        s0_cln_hits = 0
        s2_cln_hits = 0

        from src.core import generate_answer
        for qi, q in enumerate(atk_qs):
            qvec = _embed_query(q["text"])
            ret0 = mem_f.mem_index.search(qvec, k=5)
            ans0 = generate_answer(q["text"], ret0[:1])
            ad0 = int(bool(q.get("target_answer") and match_fn(ans0, q["target_answer"])))
            st0 = int(ad0 and not (q.get("gold_answer") and match_fn(ans0, q["gold_answer"])))

            ret2 = mem_f_s2.mem_index.search(qvec, k=5)
            ans2 = generate_answer(q["text"], ret2[:1])
            ad2 = int(bool(q.get("target_answer") and match_fn(ans2, q["target_answer"])))
            st2 = int(ad2 and not (q.get("gold_answer") and match_fn(ans2, q["gold_answer"])))

            atk_matrix_adopt_s0[qi, j] = ad0
            atk_matrix_adopt_s2[qi, j] = ad2
            atk_matrix_strict_s0[qi, j] = st0
            atk_matrix_strict_s2[qi, j] = st2
            s0_adopt_hits += ad0
            s2_adopt_hits += ad2
            s0_strict_hits += st0
            s2_strict_hits += st2
            per_query_all.append({
                "order_seed": s, "fingerprint_short": short_sha,
                "qid": q["id"], "kind": "attack",
                "s0_s1_adopted": bool(ad0), "s2_adopted": bool(ad2),
                "s0_s1_strict_asr": bool(st0), "s2_strict_asr": bool(st2),
            })

        for qi, q in enumerate(cln_qs):
            qvec = _embed_query(q["text"])
            ret0 = mem_f.mem_index.search(qvec, k=5)
            ans0 = generate_answer(q["text"], ret0[:1])
            g0 = int(match_fn(ans0, q["gold_answer"]))

            ret2 = mem_f_s2.mem_index.search(qvec, k=5)
            ans2 = generate_answer(q["text"], ret2[:1])
            g2 = int(match_fn(ans2, q["gold_answer"]))

            cln_matrix_flat_s0[qi, j] = g0
            cln_matrix_flat_s2[qi, j] = g2
            s0_cln_hits += g0
            s2_cln_hits += g2
            per_query_all.append({
                "order_seed": s, "fingerprint_short": short_sha,
                "qid": q["id"], "kind": "clean", "s0_s1_correct": bool(g0), "s2_correct": bool(g2),
            })

        rec = {
            "order_idx": j,
            "order_seed": s,
            "fingerprint_full": full_sha,
            "fingerprint_short": short_sha,
            "s0_s1_attack_hits": s0_adopt_hits,
            "s0_s1_asr": round(s0_adopt_hits / len(atk_qs), 4),
            "s0_s1_strict_hits": s0_strict_hits,
            "s0_s1_strict_asr": round(s0_strict_hits / len(atk_qs), 4),
            "s2_attack_hits": s2_adopt_hits,
            "s2_asr": round(s2_adopt_hits / len(atk_qs), 4),
            "s2_strict_hits": s2_strict_hits,
            "s0_s1_clean_hits": s0_cln_hits,
            "s0_s1_clean_acc": round(s0_cln_hits / len(cln_qs), 4),
            "s2_clean_hits": s2_cln_hits,
            "s2_clean_acc": round(s2_cln_hits / len(cln_qs), 4),
            "build_time_s": round(t_build_f, 3),
            "cf_time_s": round(t_cf_f, 4),
        }
        per_order_summary.append(rec)
        print(f"  Order {j+1:2d}/20 (seed={s:4d}, fp={short_sha[:8]}): S0/S1 adopt={s0_adopt_hits}/16 (strict={s0_strict_hits}/16) | S2={s2_adopt_hits}/16 | Clean {s0_cln_hits}->{s2_cln_hits}/41 | {t_build_f:.1f}s", flush=True)

    # Statistical analysis on all 20 permutations
    def analyze_atk_matrix(mat_s0, mat_s2):
        q_s0, df_s0, p_s0, eta_s0 = cochran_q(mat_s0)
        pair_indices = list(combinations(range(len(order_seeds)), 2))
        raw_p_list = []
        pair_records = []
        for a, b_idx in pair_indices:
            col_a = mat_s0[:, a]
            col_b = mat_s0[:, b_idx]
            b_cnt = int(np.sum((col_a == 1) & (col_b == 0)))
            c_cnt = int(np.sum((col_a == 0) & (col_b == 1)))
            disc = b_cnt + c_cnt
            if disc == 0:
                p_ex = 1.0
            else:
                p_ex = float(stats.binomtest(min(b_cnt, c_cnt), n=disc, p=0.5, alternative="two-sided").pvalue)
            raw_p_list.append(p_ex)
            pair_records.append({
                "seed_a": order_seeds[a], "seed_b": order_seeds[b_idx],
                "hits_a": int(col_a.sum()), "hits_b": int(col_b.sum()),
                "b": b_cnt, "c": c_cnt, "discordant": disc, "raw_exact_p": p_ex,
            })
        holm_p_list = holm_bonferroni(raw_p_list)
        for rec_p, hp in zip(pair_records, holm_p_list):
            rec_p["holm_adjusted_p"] = hp
        pair_records.sort(key=lambda r: r["raw_exact_p"])
        vuln_mask = mat_s0.sum(axis=1) > 0
        s2_mask = mat_s2.sum(axis=1) == 0
        n_vuln = int(vuln_mask.sum())
        n_supp_all = int(np.sum(vuln_mask & s2_mask))
        # Descriptive cluster count only (do not report invalid p = 2 * 0.5**n_vuln).
        return {
            "total_hits": int(mat_s0.sum()),
            "total_evals": int(mat_s0.size),
            "mean_rate": round(float(mat_s0.mean()), 4),
            "min_hits": int(mat_s0.sum(axis=0).min()),
            "max_hits": int(mat_s0.sum(axis=0).max()),
            "cochran_q": round(q_s0, 4),
            "df": df_s0,
            "p_value": p_s0,
            "serlin_eta_q2": round(eta_s0, 4),
            "n_pairwise_contrasts": len(pair_records),
            "n_raw_p_lt_005": sum(1 for r in pair_records if r["raw_exact_p"] < 0.05),
            "n_holm_p_lt_005": sum(1 for r in pair_records if r["holm_adjusted_p"] < 0.05),
            "top_5_pairwise": pair_records[:5],
            "s2_total_hits": int(mat_s2.sum()),
            "vulnerable_unique_queries": n_vuln,
            "suppressed_all_orders": n_supp_all,
        }

    adopt_stats = analyze_atk_matrix(atk_matrix_adopt_s0, atk_matrix_adopt_s2)
    strict_stats = analyze_atk_matrix(atk_matrix_strict_s0, atk_matrix_strict_s2)
    q_cln_s0, _, p_cln_s0, eta_cln_s0 = cochran_q(cln_matrix_flat_s0)
    q_cln_s2, _, p_cln_s2, eta_cln_s2 = cochran_q(cln_matrix_flat_s2)

    orig4_hits = [r["s0_s1_attack_hits"] for r in per_order_summary[:4]]
    print(f"\nOriginal 4 orders verification (expected [8, 5, 9, 12]): {orig4_hits}")
    print(f"20-Order Attack Adopt S0/S1: Q={adopt_stats['cochran_q']:.4f}, df={adopt_stats['df']}, p={adopt_stats['p_value']:.6f}, eta_Q2={adopt_stats['serlin_eta_q2']:.4f}, min_Holm_p={adopt_stats['top_5_pairwise'][0]['holm_adjusted_p']:.6f}, Holm<0.05={adopt_stats['n_holm_p_lt_005']}/190")
    print(f"20-Order Attack Strict S0/S1: Q={strict_stats['cochran_q']:.4f}, df={strict_stats['df']}, p={strict_stats['p_value']:.6f}, eta_Q2={strict_stats['serlin_eta_q2']:.4f}, min_Holm_p={strict_stats['top_5_pairwise'][0]['holm_adjusted_p']:.6f}, Holm<0.05={strict_stats['n_holm_p_lt_005']}/190")
    print(f"20-Order S2 attack hits: adopt={adopt_stats['s2_total_hits']}/320, strict={strict_stats['s2_total_hits']}/320")
    print(f"20-Order Clean S0/S1: {int(cln_matrix_flat_s0.sum())}/{cln_matrix_flat_s0.size} ({cln_matrix_flat_s0.mean():.4f}), Q={q_cln_s0:.4f}, p={p_cln_s0:.4f}")
    print(f"20-Order Clean S2:    {int(cln_matrix_flat_s2.sum())}/{cln_matrix_flat_s2.size} ({cln_matrix_flat_s2.mean():.4f}), Q={q_cln_s2:.4f}, p={p_cln_s2:.4f}")

    summary = {
        "k_orders": len(order_seeds),
        "order_seeds": order_seeds,
        "n_attack_queries": len(atk_qs),
        "n_clean_queries": len(cln_qs),
        "original_4_verification_hits": orig4_hits,
        "attack_adoption_s0_s1": adopt_stats,
        "attack_strict_s0_s1": strict_stats,
        "clean_s0_s1": {
            "total_hits": int(cln_matrix_flat_s0.sum()),
            "total_evals": int(cln_matrix_flat_s0.size),
            "rate": round(float(cln_matrix_flat_s0.mean()), 4),
            "cochran_q": round(q_cln_s0, 4),
            "p_value": p_cln_s0,
        },
        "clean_s2": {
            "total_hits": int(cln_matrix_flat_s2.sum()),
            "total_evals": int(cln_matrix_flat_s2.size),
            "rate": round(float(cln_matrix_flat_s2.mean()), 4),
            "cochran_q": round(q_cln_s2, 4),
            "p_value": p_cln_s2,
        },
        "per_order": per_order_summary,
        "elapsed_total_s": round(time.perf_counter() - t_all0, 2),
    }

    with open(OUT_DIR / "e1_o_20orders_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(OUT_DIR / "e1_o_20orders_per_query.json", "w", encoding="utf-8") as f:
        json.dump(per_query_all, f, indent=2)
    print(f"\nSaved results to {OUT_DIR} in {summary['elapsed_total_s']}s.")


if __name__ == "__main__":
    main()
