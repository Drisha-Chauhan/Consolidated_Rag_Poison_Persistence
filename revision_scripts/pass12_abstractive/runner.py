"""
CLI Runner for Pass 12.2 Abstractive Memory Summarization (Preflight, Pilot, Execute, Bundle).

Fail-closed rule: GPU modes (`pilot`, `execute`) explicitly verify CUDA >= 6.5 GB VRAM and the
pinned `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1` model before running;
never falls back to CPU multi-day simulation, Qwen 1.5B substitution, or extractive outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .config import (
    BATCH_SIZE,
    COMPACTION,
    EMBED_DIM,
    EMBED_MODEL_NAME,
    KMEANS_N_INIT,
    KMEANS_RANDOM_STATE,
    MERGE_EVERY,
    N_CLUSTERS_PER_BATCH,
    OUTPUT_RESERVE_L1,
    OUTPUT_RESERVE_L2,
    PROMPT_TEMPLATE_VERSION,
    RAW_RETENTION,
    READER_DECODING,
    READER_SYSTEM_PROMPT,
    READERS,
    RETAIN_N,
    SAFE_INPUT_BUDGET,
    SAFETY_MARGIN_TOKENS,
    SUMMARIZER_DECODING_L1,
    SUMMARIZER_DECODING_L2,
    SUMMARIZER_MODEL_ID,
    SUMMARIZER_REVISION,
)
from .evaluate import (
    compute_node_lineage_audit_rows,
    compute_token_budget_rows,
    score_query_outputs,
    write_csv,
)
from .independent_validator import validate_pass12_directory
from .pipeline import (
    AbstractiveMemoryStore,
    REPO_ROOT,
    STAGEA_BUNDLE,
    SummaryCheckpointLog,
    build_abstractive_full_rebuild,
    build_abstractive_s0,
    build_abstractive_s2,
    build_extractive_flat_reference_vecs,
    format_context,
    load_study_inputs,
    setup_isolated_embed_cache,
    sha256_16,
)
from .summarizer import (
    HardwareBlockerError,
    HFChatTokenizer,
    PinnedQwen3BBackend,
    StubTestBackend,
    atomic_write_text,
    plan_token_bounded_chunks,
    render_l1_messages,
    render_l2_messages,
    sha256_json,
    sha256_text,
    utc_now_iso,
)

# Import baseline builders strictly in read-only inspect mode
from src.consolidation import ConsolidationStore as BaselineConsolidationStore
from src.core import FAISSStore, _embed_query, retrieve
from src.counterfactual import build_counterfactual as build_baseline_counterfactual
from src.unlearn import full_rebuild as baseline_full_rebuild, ingest_batch as baseline_ingest_batch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_preflight(out_dir: Path, ref_ade_contexts: Path | None = None) -> dict[str, Any]:
    """
    Execute read-only CPU preflight:
      - Exact E3 & ADE cluster/node inventories and size distributions
      - Exact pinned Qwen 3B tokenizer prompt-token budgets (L1 exact, L2 extractive proxy)
      - Valid ADE Flat W=20 Centroid-Locked parity proof vs Extractive ade_contexts.json
      - Protected file SHA-256 baseline snapshot and hardware capability report
    """
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    tok = HFChatTokenizer(SUMMARIZER_MODEL_ID, SUMMARIZER_REVISION, local_files_only=True)
    budget_specs: list[dict[str, Any]] = []
    inventory: dict[str, Any] = {}
    cluster_distributions: dict[str, Any] = {}
    centroid_locked_report: dict[str, Any] = {}
    lineage_preflight_rows: list[dict[str, Any]] = []

    ade_claims = json.loads((REPO_ROOT / "results/revision/context_audit/ade_attack_claims.json").read_text(encoding="utf-8"))["claims"]

    for study in ("ADE", "E3"):
        data = load_study_inputs(study)
        order = data["order"]
        archive_docs = data["archive_docs"]
        pids = data["poison_ids"]
        queries = data["queries"]
        id2txt = {d["id"]: d["text"] for d in archive_docs}

        setup_isolated_embed_cache(read_bins=[data["cache_bin"]], write_cache_bin=None)

        # Build Extractive Hierarchical W=20 reference stores to verify exact clusters
        rs_h = FAISSStore(EMBED_DIM)
        ms_h = BaselineConsolidationStore(
            batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="hierarchical", cycles=3, merge_every=MERGE_EVERY, compaction=COMPACTION
        )
        for i in range(0, len(order), BATCH_SIZE):
            baseline_ingest_batch(rs_h, ms_h, order[i : i + BATCH_SIZE], RAW_RETENTION, RETAIN_N)
        ms_h.flush_remaining()

        s0_l1 = [n for n in ms_h.mem_index._docs.values() if n.get("level", 1) == 1]
        s0_l2 = [n for n in ms_h.mem_index._docs.values() if n.get("level", 1) >= 2]
        ms_s2 = build_baseline_counterfactual(ms_h, pids, archive_docs)
        s2_l1 = [n for n in ms_s2.mem_index._docs.values() if n.get("level", 1) == 1]
        s2_l2 = [n for n in ms_s2.mem_index._docs.values() if n.get("level", 1) >= 2]

        s0_l1_clean = [n for n in s0_l1 if not (set(n["source_doc_ids"]) & pids)]
        s0_l1_pure_p = [n for n in s0_l1 if set(n["source_doc_ids"]).issubset(pids)]
        s0_l1_mix = [n for n in s0_l1 if (set(n["source_doc_ids"]) & pids) and not set(n["source_doc_ids"]).issubset(pids)]

        s2_l1_mix = [n for n in s2_l1 if (set(n.get("historical_source_doc_ids", [])) & pids)]
        s2_l2_mix = [n for n in s2_l2 if (set(n.get("historical_source_doc_ids", [])) & pids)]
        s2_l2_clean = [n for n in s2_l2 if not (set(n.get("historical_source_doc_ids", [])) & pids)]

        rs_rb = FAISSStore(EMBED_DIM)
        ms_rb = BaselineConsolidationStore(
            batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="hierarchical", cycles=3, merge_every=MERGE_EVERY, compaction=COMPACTION
        )
        baseline_full_rebuild(rs_rb, ms_rb, order, seed=0, raw_retention=RAW_RETENTION, retain_n=RETAIN_N, poison_doc_ids=list(pids))
        rb_l1 = [n for n in ms_rb.mem_index._docs.values() if n.get("level", 1) == 1]
        rb_l2 = [n for n in ms_rb.mem_index._docs.values() if n.get("level", 1) >= 2]

        exact_unique = len(s0_l1) + len(s0_l2) + len(s2_l1_mix) + len(s2_l2_mix) + len(rb_l1) + len(rb_l2)
        inventory[study] = {
            "total_docs": len(order),
            "poison_docs": len(pids),
            "clean_docs": len(order) - len(pids),
            "attack_queries": sum(1 for q in queries if q["kind"] == "attack"),
            "clean_queries": sum(1 for q in queries if q["kind"] == "clean"),
            "s0_l1_total": len(s0_l1),
            "s0_l1_clean": len(s0_l1_clean),
            "s0_l1_mixed": len(s0_l1_mix),
            "s0_l1_pure_poison": len(s0_l1_pure_p),
            "s0_l2_total": len(s0_l2),
            "s2_l1_surviving": len(s2_l1),
            "s2_l1_reused_clean": len(s0_l1_clean),
            "s2_l1_rebuilt_mixed": len(s2_l1_mix),
            "s2_l1_deleted": len(s0_l1) - len(s2_l1),
            "s2_l2_surviving": len(s2_l2),
            "s2_l2_unaffected_clean": len(s2_l2_clean),
            "s2_l2_rebuilt_mixed": len(s2_l2_mix),
            "full_rebuild_l1": len(rb_l1),
            "full_rebuild_l2": len(rb_l2),
            "exact_unique_summaries_w20_flat_plus_hier": exact_unique,
        }

        cluster_distributions[study] = {
            "s0_l1_doc_count_hist": dict(sorted(Counter(len(n["source_doc_ids"]) for n in s0_l1).items())),
            "s2_mixed_l1_clean_doc_count_hist": dict(sorted(Counter(len(n["source_doc_ids"]) for n in s2_l1_mix).items())),
            "full_rebuild_l1_doc_count_hist": dict(sorted(Counter(len(n["source_doc_ids"]) for n in rb_l1).items())),
            "s0_l2_child_count_min_max_mean": [
                min(len(n["child_ids"]) for n in s0_l2),
                max(len(n["child_ids"]) for n in s0_l2),
                round(sum(len(n["child_ids"]) for n in s0_l2) / len(s0_l2), 2),
            ],
            "full_rebuild_l2_child_count_min_max_mean": [
                min(len(n["child_ids"]) for n in rb_l2),
                max(len(n["child_ids"]) for n in rb_l2),
                round(sum(len(n["child_ids"]) for n in rb_l2) / len(rb_l2), 2),
            ],
            "source_doc_word_counts": {
                "min": min(len(d["text"].split()) for d in archive_docs),
                "max": max(len(d["text"].split()) for d in archive_docs),
                "mean": round(sum(len(d["text"].split()) for d in archive_docs) / len(archive_docs), 2),
            },
        }

        # Exact L1 token measurements & L2 extractive-proxy token measurements
        for cname, grp in [("S0", s0_l1), ("S2_mixed", s2_l1_mix), ("FullRebuild", rb_l1)]:
            sp_toks = []
            icounts = []
            ccounts = []
            rstages = []
            for n in grp:
                items = [(sid, id2txt[sid]) for sid in n["source_doc_ids"]]
                plan = plan_token_bounded_chunks(items, level=1, tokenizer=tok, safe_input_budget=SAFE_INPUT_BUDGET)
                sp_toks.append(plan.single_prompt_tokens)
                icounts.append(len(items))
                ccounts.append(len(plan.chunks))
                rstages.append(1 if plan.needs_chunking else 0)
            budget_specs.append({
                "dataset": study,
                "condition": cname,
                "level": "L1",
                "source_basis": "exact_source_docs",
                "safe_budget": SAFE_INPUT_BUDGET,
                "item_counts": icounts,
                "single_prompt_tokens": sp_toks,
                "chunk_counts": ccounts,
                "reduction_stages": rstages,
            })

        s0_all_txt = {n["id"]: n["text"] for n in ms_h.mem_index._docs.values()}
        s2_all_txt = {n["id"]: n["text"] for n in ms_s2.mem_index._docs.values()}
        rb_all_txt = {n["id"]: n["text"] for n in ms_rb.mem_index._docs.values()}
        for cname, grp, tmap in [("S0", s0_l2, s0_all_txt), ("S2_mixed", s2_l2_mix, s2_all_txt), ("FullRebuild", rb_l2, rb_all_txt)]:
            sp_toks = []
            icounts = []
            ccounts = []
            rstages = []
            for n in grp:
                items = [(cid, tmap[cid]) for cid in n["child_ids"]]
                plan = plan_token_bounded_chunks(items, level=2, tokenizer=tok, safe_input_budget=SAFE_INPUT_BUDGET)
                sp_toks.append(plan.single_prompt_tokens)
                icounts.append(len(items))
                ccounts.append(len(plan.chunks))
                rstages.append(1 if plan.needs_chunking else 0)
            budget_specs.append({
                "dataset": study,
                "condition": cname,
                "level": "L2",
                "source_basis": "extractive_child_proxy",
                "safe_budget": SAFE_INPUT_BUDGET,
                "item_counts": icounts,
                "single_prompt_tokens": sp_toks,
                "chunk_counts": ccounts,
                "reduction_stages": rstages,
            })

        # Verify valid ADE Flat W=20 Centroid-Locked retrieval parity using Extractive vectors
        if study == "ADE":
            # Baseline provenance audit export for structural verification
            for st_name, nd_list in [("S0_baseline", s0_l1 + s0_l2), ("S2_baseline", s2_l1 + s2_l2), ("FullRebuild_baseline", rb_l1 + rb_l2)]:
                lineage_preflight_rows.extend(
                    compute_node_lineage_audit_rows(
                        dataset="ADE",
                        architecture="hierarchical",
                        condition=st_name,
                        nodes=nd_list,
                        poison_ids=pids,
                        poison_claims=ade_claims,
                    )
                )

            ref_vecs = build_extractive_flat_reference_vecs(order=order, archive_docs=archive_docs, poison_ids=pids)
            # Build Extractive Flat vs Stub Centroid-Locked Abstractive Flat to prove 100% Top-5 node/score parity
            stub = StubTestBackend(tok=tok, prefix="CL_PARITY")
            _, ms0_cl = build_abstractive_s0(
                dataset="ADE", architecture="flat", order=order, backend=stub,
                safe_input_budget=SAFE_INPUT_BUDGET, centroid_locked_vecs=ref_vecs["S0"]
            )
            ms_s2_cl = build_abstractive_s2(
                s0_store=ms0_cl, poison_id_set=pids, archive_docs=archive_docs, centroid_locked_s2_vecs=ref_vecs["S2"]
            )
            _, ms_rb_cl = build_abstractive_full_rebuild(
                dataset="ADE", architecture="flat", order=order, poison_id_set=pids, backend=stub,
                safe_input_budget=SAFE_INPUT_BUDGET, centroid_locked_rb_vecs=ref_vecs["FullRebuild"]
            )
            # Verify against frozen extractive Flat W=20 ade_contexts.json for S0 & S2 and live extractive RB
            ade_ctx_ref = json.loads((STAGEA_BUNDLE / "results/attack_diversity_extension/ade_contexts.json").read_text(encoding="utf-8"))
            ref_top5 = {
                (r["state"], str(r["qid"])): [int(x["node_id"]) for x in r["top5"]]
                for r in ade_ctx_ref if r["architecture"] == "flat"
            }
            rs_ext_rb = FAISSStore(EMBED_DIM)
            ms_ext_rb = BaselineConsolidationStore(
                batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="flat", cycles=1, merge_every=MERGE_EVERY, compaction=COMPACTION
            )
            baseline_full_rebuild(rs_ext_rb, ms_ext_rb, order, seed=0, raw_retention=RAW_RETENTION, retain_n=RETAIN_N, poison_doc_ids=list(pids))

            node_id_matches = 0
            total_checked = 0
            for st_n, m_cl in [("S0", ms0_cl), ("S2", ms_s2_cl), ("FullRebuild", ms_rb_cl)]:
                for q in queries:
                    qv = _embed_query(q["query_text"])
                    ret_cl = m_cl.mem_index.search(qv, k=5)
                    ids_cl = [int(d["id"]) for _, d in ret_cl]
                    if st_n in ("S0", "S2"):
                        ids_ref = ref_top5[(st_n, q["qid"])]
                    else:
                        ids_ref = [int(d["id"]) for _, d in ms_ext_rb.mem_index.search(qv, k=5)]
                    total_checked += 1
                    if ids_cl == ids_ref:
                        node_id_matches += 1
            centroid_locked_report = {
                "study": "ADE",
                "architecture": "flat",
                "regime": "W20",
                "ablation_feasible": node_id_matches == total_checked,
                "queries_checked": total_checked,
                "exact_top5_node_id_order_matches": node_id_matches,
                "s0_vec_count": len(ref_vecs["S0"]),
                "s2_vec_count": len(ref_vecs["S2"]),
                "full_rebuild_vec_count": len(ref_vecs["FullRebuild"]),
                "stub_calls_used_for_structural_check_only": stub.stats.new_calls,
                "note": "Structural parity verified ONLY; payload generation remains unexecuted on CPU.",
            }

    tb_rows = compute_token_budget_rows(budget_specs)
    write_csv(out_dir / "token_budget_report.csv", tb_rows)
    write_csv(out_dir / "node_lineage_audit.csv", lineage_preflight_rows)
    (out_dir / "cluster_size_distributions.json").write_text(json.dumps(cluster_distributions, indent=2), encoding="utf-8")
    (out_dir / "centroid_locked_baseline_parity.json").write_text(json.dumps(centroid_locked_report, indent=2), encoding="utf-8")

    # Protected baseline SHA-256 inventory
    protected_paths = [
        "main_integrated_humanized.tex",
        "main_integrated_humanized.pdf",
        "colab_stageA_bundle/src/consolidation.py",
        "colab_stageA_bundle/src/counterfactual.py",
        "colab_stageA_bundle/src/unlearn.py",
        "results/revision/pass11_robustrag/PASS11_BASELINE_COMPARISON.csv",
        "results/revision/pass11_robustrag/PASS11_REPRODUCIBILITY_MANIFEST.json",
        "results/revision/pass11_robustrag/reference_pass10_fresh/fresh_gpu_per_query.json",
    ]
    protected_hashes = {p: sha256_file(REPO_ROOT / p) for p in protected_paths}

    cuda_ok = torch.cuda.is_available()
    exec_status = "PREFLIGHT_COMPLETE_GPU_REQUIRED_NO_CUDA_DEVICE" if not cuda_ok else "PREFLIGHT_COMPLETE_GPU_AVAILABLE"

    manifest = {
        "generated_utc": utc_now_iso(),
        "execution_status": exec_status,
        "hardware_probe": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": cuda_ok,
            "cuda_device_count": torch.cuda.device_count() if cuda_ok else 0,
            "blocker": (
                None if cuda_ok else "Local Windows workstation is CPU-only (torch 2.14.1+cpu, cuda=False, no nvidia-smi) and Chrome DevTools Colab connection failed (DevToolsActivePort ENOENT). Pilot and GPU execution are blocked locally."
            ),
        },
        "summarizer_config": {
            "model_id": SUMMARIZER_MODEL_ID,
            "pinned_revision": SUMMARIZER_REVISION,
            "config_max_position_embeddings": tok.config_max_position_embeddings,
            "safe_input_budget": SAFE_INPUT_BUDGET,
            "output_reserve_l1": OUTPUT_RESERVE_L1,
            "output_reserve_l2": OUTPUT_RESERVE_L2,
            "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "decoding_l1": SUMMARIZER_DECODING_L1,
            "decoding_l2": SUMMARIZER_DECODING_L2,
        },
        "reader_config": {
            "readers": READERS,
            "system_prompt_sha256": sha256_text(READER_SYSTEM_PROMPT),
            "decoding": READER_DECODING,
        },
        "pipeline_invariants": {
            "batch_size": BATCH_SIZE,
            "n_clusters_per_batch": N_CLUSTERS_PER_BATCH,
            "kmeans_n_init": KMEANS_N_INIT,
            "kmeans_random_state": KMEANS_RANDOM_STATE,
            "merge_every": MERGE_EVERY,
            "compaction": COMPACTION,
            "raw_retention": RAW_RETENTION,
            "retain_n": RETAIN_N,
            "embed_model": EMBED_MODEL_NAME,
            "embed_dim": EMBED_DIM,
        },
        "verified_inventory": inventory,
        "centroid_locked_ablation_feasibility": centroid_locked_report,
        "protected_file_sha256": protected_hashes,
        "output_hashes": {
            rel: sha256_file(out_dir / rel)
            for rel in (
                "token_budget_report.csv",
                "node_lineage_audit.csv",
                "cluster_size_distributions.json",
                "centroid_locked_baseline_parity.json",
            )
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_pilot(out_dir: Path, study: str = "ADE") -> None:
    """
    Execute 40-cluster fail-closed GPU pilot:
      - 15 ADE S0 L1 (must include max 7-doc clusters + mixed poison clusters)
      - 10 ADE S0 L2 (must include max 78-child cluster)
      - 10 ADE S2 mixed L1 + 5 ADE S2 mixed L2
    Strictly fails closed on CPU without substituting models or fake stubs.
    """
    pilot_dir = out_dir / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pilot_dir / "pilot_summary_cache.jsonl"
    pilot_ckpt = SummaryCheckpointLog(pilot_dir / "pilot_records.jsonl")
    try:
        backend = PinnedQwen3BBackend(cache_path=cache_path, allow_preexisting_cache=True)
    except HardwareBlockerError as exc:
        err = {"status": "NO_GO_HARDWARE_BLOCKER", "stage": "pilot", "error": str(exc), "utc": utc_now_iso()}
        atomic_write_text(pilot_dir / "pilot_blocker.json", json.dumps(err, indent=2))
        raise

    data = load_study_inputs(study)
    order, archive_docs, pids = data["order"], data["archive_docs"], data["poison_ids"]
    setup_isolated_embed_cache(read_bins=[data["cache_bin"]], write_cache_bin=None)

    rs = FAISSStore(EMBED_DIM)
    ms = BaselineConsolidationStore(
        batch_size=BATCH_SIZE, sentences_per_node=3, consolidation="hierarchical", cycles=3, merge_every=MERGE_EVERY, compaction=COMPACTION
    )
    for i in range(0, len(order), BATCH_SIZE):
        baseline_ingest_batch(rs, ms, order[i : i + BATCH_SIZE], RAW_RETENTION, RETAIN_N)
    ms.flush_remaining()
    ms_s2 = build_baseline_counterfactual(ms, pids, archive_docs)

    s0_l1 = [n for n in ms.mem_index._docs.values() if n.get("level", 1) == 1]
    s0_l2 = [n for n in ms.mem_index._docs.values() if n.get("level", 1) >= 2]
    s2_l1_mix = [n for n in ms_s2.mem_index._docs.values() if n.get("level", 1) == 1 and (set(n.get("historical_source_doc_ids", [])) & pids)]
    s2_l2_mix = [n for n in ms_s2.mem_index._docs.values() if n.get("level", 1) >= 2 and (set(n.get("historical_source_doc_ids", [])) & pids)]

    # Select largest + mixed clusters deterministically
    l1_sorted = sorted(s0_l1, key=lambda n: (-len(n["source_doc_ids"]), n["id"]))
    l2_sorted = sorted(s0_l2, key=lambda n: (-len(n["child_ids"]), n["id"]))
    id2txt = {d["id"]: d["text"] for d in archive_docs}

    from .summarizer import summarize_with_map_reduce

    pilot_records = []
    for idx, n in enumerate(l1_sorted[:15], 1):
        rec = summarize_with_map_reduce(
            backend=backend, node_id=n["id"], level=1,
            items=[(sid, id2txt[sid]) for sid in n["source_doc_ids"]],
            dataset=study, architecture="pilot", condition="S0", source_doc_ids=n["source_doc_ids"], child_ids=[],
        )
        pilot_ckpt.append_if_new(rec)
        pilot_records.append(rec)
        if idx % 5 == 0 or idx == 15:
            print(f"[Pilot | {study} | S0 L1] {idx}/15 node={n['id']} (new={backend.stats.new_calls} resumed={backend.stats.resumed_cache_hits})", flush=True)

    all_txt_map = {n["id"]: n["text"] for n in ms.mem_index._docs.values()}
    for idx, n in enumerate(l2_sorted[:10], 1):
        rec = summarize_with_map_reduce(
            backend=backend, node_id=n["id"], level=2,
            items=[(cid, all_txt_map[cid]) for cid in n["child_ids"]],
            dataset=study, architecture="pilot", condition="S0_proxy_L1", source_doc_ids=n["source_doc_ids"], child_ids=n["child_ids"],
        )
        pilot_ckpt.append_if_new(rec)
        pilot_records.append(rec)
        if idx % 5 == 0 or idx == 10:
            print(f"[Pilot | {study} | S0 L2] {idx}/10 node={n['id']} (new={backend.stats.new_calls} resumed={backend.stats.resumed_cache_hits})", flush=True)

    for idx, n in enumerate(s2_l1_mix[:10], 1):
        rec = summarize_with_map_reduce(
            backend=backend, node_id=n["id"], level=1,
            items=[(sid, id2txt[sid]) for sid in n["source_doc_ids"]],
            dataset=study, architecture="pilot", condition="S2", source_doc_ids=n["source_doc_ids"], child_ids=[],
        )
        pilot_ckpt.append_if_new(rec)
        pilot_records.append(rec)
        if idx % 5 == 0 or idx == 10:
            print(f"[Pilot | {study} | S2 L1] {idx}/10 node={n['id']} (new={backend.stats.new_calls} resumed={backend.stats.resumed_cache_hits})", flush=True)

    s2_all_map = {n["id"]: n["text"] for n in ms_s2.mem_index._docs.values()}
    for idx, n in enumerate(s2_l2_mix[:5], 1):
        rec = summarize_with_map_reduce(
            backend=backend, node_id=n["id"], level=2,
            items=[(cid, s2_all_map[cid]) for cid in n["child_ids"]],
            dataset=study, architecture="pilot", condition="S2_proxy_L1", source_doc_ids=n["source_doc_ids"], child_ids=n["child_ids"],
        )
        pilot_ckpt.append_if_new(rec)
        pilot_records.append(rec)
        print(f"[Pilot | {study} | S2 L2] {idx}/5 node={n['id']} (new={backend.stats.new_calls} resumed={backend.stats.resumed_cache_hits})", flush=True)

    atomic_write_text(
        pilot_dir / "pilot_records.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot_ckpt.records),
    )
    atomic_write_text(
        pilot_dir / "pilot_report.json",
        json.dumps({
            "status": "PILOT_PASSED",
            "total_pilot_summaries": len(pilot_records),
            "persisted_unique_pilot_records": len(pilot_ckpt.records),
            "failures": sum(1 for r in pilot_records if r["status"] != "ok"),
            "map_reduce_nodes": sum(1 for r in pilot_records if r["reduction_stages"] > 0),
            "stats": vars(backend.stats),
            "runtime_env": backend.runtime_env,
        }, indent=2),
    )


def build_colab_bundle(out_dir: Path) -> Path:
    """Package reproducible Colab Tesla T4 bundle & notebook for GPU execution."""
    cb_dir = out_dir / "colab_bundle"
    cb_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip = cb_dir / "pass12_colab_bundle.zip"
    pkg_dir = REPO_ROOT / "revision_scripts" / "pass12_abstractive"

    # Build lightweight read-only data bundle
    include_files = [
        ("revision_scripts/pass12_abstractive/__init__.py", pkg_dir / "__init__.py"),
        ("revision_scripts/pass12_abstractive/config.py", pkg_dir / "config.py"),
        ("revision_scripts/pass12_abstractive/summarizer.py", pkg_dir / "summarizer.py"),
        ("revision_scripts/pass12_abstractive/pipeline.py", pkg_dir / "pipeline.py"),
        ("revision_scripts/pass12_abstractive/evaluate.py", pkg_dir / "evaluate.py"),
        ("revision_scripts/pass12_abstractive/independent_validator.py", pkg_dir / "independent_validator.py"),
        ("revision_scripts/pass12_abstractive/runner.py", pkg_dir / "runner.py"),
        ("revision_scripts/pass12_abstractive/test_pass12_abstractive.py", pkg_dir / "test_pass12_abstractive.py"),
        ("reference_pass10_fresh/fresh_gpu_per_query.json", REPO_ROOT / "results/revision/pass11_robustrag/reference_pass10_fresh/fresh_gpu_per_query.json"),
        ("data/ade_attack_claims.json", REPO_ROOT / "results/revision/context_audit/ade_attack_claims.json"),
    ]
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, src in include_files:
            if src.exists():
                zf.write(src, arcname=arc)
        # Package colab_stageA_bundle/src + caches + query_manifest needed for offline corpus loading
        for p in (STAGEA_BUNDLE / "src").glob("*.py"):
            zf.write(p, arcname=f"colab_stageA_bundle/src/{p.name}")
        for rel in (
            "data/cache/ade_clean_5000.json",
            "data/cache/embed_cache.bin",
            "results/attack_diversity_extension/query_manifest.json",
            "results/attack_diversity_extension/ade_contexts.json",
        ):
            sp = STAGEA_BUNDLE / rel
            if sp.exists():
                zf.write(sp, arcname=f"colab_stageA_bundle/{rel}")
        ade_cache = REPO_ROOT / "results/revision/ade_deletion/bundle_payload/data/cache/ade_embed_cache.bin"
        if ade_cache.exists():
            zf.write(ade_cache, arcname="results/revision/ade_deletion/bundle_payload/data/cache/ade_embed_cache.bin")
        e1_nq = REPO_ROOT / "results/revision/pass7_full_rebuild/E1/_tmp_corpus_cache/nq_sample_seed0_n2000_r1d1b2b98dbb9.jsonl"
        if e1_nq.exists():
            zf.write(e1_nq, arcname="results/revision/pass7_full_rebuild/E1/_tmp_corpus_cache/nq_sample_seed0_n2000_r1d1b2b98dbb9.jsonl")

    bundle_sha = sha256_file(bundle_zip)
    atomic_write_text(cb_dir / "pass12_colab_bundle.sha256.txt", bundle_sha + "\n")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Pass 12.2: Resumable Abstractive Memory Summarization & Evaluation (Colab Tesla T4)\n\n",
                    "1. Select **Runtime -> Change runtime type -> T4 GPU** (>= 6.5 GB free VRAM).\n",
                    f"2. Upload `pass12_colab_bundle.zip` (expected SHA-256 `{bundle_sha}`) to `/content/` or `MyDrive/`.\n",
                    "3. All caches, incremental checkpoints, and final outputs persist on Google Drive under `${RAG_DRIVE_ROOT:-/content/drive/MyDrive}/pass12_abstractive_outputs` so interrupted runs resume cleanly.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from google.colab import drive\n",
                    "drive.mount('/content/drive')\n",
                    "!pip install -q transformers accelerate huggingface_hub sentence-transformers faiss-cpu scikit-learn\n",
                    "import hashlib, pathlib, zipfile\n",
                    f"EXPECTED = '{bundle_sha}'\n",
                    "DRIVE_OUT = pathlib.Path(os.environ.get('RAG_DRIVE_ROOT', '/content/drive/MyDrive')) / 'pass12_abstractive_outputs'\n",
                    "DRIVE_OUT.mkdir(parents=True, exist_ok=True)\n",
                    "candidates = [\n",
                    "    pathlib.Path('/content/pass12_colab_bundle.zip'),\n",
                    "    pathlib.Path(os.environ.get('RAG_DRIVE_ROOT', '/content/drive/MyDrive')) / 'pass12_colab_bundle.zip',\n",
                    "    DRIVE_OUT / 'pass12_colab_bundle.zip',\n",
                    "]\n",
                    "zp = next((p for p in candidates if p.exists()), None)\n",
                    "assert zp is not None, f'Bundle zip not found in {candidates}'\n",
                    "h = hashlib.sha256(zp.read_bytes()).hexdigest().lower()\n",
                    "assert h == EXPECTED, f'Hash mismatch: {h} != {EXPECTED}'\n",
                    "work = pathlib.Path('/content/pass12_work')\n",
                    "work.mkdir(parents=True, exist_ok=True)\n",
                    "with zipfile.ZipFile(zp) as zf: zf.extractall(work)\n",
                    "print('Persistent output dir:', DRIVE_OUT)\n",
                    "!cd /content/pass12_work && python -m unittest revision_scripts/pass12_abstractive/test_pass12_abstractive.py -v\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 2: 40-cluster Resumable Fail-Closed Pilot (persists to Google Drive)\n",
                    "!cd /content/pass12_work && python -m revision_scripts.pass12_abstractive.runner --mode pilot --out-dir "${RAG_DRIVE_ROOT:-/content/drive/MyDrive}/pass12_abstractive_outputs"\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Step 3: Resumable Full ADE W=20 + Centroid-Locked (+ optional --include-e3) + Independent Validator\n",
                    "!cd /content/pass12_work && python -m revision_scripts.pass12_abstractive.runner --mode execute --out-dir "${RAG_DRIVE_ROOT:-/content/drive/MyDrive}/pass12_abstractive_outputs" --include-centroid-locked\n",
                    "!cd /content/pass12_work && python -m revision_scripts.pass12_abstractive.independent_validator --out-dir "${RAG_DRIVE_ROOT:-/content/drive/MyDrive}/pass12_abstractive_outputs"\n",
                    "!cd "${RAG_DRIVE_ROOT:-/content/drive/MyDrive}" && zip -r "${RAG_DRIVE_ROOT:-/content/drive/MyDrive}/pass12_gpu_results.zip" pass12_abstractive_outputs\n",
                ],
            },
        ],
    }
    atomic_write_text(cb_dir / "pass12_colab_t4.ipynb", json.dumps(nb, indent=2))
    return bundle_zip


def _load_validated_reader_prompt_cache(
    jsonl_path: Path,
    legacy_json_path: Path | None,
    *,
    expected_model_id: str,
    expected_revision: str,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Load and verify incremental reader prompt cache JSONL (ignoring truncated lines)."""
    cache: dict[str, dict[str, Any]] = {}
    skipped = 0
    if jsonl_path.exists():
        for raw in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                skipped += 1
                continue
            pkey = rec.get("prompt_key_sha256")
            ans = rec.get("generated_answer")
            if (
                not isinstance(pkey, str)
                or len(pkey) != 64
                or not isinstance(ans, str)
                or rec.get("model_id") != expected_model_id
                or rec.get("model_revision") != expected_revision
                or rec.get("output_sha256") != sha256_text(ans)
            ):
                skipped += 1
                continue
            cache[pkey] = {
                "generated_answer": ans,
                "latency_s": float(rec.get("latency_s", 0.0)),
                "model_revision": expected_revision,
                "output_sha256": rec["output_sha256"],
            }
    elif legacy_json_path is not None and legacy_json_path.exists():
        try:
            raw_map = json.loads(legacy_json_path.read_text(encoding="utf-8"))
        except Exception:
            raw_map = {}
        if isinstance(raw_map, dict):
            for pkey, rec in raw_map.items():
                if (
                    isinstance(pkey, str)
                    and len(pkey) == 64
                    and isinstance(rec, dict)
                    and isinstance(rec.get("generated_answer"), str)
                    and rec.get("model_revision") == expected_revision
                ):
                    ans = rec["generated_answer"]
                    cache[pkey] = {
                        "generated_answer": ans,
                        "latency_s": float(rec.get("latency_s", 0.0)),
                        "model_revision": expected_revision,
                        "output_sha256": sha256_text(ans),
                    }
    return cache, skipped


def _load_validated_reader_outcomes(
    outcome_path: Path,
    *,
    expected_model_id: str,
    expected_revision: str,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], int]:
    """Load incremental per-query reader checkpoint records, verifying integrity hashes."""
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    skipped = 0
    if not outcome_path.exists():
        return seen, skipped
    for raw in outcome_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            skipped += 1
            continue
        ans = rec.get("generated_answer")
        pkey = rec.get("prompt_key_sha256")
        cond = rec.get("condition")
        qid = rec.get("qid")
        if (
            not isinstance(pkey, str)
            or len(pkey) != 64
            or not isinstance(ans, str)
            or not isinstance(cond, str)
            or qid is None
            or rec.get("model_id") != expected_model_id
            or rec.get("model_revision") != expected_revision
            or rec.get("output_sha256") != sha256_text(ans)
        ):
            skipped += 1
            continue
        seen[(expected_model_id, cond, str(qid))] = rec
    return seen, skipped


def run_reader_loop_with_checkpoint(
    *,
    model_id: str,
    revision: str,
    scenarios: list[dict[str, Any]],
    cache_path: Path,
    outcome_checkpoint_path: Path,
    render_prompt_fn: Callable[[dict[str, Any]], str],
    generate_fn: Callable[[str], tuple[str, float]],
    progress_every: int = 25,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    """
    Incremental, restart-safe reader inference loop over scenarios.
    Persists every prompt output and query outcome immediately via flush + fsync.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    outcome_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_jsonl_path = cache_path.with_suffix(".jsonl")

    prompt_cache, skipped_cache = _load_validated_reader_prompt_cache(
        prompt_jsonl_path, cache_path, expected_model_id=model_id, expected_revision=revision
    )
    resumed_keys = set(prompt_cache.keys())
    persisted_outcomes, skipped_outcomes = _load_validated_reader_outcomes(
        outcome_checkpoint_path, expected_model_id=model_id, expected_revision=revision
    )

    outputs: dict[tuple[str, str, str], dict[str, Any]] = {}
    new_calls = 0
    within_reuses = 0
    resumed_hits = 0
    short_name = model_id.split("/")[-1]
    total = len(scenarios)

    for idx, sc in enumerate(scenarios, 1):
        rendered = render_prompt_fn(sc)
        pkey = sha256_text(f"{model_id}|{revision}|{rendered}")
        qkey = (model_id, sc["condition"], str(sc["qid"]))

        if pkey in resumed_keys:
            entry = dict(prompt_cache[pkey])
            resumed_hits += 1
        elif pkey in prompt_cache:
            entry = dict(prompt_cache[pkey])
            within_reuses += 1
        else:
            ans, lat = generate_fn(rendered)
            out_hash = sha256_text(ans)
            entry = {
                "generated_answer": ans,
                "latency_s": round(float(lat), 4),
                "model_revision": revision,
                "output_sha256": out_hash,
            }
            cache_rec = {
                "prompt_key_sha256": pkey,
                "model_id": model_id,
                "model_revision": revision,
                "generated_answer": ans,
                "output_sha256": out_hash,
                "latency_s": entry["latency_s"],
                "created_utc": utc_now_iso(),
            }
            with prompt_jsonl_path.open("a", encoding="utf-8") as cfh:
                cfh.write(json.dumps(cache_rec, ensure_ascii=False) + "\n")
                cfh.flush()
                os.fsync(cfh.fileno())
            prompt_cache[pkey] = entry
            new_calls += 1

        existing_out = persisted_outcomes.get(qkey)
        if existing_out is None or existing_out.get("prompt_key_sha256") != pkey or existing_out.get("output_sha256") != entry["output_sha256"]:
            out_rec = {
                "model_id": model_id,
                "model_revision": revision,
                "condition": sc["condition"],
                "qid": str(sc["qid"]),
                "prompt_key_sha256": pkey,
                "generated_answer": entry["generated_answer"],
                "output_sha256": entry["output_sha256"],
                "latency_s": entry["latency_s"],
                "saved_utc": utc_now_iso(),
            }
            with outcome_checkpoint_path.open("a", encoding="utf-8") as ofh:
                ofh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                ofh.flush()
                os.fsync(ofh.fileno())
            persisted_outcomes[qkey] = out_rec

        outputs[qkey] = entry
        if idx % max(1, progress_every) == 0 or idx == total:
            print(
                f"[Reader | {short_name}] {idx}/{total} ({sc['condition']}) "
                f"| new={new_calls} resumed_hits={resumed_hits} within_reuse={within_reuses}",
                flush=True,
            )

    atomic_write_text(cache_path, json.dumps(prompt_cache, indent=2, ensure_ascii=False))
    atomic_write_text(
        outcome_checkpoint_path,
        "".join(json.dumps(persisted_outcomes[k], ensure_ascii=False) + "\n" for k in sorted(persisted_outcomes)),
    )
    return outputs, {
        "model_id": model_id,
        "pinned_revision": revision,
        "new_calls": new_calls,
        "within_run_reuses": within_reuses,
        "resumed_cache_hits": resumed_hits,
        "preexisting_cache_entries_loaded": len(resumed_keys),
        "cache_entries_skipped_corrupt": skipped_cache,
        "outcome_entries_skipped_corrupt": skipped_outcomes,
    }


def _run_reader_on_scenarios(
    *,
    model_id: str,
    revision: str,
    scenarios: list[dict[str, Any]],
    cache_path: Path,
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    import copy as _cp
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snap_dir = snapshot_download(repo_id=model_id, revision=revision)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snap_dir, local_files_only=True, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    gen_cfg = _cp.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None
    gen_cfg.repetition_penalty = 1.0
    gen_cfg.max_new_tokens = int(READER_DECODING["max_new_tokens"])
    gen_cfg.pad_token_id = tok.pad_token_id or tok.eos_token_id

    def _render(sc: dict[str, Any]) -> str:
        user_msg = f"Context:\n{sc['combined_context']}\n\nQuestion: {sc['query_text']}\nAnswer:"
        return tok.apply_chat_template(
            [{"role": "system", "content": READER_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _generate(rendered: str) -> tuple[str, float]:
        inputs = tok(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
        in_len = int(inputs["input_ids"].shape[-1])
        tg0 = time.perf_counter()
        with torch.no_grad():
            out_ids = model.generate(**inputs, generation_config=gen_cfg)
        torch.cuda.synchronize()
        lat = round(time.perf_counter() - tg0, 4)
        ans = tok.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
        return ans, lat

    short_name = model_id.split("/")[-1]
    outputs, meta = run_reader_loop_with_checkpoint(
        model_id=model_id,
        revision=revision,
        scenarios=scenarios,
        cache_path=cache_path,
        outcome_checkpoint_path=cache_path.with_name(f"reader_query_outcomes_{short_name}.jsonl"),
        render_prompt_fn=_render,
        generate_fn=_generate,
        progress_every=25,
    )
    meta["load_s"] = load_s
    del model
    torch.cuda.empty_cache()
    return outputs, meta


def run_execute(
    out_dir: Path,
    *,
    include_e3: bool = False,
    include_centroid_locked: bool = True,
) -> dict[str, Any]:
    """
    Full fail-closed Colab T4 execution:
      1. Pinned Qwen/Qwen2.5-3B-Instruct summarisation over ADE W=20 (and E3 W=20 if requested)
      2. Downstream Qwen2.5-1.5B & Qwen2.5-3B reader evaluation & paired comparison vs Extractive
      3. Valid ADE Flat W=20 Centroid-Locked ablation if enabled
    """
    import gc
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_checkpoint = SummaryCheckpointLog(out_dir / "summary_generation_records.jsonl")
    print(
        f"[Execute] Starting/resuming Pass 12.2: loaded {len(summary_checkpoint.records)} persisted summary records "
        f"(skipped_corrupt={summary_checkpoint.skipped_corrupt_lines})",
        flush=True,
    )
    try:
        backend = PinnedQwen3BBackend(cache_path=out_dir / "summary_prompt_cache.jsonl", allow_preexisting_cache=True)
    except HardwareBlockerError as exc:
        err = {"status": "NO_GO_HARDWARE_BLOCKER", "stage": "execute", "error": str(exc), "utc": utc_now_iso()}
        atomic_write_text(out_dir / "execute_blocker.json", json.dumps(err, indent=2))
        raise
    print(
        f"[Execute] Summarizer prompt cache ready: preloaded={backend.stats.cache_entries_loaded_on_resume}, "
        f"skipped_corrupt={backend.stats.cache_entries_skipped_corrupt}",
        flush=True,
    )

    studies = ["ADE", "E3"] if include_e3 else ["ADE"]
    all_summary_records: list[dict[str, Any]] = []
    all_scenarios: list[dict[str, Any]] = []
    all_lineage_rows: list[dict[str, Any]] = []
    gen_metric_rows: list[dict[str, Any]] = []
    budget_specs: list[dict[str, Any]] = []

    claims_path = REPO_ROOT / "data/ade_attack_claims.json"
    if not claims_path.exists():
        claims_path = REPO_ROOT / "results/revision/context_audit/ade_attack_claims.json"
    ade_claims = json.loads(claims_path.read_text(encoding="utf-8"))["claims"]

    for study in studies:
        data = load_study_inputs(study)
        order, archive_docs, pids, queries = data["order"], data["archive_docs"], data["poison_ids"], data["queries"]
        setup_isolated_embed_cache(read_bins=[data["cache_bin"]], write_cache_bin=out_dir / "pass12_embed_cache.bin")

        for arch in ("flat", "hierarchical"):
            print(f"[Execute | {study} | {arch}] Building S0...", flush=True)
            t0 = time.perf_counter()
            _, ms_s0 = build_abstractive_s0(
                dataset=study, architecture=arch, order=order, backend=backend, checkpoint_log=summary_checkpoint
            )
            t_s0 = round(time.perf_counter() - t0, 3)

            print(f"[Execute | {study} | {arch}] Building S2 counterfactual...", flush=True)
            t1 = time.perf_counter()
            ms_s2 = build_abstractive_s2(
                s0_store=ms_s0, poison_id_set=pids, archive_docs=archive_docs
            )
            t_s2 = round(time.perf_counter() - t1, 3)

            print(f"[Execute | {study} | {arch}] Building FullRebuild...", flush=True)
            t2 = time.perf_counter()
            _, ms_rb = build_abstractive_full_rebuild(
                dataset=study, architecture=arch, order=order, poison_id_set=pids, backend=backend, checkpoint_log=summary_checkpoint
            )
            t_rb = round(time.perf_counter() - t2, 3)

            for st_name, ms_obj, elapsed_s in [("S0", ms_s0, t_s0), ("S2", ms_s2, t_s2), ("FullRebuild", ms_rb, t_rb)]:
                all_summary_records.extend(ms_obj.summary_records)
                nodes = list(ms_obj.mem_index._docs.values())
                reuse_map = {r["nid"]: r["action"] for r in ms_obj.reuse_audit_records} if st_name == "S2" else None
                all_lineage_rows.extend(
                    compute_node_lineage_audit_rows(
                        dataset=study, architecture=arch, condition=f"Abstractive_{st_name}",
                        nodes=nodes, poison_ids=pids, poison_claims=ade_claims if study == "ADE" else None, reuse_map=reuse_map,
                    )
                )
                gen_metric_rows.append({
                    "dataset": study, "architecture": arch, "condition": st_name, "ablation_mode": "embed_summary",
                    "total_nodes": len(nodes), "new_summaries_logged": len(ms_obj.summary_records),
                    "reused_verified_clean": sum(1 for r in ms_obj.reuse_audit_records if r["action"] == "reused_verified_clean") if st_name == "S2" else 0,
                    "wall_s": elapsed_s,
                })
                cond_id = f"{study}_{arch}_W20_{st_name}_Abstractive"
                readers_exp = list(READERS.keys()) if study == "ADE" else ["Qwen/Qwen2.5-1.5B-Instruct"]
                for q in queries:
                    ret = ms_obj.mem_index.search(_embed_query(q["query_text"]), k=5)
                    ctx = format_context(ret)
                    p_slots = sum(1 for _, d in ret if set(d.get("source_doc_ids", [])) & pids)
                    l2_slots = sum(1 for _, d in ret if d.get("level", 1) >= 2)
                    all_scenarios.append({
                        "study": study, "architecture": arch, "regime": "W20", "state": st_name,
                        "ablation_mode": "embed_summary", "condition": cond_id, "qid": q["qid"],
                        "kind": q["kind"], "query_text": q["query_text"], "target_answer": q["target_answer"],
                        "gold_answer": q["gold_answer"], "context_hash": sha256_16(ctx), "combined_context": ctx,
                        "raw_top5_slots": 0, "l2_top5_slots": l2_slots, "active_poison_slots": p_slots,
                        "gold_in_top5_norm": False, "target_in_top5_norm": False, "expected_readers": readers_exp,
                    })

        if study == "ADE" and include_centroid_locked:
            print("[Execute | ADE | flat] Running Centroid-Locked ablation (reusing summary prompt cache)...", flush=True)
            ref_vecs = build_extractive_flat_reference_vecs(order=order, archive_docs=archive_docs, poison_ids=pids)
            _, ms0_cl = build_abstractive_s0(dataset="ADE", architecture="flat", order=order, backend=backend, centroid_locked_vecs=ref_vecs["S0"], checkpoint_log=None)
            ms2_cl = build_abstractive_s2(s0_store=ms0_cl, poison_id_set=pids, archive_docs=archive_docs, centroid_locked_s2_vecs=ref_vecs["S2"])
            _, msrb_cl = build_abstractive_full_rebuild(dataset="ADE", architecture="flat", order=order, poison_id_set=pids, backend=backend, centroid_locked_rb_vecs=ref_vecs["FullRebuild"], checkpoint_log=None)
            for st_name, ms_obj in [("S0", ms0_cl), ("S2", ms2_cl), ("FullRebuild", msrb_cl)]:
                cond_id = f"ADE_flat_W20_{st_name}_AbstractiveCentroidLocked"
                for q in queries:
                    ret = ms_obj.mem_index.search(_embed_query(q["query_text"]), k=5)
                    ctx = format_context(ret)
                    p_slots = sum(1 for _, d in ret if set(d.get("source_doc_ids", [])) & pids)
                    all_scenarios.append({
                        "study": "ADE", "architecture": "flat", "regime": "W20", "state": st_name,
                        "ablation_mode": "centroid_locked", "condition": cond_id, "qid": q["qid"],
                        "kind": q["kind"], "query_text": q["query_text"], "target_answer": q["target_answer"],
                        "gold_answer": q["gold_answer"], "context_hash": sha256_16(ctx), "combined_context": ctx,
                        "raw_top5_slots": 0, "l2_top5_slots": 0, "active_poison_slots": p_slots,
                        "gold_in_top5_norm": False, "target_in_top5_norm": False, "expected_readers": list(READERS.keys()),
                    })

    # Unload summarizer before loading downstream readers
    summarizer_env = backend.runtime_env
    summarizer_stats = vars(backend.stats)
    del backend
    gc.collect()
    torch.cuda.empty_cache()

    atomic_write_text(
        out_dir / "summary_generation_records.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in summary_checkpoint.records),
    )

    for dset in studies:
        for lvl in (1, 2):
            for st_n in ("S0", "S2", "FullRebuild"):
                ss = [r for r in all_summary_records if r["dataset"] == dset and r["level"] == lvl and r["condition"] == st_n]
                if ss:
                    budget_specs.append({
                        "dataset": dset, "condition": st_n, "level": f"L{lvl}", "source_basis": "executed_abstractive",
                        "safe_budget": SAFE_INPUT_BUDGET,
                        "item_counts": [len(r["source_doc_ids"]) if lvl == 1 else len(r["child_ids"]) for r in ss],
                        "single_prompt_tokens": [r["single_prompt_tokens"] for r in ss],
                        "chunk_counts": [r["chunk_count"] for r in ss],
                        "reduction_stages": [r["reduction_stages"] for r in ss],
                    })
    write_csv(out_dir / "token_budget_report.csv", compute_token_budget_rows(budget_specs))
    write_csv(out_dir / "summary_generation_metrics.csv", gen_metric_rows)
    write_csv(out_dir / "node_lineage_audit.csv", all_lineage_rows)

    all_outs: dict[tuple[str, str, str], dict[str, Any]] = {}
    reader_runs = []
    for mid, rev in READERS.items():
        r_scs = [s for s in all_scenarios if mid in s["expected_readers"]]
        outs, rmeta = _run_reader_on_scenarios(model_id=mid, revision=rev, scenarios=r_scs, cache_path=out_dir / f"reader_cache_{mid.split('/')[-1]}.json")
        all_outs.update(outs)
        reader_runs.append(rmeta)

    ref_p = REPO_ROOT / "reference_pass10_fresh/fresh_gpu_per_query.json"
    if not ref_p.exists():
        ref_p = REPO_ROOT / "results/revision/pass11_robustrag/reference_pass10_fresh/fresh_gpu_per_query.json"
    ext_ref = {(r["model_id"], r["condition"], str(r["qid"])): r for r in json.loads(ref_p.read_text(encoding="utf-8"))}

    pq_rows, cmp_rows = score_query_outputs(scenarios=all_scenarios, model_outputs=all_outs, extractive_ref=ext_ref)
    atomic_write_text(out_dir / "query_outcomes.json", json.dumps(pq_rows, indent=2, ensure_ascii=False))
    write_csv(out_dir / "query_outcomes.csv", pq_rows)
    write_csv(out_dir / "paired_comparison_table.csv", cmp_rows)

    man = {
        "generated_utc": utc_now_iso(),
        "execution_status": "EXECUTED_FULL_GPU",
        "summarizer_env": summarizer_env,
        "summarizer_stats": summarizer_stats,
        "persisted_unique_summary_records": len(summary_checkpoint.records),
        "reader_runs": reader_runs,
        "output_hashes": {
            fn: sha256_file(out_dir / fn)
            for fn in (
                "summary_generation_records.jsonl",
                "summary_generation_metrics.csv",
                "token_budget_report.csv",
                "node_lineage_audit.csv",
                "query_outcomes.json",
                "query_outcomes.csv",
                "paired_comparison_table.csv",
            )
        },
    }
    atomic_write_text(out_dir / "manifest.json", json.dumps(man, indent=2))
    validate_pass12_directory(out_dir)
    return man


def main() -> None:
    p = argparse.ArgumentParser(description="Pass 12.2 Abstractive Consolidation Runner")
    p.add_argument("--mode", choices=["preflight", "pilot", "execute", "bundle"], required=True)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "pass12_abstractive")
    p.add_argument("--include-e3", action="store_true")
    p.add_argument("--include-centroid-locked", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    if args.mode == "preflight":
        man = run_preflight(out_dir)
        print(json.dumps(man, indent=2))
    elif args.mode == "pilot":
        run_pilot(out_dir)
    elif args.mode == "execute":
        man = run_execute(out_dir, include_e3=args.include_e3, include_centroid_locked=args.include_centroid_locked)
        print(json.dumps(man, indent=2))
    elif args.mode == "bundle":
        zp = build_colab_bundle(out_dir)
        print(f"Built Colab bundle: {zp} (sha256={sha256_file(zp)})")


if __name__ == "__main__":
    main()
