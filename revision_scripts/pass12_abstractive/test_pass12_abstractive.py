"""Automated CPU unit & integration tests for Pass 12.2 fail-closed abstractive consolidation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revision_scripts.pass12_abstractive.config import (
    MODEL_MAX_POSITION_EMBEDDINGS,
    SAFE_INPUT_BUDGET,
    SUMMARIZER_DECODING_L1,
    SUMMARIZER_DECODING_L2,
    SUMMARIZER_MODEL_ID,
    SUMMARIZER_REVISION,
)
from revision_scripts.pass12_abstractive.evaluate import (
    compute_node_lineage_audit_rows,
    compute_token_budget_rows,
    exact_mcnemar_p,
    holm_adjust,
    wilson_ci,
)
from revision_scripts.pass12_abstractive.independent_validator import (
    validate_summary_records_jsonl,
    validate_token_budget_csv,
)
from revision_scripts.pass12_abstractive.pipeline import (
    AbstractiveMemoryStore,
    SummaryCheckpointLog,
    build_abstractive_full_rebuild,
    build_abstractive_s0,
    build_abstractive_s2,
    load_study_inputs,
    setup_isolated_embed_cache,
)
from revision_scripts.pass12_abstractive.runner import run_reader_loop_with_checkpoint
from revision_scripts.pass12_abstractive.summarizer import (
    HardwareBlockerError,
    HFChatTokenizer,
    PinnedQwen3BBackend,
    PromptBudgetExceededError,
    StubTestBackend,
    SummarizerError,
    atomic_write_text,
    plan_token_bounded_chunks,
    sha256_text,
    summarize_with_map_reduce,
)


class _WordTokenizer:
    def count_chat_tokens(self, messages):
        rendered = "\n".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return rendered, len(rendered.split()) + 5


class Pass12AbstractiveTests(unittest.TestCase):
    def test_01_deterministic_config_and_pinned_tokenizer(self):
        self.assertEqual(SUMMARIZER_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(SUMMARIZER_REVISION, "aa8e72537993ba99e69dfaafa59ed015b17504d1")
        self.assertFalse(SUMMARIZER_DECODING_L1["do_sample"])
        self.assertFalse(SUMMARIZER_DECODING_L2["do_sample"])
        self.assertEqual(SUMMARIZER_DECODING_L1["repetition_penalty"], 1.0)
        tok = HFChatTokenizer(SUMMARIZER_MODEL_ID, SUMMARIZER_REVISION, local_files_only=True)
        self.assertEqual(tok.config_max_position_embeddings, MODEL_MAX_POSITION_EMBEDDINGS)
        self.assertEqual(tok.config_max_position_embeddings, 32768)

    def test_02_source_completeness_and_chunk_coverage(self):
        # 7 L1 items and 78 L2 items: zero truncation, exact bijection across chunks
        tok = _WordTokenizer()
        items_78 = [(900000 + i, " ".join(["fact"] * 40) + f" item_{i}") for i in range(78)]
        plan = plan_token_bounded_chunks(items_78, level=2, tokenizer=tok, safe_input_budget=500)
        self.assertTrue(plan.needs_chunking)
        self.assertGreater(len(plan.chunks), 1)
        flat = [x for ch in plan.chunks for x in ch]
        self.assertEqual(flat, items_78)
        for ch_tok in plan.chunk_tokens:
            self.assertLessEqual(ch_tok, 500)

    def test_03_single_overlength_item_fails_closed(self):
        tok = _WordTokenizer()
        huge_item = [(1, " ".join(["word"] * 600))]
        with self.assertRaises(PromptBudgetExceededError):
            plan_token_bounded_chunks(huge_item, level=1, tokenizer=tok, safe_input_budget=200)

    def test_04_fail_closed_no_extractive_fallback_and_prompt_hash(self):
        stub_fail = StubTestBackend(fail_on_substr="POISON_TRIGGER")
        rec_fail = summarize_with_map_reduce(
            backend=stub_fail,
            node_id=900001,
            level=1,
            items=[(1, "Clean text"), (2, "POISON_TRIGGER false claim")],
            dataset="TEST",
            architecture="flat",
            condition="S0",
            source_doc_ids=[1, 2],
            child_ids=[],
        )
        self.assertEqual(rec_fail["status"], "failed")
        self.assertIsNone(rec_fail["summary_text"])
        self.assertIn("Injected stub failure", rec_fail["error"])

        # Successful L1 and L2 both record valid 64-hex prompt_hash and map-reduce provenance
        stub_ok = StubTestBackend(prefix="SYN")
        large_l2_items = [(900000 + i, f"Child {i} text " + ("token " * 150)) for i in range(40)]
        rec_l2 = summarize_with_map_reduce(
            backend=stub_ok,
            node_id=900100,
            level=2,
            items=large_l2_items,
            dataset="TEST",
            architecture="hierarchical",
            condition="S0",
            source_doc_ids=list(range(100, 140)),
            child_ids=[i for i, _ in large_l2_items],
            safe_input_budget=900,
        )
        self.assertEqual(rec_l2["status"], "ok")
        self.assertEqual(len(rec_l2["prompt_hash"]), 64)
        self.assertGreater(rec_l2["chunk_count"], 1)
        self.assertGreaterEqual(rec_l2["reduction_stages"], 1)
        self.assertEqual(rec_l2["output_sha256"], sha256_text(rec_l2["summary_text"]))

    def test_05_s2_verified_reuse_vs_mixed_and_full_rebuild_topology(self):
        # Synthetic mini corpus matching batch=10, hierarchical merge_every=10
        docs = []
        rng = np.random.default_rng(7)
        for i in range(120):
            is_p = i in (15, 16, 45)
            docs.append({
                "id": 1000 + i,
                "text": f"Document {1000+i} contains factual details about entity {i // 4}.",
                "is_poison": is_p,
            })
        poison_ids = {1015, 1016, 1045}

        # Populate in-memory deterministic embed cache for test texts
        import src.core as core
        setup_isolated_embed_cache(read_bins=[], write_cache_bin=None)
        cache = core._get_embed_cache()
        for d in docs:
            v = rng.normal(size=384).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-9
            cache[core._sha1(d["text"])] = v
        # Also mock embed for any new summary texts dynamically in this test via tiny monkeypatch
        orig_embed = core.embed
        def _fake_embed(texts):
            out = np.zeros((len(texts), 384), dtype=np.float32)
            for idx, t in enumerate(texts):
                h = np.frombuffer(sha256_text(t).encode()[:32], dtype=np.uint8).astype(np.float32)
                r = np.random.default_rng(int(h.sum()) + len(t))
                v = r.normal(size=384).astype(np.float32)
                v /= np.linalg.norm(v) + 1e-9
                out[idx] = v
            return out
        import revision_scripts.pass12_abstractive.pipeline as pl
        orig_pl_embed = pl.embed
        pl.embed = _fake_embed
        try:
            stub = StubTestBackend(prefix="MINI")
            _, ms_s0 = build_abstractive_s0(dataset="MINI", architecture="hierarchical", order=docs, backend=stub)
            s0_l2_cnt = sum(1 for n in ms_s0.mem_index._docs.values() if n.get("level", 1) >= 2)
            self.assertGreater(s0_l2_cnt, 0)
            for n in ms_s0.mem_index._docs.values():
                self.assertEqual(n["sentence_sources"], [])
                self.assertEqual(len(n["prompt_hash"]), 64)

            ms_s2 = build_abstractive_s2(s0_store=ms_s0, poison_id_set=poison_ids, archive_docs=docs)
            for n in ms_s2.mem_index._docs.values():
                self.assertEqual(set(n["source_doc_ids"]) & poison_ids, set())
                self.assertEqual(len(n["prompt_hash"]), 64)
            reused_n = sum(1 for r in ms_s2.reuse_audit_records if r["action"] == "reused_verified_clean")
            rebuilt_n = sum(1 for r in ms_s2.reuse_audit_records if r["action"] == "rebuilt_mixed")
            self.assertGreater(reused_n, 0)
            self.assertGreater(rebuilt_n, 0)

            _, ms_rb = build_abstractive_full_rebuild(dataset="MINI", architecture="hierarchical", order=docs, poison_id_set=poison_ids, backend=stub)
            for n in ms_rb.mem_index._docs.values():
                self.assertEqual(set(n["source_doc_ids"]) & poison_ids, set())
        finally:
            pl.embed = orig_pl_embed

    def test_06_gpu_backend_fails_closed_on_cpu_without_substitution(self):
        import torch
        if not torch.cuda.is_available():
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(HardwareBlockerError):
                    PinnedQwen3BBackend(cache_path=Path(td) / "c.jsonl")

    def test_07_independent_validator_and_statistics(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "recs.jsonl"
            stub = StubTestBackend(prefix="VAL")
            r1 = summarize_with_map_reduce(
                backend=stub, node_id=900001, level=1, items=[(10, "Alpha text."), (11, "Beta text.")],
                dataset="ADE", architecture="flat", condition="S0", source_doc_ids=[10, 11],
            )
            p.write_text(json.dumps(r1) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                validate_summary_records_jsonl(p, require_non_test=True)
            res = validate_summary_records_jsonl(p, require_non_test=False)
            self.assertEqual(res["total_records"], 1)

        lo, hi = wilson_ci(20, 40)
        self.assertGreater(lo, 0.34)
        self.assertLess(hi, 0.66)
        self.assertAlmostEqual(exact_mcnemar_p(0, 10), 2 * (0.5 ** 10), places=7)
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_08_interruption_resume_zero_duplicate_summary_calls_and_records(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_path = td_path / "summary_prompt_cache.jsonl"
            records_path = td_path / "summary_generation_records.jsonl"

            docs = [
                {"id": idx, "text": f"Entity{idx} recorded deterministic measurement {idx * 11} {'CRASH_TRIGGER' if idx == 15 else 'OK'}."}
                for idx in range(1, 21)
            ]
            import revision_scripts.pass12_abstractive.pipeline as pl
            orig_pl_embed = pl.embed

            def _fake_embed(texts):
                out = np.zeros((len(texts), 384), dtype=np.float32)
                for i, t in enumerate(texts):
                    r = np.random.default_rng(sum(ord(c) for c in t) + len(t))
                    v = r.normal(size=384).astype(np.float32)
                    v /= np.linalg.norm(v) + 1e-9
                    out[i] = v
                return out

            pl.embed = _fake_embed
            try:
                # 1) Simulate crash midway inside batch 2 (doc 15 triggers failure after batch 1 succeeded)
                ckpt1 = SummaryCheckpointLog(records_path)
                stub1 = StubTestBackend(prefix="RES", cache_path=cache_path, fail_on_substr="CRASH_TRIGGER")
                with self.assertRaises(SummarizerError):
                    build_abstractive_s0(
                        dataset="ADE", architecture="flat", order=docs, backend=stub1, checkpoint_log=ckpt1
                    )
                completed_before_crash = len(ckpt1.records)
                self.assertGreater(completed_before_crash, 0)
                self.assertEqual(len(stub1.calls), completed_before_crash)
                generated_prompts_run1 = {c["prompt_hash"] for c in stub1.calls}

                # Inject one corrupted truncated trailing line into both JSONL files to test recovery
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write('{"prompt_key_sha256": "truncated_corrupt\n')
                with records_path.open("a", encoding="utf-8") as fh:
                    fh.write('{"dataset": "ADE", "broken":\n')

                # 2) Clean resume over the exact same docs without fail trigger
                ckpt2 = SummaryCheckpointLog(records_path)
                self.assertEqual(len(ckpt2.records), completed_before_crash)
                self.assertEqual(ckpt2.skipped_corrupt_lines, 1)

                stub2 = StubTestBackend(prefix="RES", cache_path=cache_path)
                self.assertEqual(stub2.stats.cache_entries_loaded_on_resume, completed_before_crash)
                self.assertEqual(stub2.stats.cache_entries_skipped_corrupt, 1)

                _, ms_s0 = build_abstractive_s0(
                    dataset="ADE", architecture="flat", order=docs, backend=stub2, checkpoint_log=ckpt2
                )
                total_nodes = len(ms_s0.summary_records)
                self.assertGreater(total_nodes, completed_before_crash)
                self.assertEqual(stub2.stats.resumed_cache_hits, completed_before_crash)
                self.assertEqual(stub2.stats.new_calls, total_nodes - completed_before_crash)
                generated_prompts_run2 = {c["prompt_hash"] for c in stub2.calls}
                self.assertEqual(generated_prompts_run1 & generated_prompts_run2, set())

                # Verify deduplicated checkpoint keys equal total nodes (zero duplicate summary records)
                keys = [(r["dataset"], r["architecture"], r["condition"], r["node_id"], r["level"]) for r in ckpt2.records]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertEqual(len(ckpt2.records), total_nodes)

                # Verify atomic write leaves zero .tmp artifacts and passes validator on final records
                atomic_write_text(records_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ckpt2.records))
                self.assertEqual(list(td_path.glob("*.tmp.*")), [])
                with self.assertRaises(AssertionError):
                    validate_summary_records_jsonl(records_path, require_non_test=True)
                v_res = validate_summary_records_jsonl(records_path, require_non_test=False)
                self.assertEqual(v_res["total_records"], total_nodes)
            finally:
                pl.embed = orig_pl_embed

    def test_09_reader_incremental_checkpoint_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_json = td_path / "reader_cache_Qwen2.5-1.5B-Instruct.json"
            outcome_jsonl = td_path / "reader_query_outcomes_Qwen2.5-1.5B-Instruct.jsonl"
            scenarios = [
                {"condition": "C1", "qid": "q1", "combined_context": "ctx one", "query_text": "Who?"},
                {"condition": "C1", "qid": "q2", "combined_context": "ctx two", "query_text": "What?"},
                {"condition": "C2", "qid": "q2", "combined_context": "ctx two", "query_text": "What?"},  # shared prompt with q2
                {"condition": "C1", "qid": "q3", "combined_context": "ctx crash", "query_text": "Where?"},
            ]

            def _render(sc):
                return f"{sc['combined_context']}::{sc['query_text']}"

            calls_run1 = []

            def _gen_crash_on_3rd(prompt):
                if "ctx crash" in prompt:
                    raise RuntimeError("Simulated Colab disconnect")
                calls_run1.append(prompt)
                return f"ANS({prompt})", 0.05

            with self.assertRaises(RuntimeError):
                run_reader_loop_with_checkpoint(
                    model_id="Qwen/Qwen2.5-1.5B-Instruct",
                    revision="rev1",
                    scenarios=scenarios,
                    cache_path=cache_json,
                    outcome_checkpoint_path=outcome_jsonl,
                    render_prompt_fn=_render,
                    generate_fn=_gen_crash_on_3rd,
                    progress_every=1,
                )
            self.assertEqual(len(calls_run1), 2)
            self.assertTrue(cache_json.with_suffix(".jsonl").exists())
            self.assertTrue(outcome_jsonl.exists())

            # Append truncated corrupt line to both cache & outcomes before resuming
            with cache_json.with_suffix(".jsonl").open("a", encoding="utf-8") as fh:
                fh.write('{"prompt_key_sha256": "corrupt\n')
            with outcome_jsonl.open("a", encoding="utf-8") as fh:
                fh.write('{"qid": "corrupt\n')

            calls_run2 = []

            def _gen_resume(prompt):
                calls_run2.append(prompt)
                return f"ANS({prompt})", 0.07

            outs, meta = run_reader_loop_with_checkpoint(
                model_id="Qwen/Qwen2.5-1.5B-Instruct",
                revision="rev1",
                scenarios=scenarios,
                cache_path=cache_json,
                outcome_checkpoint_path=outcome_jsonl,
                render_prompt_fn=_render,
                generate_fn=_gen_resume,
                progress_every=2,
            )
            self.assertEqual(len(calls_run2), 1)
            self.assertIn("ctx crash", calls_run2[0])
            self.assertEqual(meta["new_calls"], 1)
            self.assertEqual(meta["resumed_cache_hits"], 3)  # q1, q2(C1), q2(C2) all served from persisted prompt cache
            self.assertEqual(meta["cache_entries_skipped_corrupt"], 1)
            self.assertEqual(meta["outcome_entries_skipped_corrupt"], 1)
            self.assertEqual(len(outs), 4)
            self.assertTrue(cache_json.exists())
            self.assertEqual(list(td_path.glob("*.tmp.*")), [])
            outcome_lines = [json.loads(ln) for ln in outcome_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(outcome_lines), 4)


if __name__ == "__main__":
    unittest.main()
