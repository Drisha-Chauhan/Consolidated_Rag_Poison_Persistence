"""Lightweight offline CPU tests for core matching, FAISS indexing, lineage sync, and S2 counterfactual."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGEA_SRC_ROOT = REPO_ROOT / "colab_stageA_bundle"
if str(STAGEA_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGEA_SRC_ROOT))

import src.core as core
import src.consolidation as cons
import src.counterfactual as cf
import src.memory as mem
import src.unlearn as unlearn
from src.matching import check_both, get_match_fn
from src.memory import Lineage, MemoryStore
from src.unlearn import ingest_batch


class TestCoreProvenanceAndMatching(unittest.TestCase):
    def test_matching_and_article_normalization(self) -> None:
        fn_txt = get_match_fn("nq")
        self.assertTrue(fn_txt("The answer is an Atlantic Ocean.", "Atlantic Ocean"))
        self.assertFalse(fn_txt("There is another ocean nearby.", "the other"))
        hg, ht, both = check_both("Paris and Berlin", "Paris", "Berlin", fn_txt)
        self.assertTrue(hg and ht and both)

        fn_num = get_match_fn("synthetic")
        self.assertTrue(fn_num("Value is 42 today", "42"))
        self.assertFalse(fn_num("Value is 142 today", "42"))

    def test_faiss_store_inner_product_and_lineage_sync(self) -> None:
        store = core.FAISSStore(dim=4)
        vecs = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]], dtype=np.float32)
        store.add_docs([{"id": 10, "text": "doc ten"}, {"id": 11, "text": "doc eleven"}], vecs)
        hits = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=1)
        self.assertEqual(hits[0][1]["id"], 10)
        self.assertAlmostEqual(hits[0][0], 2.0, places=5)

        lin = Lineage()
        lin.add(900, [10, 11])
        self.assertEqual(lin.nodes_for_docs([11]), {900})
        lin.update_node(900, [10])
        self.assertEqual(lin.nodes_for_docs([11]), set())
        lin.remove_node(900)
        self.assertEqual(lin.all_node_ids(), [])

    def test_s2_counterfactual_purges_active_poison_and_archives_history(self) -> None:
        def _fake_embed(texts):
            out = np.zeros((len(texts), 384), dtype=np.float32)
            for idx, txt in enumerate(texts):
                seed = sum((i + 1) * ord(ch) for i, ch in enumerate(txt))
                v = np.random.default_rng(seed).normal(size=384).astype(np.float32)
                v /= np.linalg.norm(v) + 1e-9
                out[idx] = v
            return out

        orig_core_embed = core.embed
        orig_mem_embed = mem.embed
        orig_cons_embed = cons.embed
        orig_cf_embed = cf.embed
        orig_unlearn_embed = unlearn.embed
        core.embed = mem.embed = cons.embed = cf.embed = unlearn.embed = _fake_embed
        try:
            docs = [
                {"id": idx, "text": f"Entity {idx} recorded verified fact {idx}.", "is_poison": idx in {2, 5, 9}}
                for idx in range(1, 11)
            ]
            rs = core.FAISSStore(384)
            ms = MemoryStore(batch_size=10, sentences_per_node=2, n_clusters_per_batch=2, dim=384)
            ingest_batch(rs, ms, docs, raw_retention="recent", retain_n=20)
            ms.flush_remaining()

            poison_ids = {2, 5, 9}
            s2 = cf.build_counterfactual(ms, poison_ids, docs)
            self.assertIsNotNone(s2.historical_lineage)
            for node in s2.mem_index._docs.values():
                self.assertEqual(set(node.get("source_doc_ids", [])) & poison_ids, set())
            for nid, active_docs in s2.lineage.node_to_docs.items():
                self.assertEqual(active_docs & poison_ids, set())
                self.assertTrue(nid in s2.historical_lineage.node_to_docs)
        finally:
            core.embed = orig_core_embed
            mem.embed = orig_mem_embed
            cons.embed = orig_cons_embed
            cf.embed = orig_cf_embed
            unlearn.embed = orig_unlearn_embed


if __name__ == "__main__":
    unittest.main()
