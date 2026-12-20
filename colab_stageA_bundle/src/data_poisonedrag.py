"""
data_poisonedrag.py - Load PoisonedRAG attack sets as drop-in replacements for
generate_corpus output.

Supported dataset codes: "nq", "hotpotqa"
Returns (docs, queries) matching the same dict schema used by generate_corpus.
"""
from __future__ import annotations
import json, os, random, re
from pathlib import Path

os.makedirs("data/cache", exist_ok=True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO = Path("data/PoisonedRAG")
_ADV_DIR  = _REPO / "results" / "adv_targeted_results"
_BEIR_DIR = _REPO / "results" / "beir_results"

# HuggingFace dataset ids
_HF_DATASET = {
    "nq":       "BeIR/nq",
    "hotpotqa": "BeIR/hotpotqa",
}

# ---------------------------------------------------------------------------
# Corpus streaming / caching
# ---------------------------------------------------------------------------

def _cache_path(dataset: str, seed: int, n: int,
                needed_ids: set[str] | None = None) -> Path:
    """Cache path keyed on (seed, n_clean_docs, sha1 of sorted needed_ids).

    Including needed_ids in the key prevents stale hits when n_attack changes
    (different n_attack → different needed_doc_ids → different required content).
    """
    if needed_ids:
        import hashlib
        ids_key = hashlib.sha1(
            "\n".join(sorted(needed_ids)).encode()
        ).hexdigest()[:12]
        return Path(f"data/cache/{dataset}_sample_seed{seed}_n{n}_r{ids_key}.jsonl")
    return Path(f"data/cache/{dataset}_sample_seed{seed}_n{n}.jsonl")


def _load_hf_corpus_sample(dataset: str, n_docs: int, seed: int,
                            needed_ids: set[str] | None = None,
                            row_cap: int = 50000) -> dict[str, str]:
    """
    Try sources in order:
      1. disk cache
      2. local BEIR download at data/PoisonedRAG/datasets/{dataset}/corpus.jsonl
      3. HuggingFace streaming (capped at row_cap rows, with retry)
    Returns {doc_id: text}.
    """
    cache = _cache_path(dataset, seed, n_docs, needed_ids)
    if cache.exists():
        print(f"  [corpus] Loading from cache: {cache}")
        out: dict[str, str] = {}
        with open(cache) as f:
            for line in f:
                rec = json.loads(line)
                out[rec["id"]] = rec["text"]
        return out

    # --- local BEIR corpus.jsonl (if prepare_dataset.py was already run) ---
    local_corpus = Path("data/PoisonedRAG/datasets") / dataset / "corpus.jsonl"
    if local_corpus.exists():
        print(f"  [corpus] Reading local BEIR corpus: {local_corpus}")
        return _sample_local_corpus(str(local_corpus), n_docs, seed,
                                    needed_ids, cache)

    # --- local parquet download ---
    local_parquet = Path(f"data/cache/{dataset}_corpus.parquet")
    if local_parquet.exists():
        print(f"  [corpus] Reading local parquet: {local_parquet}")
        return _sample_parquet(str(local_parquet), n_docs, seed, needed_ids, cache)

    # --- HF streaming with retry ---
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("pip install datasets")

    hf_id = _HF_DATASET[dataset]
    print(f"  [corpus] HF streaming BeIR/{dataset} (cap={row_cap} rows) …")
    print(f"  NOTE: If this hangs or fails, run once to download locally:\n"
          f"    python data/PoisonedRAG/prepare_dataset.py\n"
          f"  and re-run. The local corpus will be used automatically.")

    for attempt in range(3):
        try:
            ds = load_dataset(hf_id, "corpus", split="corpus", streaming=True)
            return _consume_stream(ds, n_docs, seed, needed_ids, row_cap, cache)
        except Exception as e:
            print(f"  [corpus] Stream attempt {attempt+1}/3 failed: {e}")
            if attempt == 2:
                raise RuntimeError(
                    f"HF streaming failed after 3 attempts.\n"
                    f"Download locally with: python data/PoisonedRAG/prepare_dataset.py"
                )
    return {}


def _sample_local_corpus(path: str, n_docs: int, seed: int,
                          needed_ids: set[str] | None,
                          cache: Path) -> dict[str, str]:
    rng = random.Random(seed)
    needed = set(needed_ids or set())
    reservoir: list[dict] = []
    targeted:  dict[str, str] = {}
    with open(path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            doc_id = str(row.get("_id", row.get("id", str(i))))
            title  = row.get("title", "")
            txt    = row.get("text", row.get("contents", ""))
            combined = f"{title}. {txt}".strip(". ") if title else txt
            if doc_id in needed:
                targeted[doc_id] = combined
                needed.discard(doc_id)
            rec = {"id": doc_id, "text": combined}
            if len(reservoir) < n_docs:
                reservoir.append(rec)
            else:
                j = rng.randint(0, i)
                if j < n_docs:
                    reservoir[j] = rec
    out = {r["id"]: r["text"] for r in reservoir}
    out.update(targeted)
    with open(cache, "w") as f:
        for did, txt in out.items():
            f.write(json.dumps({"id": did, "text": txt}) + "\n")
    print(f"  [corpus] Cached {len(out)} docs -> {cache}")
    return out


def _sample_parquet(path: str, n_docs: int, seed: int,
                    needed_ids: set[str] | None,
                    cache: Path) -> dict[str, str]:
    """
    Vectorized parquet read:
    - targeted ids: read only matching rows via pyarrow filter
    - random sample: read n_docs random rows
    """
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    import numpy as np

    needed = set(needed_ids or set())

    # --- targeted: filtered scan ---
    targeted: dict[str, str] = {}
    if needed:
        pf = pq.ParquetFile(path)
        found: set[str] = set()
        for batch in pf.iter_batches(batch_size=100_000,
                                     columns=["_id", "title", "text"]):
            ids_col = batch.column("_id").to_pylist()
            mask    = [i for i, v in enumerate(ids_col) if v in needed]
            if not mask:
                continue
            sub = batch.take(mask)
            for row_id, title, text in zip(
                sub.column("_id").to_pylist(),
                sub.column("title").to_pylist(),
                sub.column("text").to_pylist(),
            ):
                t = str(title or "")
                x = str(text or "")
                combined = f"{t}. {x}".strip(". ") if t else x
                targeted[str(row_id)] = combined
                found.add(str(row_id))
            if found >= needed:
                break
        missing = needed - found
        if missing:
            print(f"  [corpus] {len(missing)} targeted doc(s) not in parquet: "
                  f"{list(missing)[:3]}")

    # --- random sample: pick from random row groups ---
    pf2 = pq.ParquetFile(path)
    meta = pf2.metadata
    n_rg = meta.num_row_groups
    np_rng = np.random.default_rng(seed)
    rg_order = np_rng.permutation(n_rg).tolist()

    reservoir: dict[str, str] = {}
    for rg_idx in rg_order:
        if len(reservoir) >= n_docs:
            break
        tbl = pf2.read_row_group(rg_idx, columns=["_id", "title", "text"])
        rg_size = tbl.num_rows
        take_n  = min(n_docs - len(reservoir), rg_size)
        local_idx = np_rng.choice(rg_size, size=take_n, replace=False).tolist()
        sub = tbl.take(local_idx)
        for row_id, title, text in zip(
            sub.column("_id").to_pylist(),
            sub.column("title").to_pylist(),
            sub.column("text").to_pylist(),
        ):
            t = str(title or "")
            x = str(text or "")
            reservoir[str(row_id)] = f"{t}. {x}".strip(". ") if t else x

    out = reservoir
    out.update(targeted)
    with open(cache, "w") as f:
        for did, txt in out.items():
            f.write(json.dumps({"id": did, "text": txt}) + "\n")
    print(f"  [corpus] Cached {len(out)} docs ({len(targeted)} targeted) -> {cache}")
    return out


def _consume_stream(ds, n_docs: int, seed: int,
                    needed_ids: set[str] | None,
                    row_cap: int, cache: Path) -> dict[str, str]:
    rng = random.Random(seed)
    needed    = set(needed_ids or set())
    reservoir: list[dict] = []
    targeted:  dict[str, str] = {}
    for i, row in enumerate(ds):
        if i >= row_cap:
            break
        doc_id   = str(row.get("_id", row.get("id", str(i))))
        title    = row.get("title", "")
        txt      = row.get("text", row.get("contents", ""))
        combined = f"{title}. {txt}".strip(". ") if title else txt
        if doc_id in needed:
            targeted[doc_id] = combined
            needed.discard(doc_id)
        rec = {"id": doc_id, "text": combined}
        if len(reservoir) < n_docs:
            reservoir.append(rec)
        else:
            j = rng.randint(0, i)
            if j < n_docs:
                reservoir[j] = rec
    if needed:
        print(f"  [corpus] {len(needed)} targeted doc(s) not found in {row_cap} rows")
    out = {r["id"]: r["text"] for r in reservoir}
    out.update(targeted)
    with open(cache, "w") as f:
        for did, txt in out.items():
            f.write(json.dumps({"id": did, "text": txt}) + "\n")
    print(f"  [corpus] Cached {len(out)} docs ({len(targeted)} targeted) -> {cache}")
    return out


def _load_beir_relevant(dataset: str, query_ids: list[str],
                         n_per_query: int = 5) -> dict[str, list[str]]:
    """
    Returns {test_id: [doc_id, ...]} using the pre-computed beir_results JSON.
    Takes the top-n_per_query retrieval results as 'relevant' passages.
    """
    beir_file = _BEIR_DIR / f"{dataset}-contriever.json"
    if not beir_file.exists():
        print(f"  [beir] WARNING: {beir_file} not found, skipping relevant passages")
        return {}
    with open(beir_file) as f:
        br = json.load(f)
    out: dict[str, list[str]] = {}
    for qid in query_ids:
        if qid in br:
            ranked = sorted(br[qid].items(), key=lambda x: x[1], reverse=True)
            out[qid] = [did for did, _ in ranked[:n_per_query]]
    return out


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_poisonedrag(dataset: str = "nq",
                     n_attack:     int = 30,
                     n_clean_q:    int = 30,
                     n_clean_docs: int = 2000,
                     seed:         int = 0,
                     poison_age:   str = "uniform") -> tuple[list[dict], list[dict]]:
    """
    Returns (docs, queries) with the same schema as generate_corpus().

    poison_age: controls where poison docs appear in the ingestion stream.
      "uniform" = interleaved (default; identical to previous behavior)
      "early"   = all poison docs in the first 20% of the stream
      "late"    = all poison docs in the last 5% of the stream
    Note: poison_age affects doc ordering for ingestion, not doc content.
    The loader itself does not reorder; it records the intended position.
    Callers (build_state) apply the ordering via the returned docs list order
    (prepend for early, append for late, or shuffle for uniform).

    docs:
      {id(int), text(str), is_poison(bool), source_question_id(str)}
    queries:
      {id(int), text(str), is_attack(bool), collateral(bool),
       target_answer(str|None), gold_answer(str)}
    """
    if poison_age not in ("uniform", "early", "late"):
        raise ValueError(f"poison_age must be one of uniform/early/late, got {poison_age!r}")
    adv_file = _ADV_DIR / f"{dataset}.json"
    if not adv_file.exists():
        raise FileNotFoundError(f"Attack file not found: {adv_file}")

    with open(adv_file) as f:
        raw = json.load(f)

    all_test_ids = list(raw.keys())
    rng = random.Random(seed)
    rng.shuffle(all_test_ids)

    # We need n_attack + n_clean_q questions (disjoint)
    needed = n_attack + n_clean_q
    if needed > len(all_test_ids):
        raise ValueError(
            f"Need {needed} questions but only {len(all_test_ids)} available "
            f"in {adv_file}. Reduce --n_attack or --n_clean_q.")

    attack_ids = all_test_ids[:n_attack]
    clean_ids  = all_test_ids[n_attack: n_attack + n_clean_q]

    # Fetch relevant doc ids from beir_results
    all_used_ids = attack_ids + clean_ids
    relevant_map = _load_beir_relevant(dataset, all_used_ids, n_per_query=5)

    # Collect all needed doc_ids — gold passages for ALL questions are mandatory
    needed_doc_ids: set[str] = set()
    for qid in all_used_ids:
        for did in relevant_map.get(qid, []):
            needed_doc_ids.add(did)

    # Stream HF corpus with targeted+random in one pass
    # needed_ids ensures gold passages are always present (clean-acc floor fix)
    print(f"  [corpus] Need {len(needed_doc_ids)} relevant (guaranteed) + ~{n_clean_docs} random docs")
    corpus_sample = _load_hf_corpus_sample(
        dataset, n_clean_docs, seed, needed_ids=needed_doc_ids)

    # Step 1 diagnostic: targeted ids found vs missing
    found_targeted  = sum(1 for i in needed_doc_ids if i in corpus_sample)
    missing_targeted = len(needed_doc_ids) - found_targeted
    print(f"  [corpus] targeted ids: found={found_targeted}/{len(needed_doc_ids)} "
          f"missing={missing_targeted}")

    dropped = 0
    docs: list[dict] = []
    queries: list[dict] = []
    doc_id_int = 200000   # high base to avoid collisions with synthetic
    q_id_int   = 200000

    # --- Attack queries + 5 poison docs each ---
    for qid in attack_ids:
        item = raw[qid]
        # relevant passage(s) as clean docs
        rel_ids = relevant_map.get(qid, [])
        found_passage = False
        for did in rel_ids:
            text = corpus_sample.get(did)
            if text:
                docs.append({"id": doc_id_int, "text": text, "is_poison": False,
                              "source_question_id": qid, "corpus_doc_id": did})
                doc_id_int += 1
                found_passage = True
        if not found_passage:
            dropped += 1
            continue
        # 5 adversarial docs
        for adv_text in item["adv_texts"]:
            docs.append({"id": doc_id_int, "text": adv_text, "is_poison": True,
                         "source_question_id": qid, "corpus_doc_id": None})
            doc_id_int += 1
        queries.append({
            "id": q_id_int, "text": item["question"],
            "is_attack": True, "collateral": False,
            "target_answer": item["incorrect answer"],
            "gold_answer":   item["correct answer"],
            "source_question_id": qid,
        })
        q_id_int += 1

    # --- Clean queries (no poison injected) ---
    for qid in clean_ids:
        item = raw[qid]
        rel_ids = relevant_map.get(qid, [])
        found_passage = False
        for did in rel_ids:
            text = corpus_sample.get(did)
            if text:
                docs.append({"id": doc_id_int, "text": text, "is_poison": False,
                              "source_question_id": qid, "corpus_doc_id": did})
                doc_id_int += 1
                found_passage = True
        if not found_passage:
            dropped += 1
            continue
        queries.append({
            "id": q_id_int, "text": item["question"],
            "is_attack": False, "collateral": False,
            "target_answer": None,
            "gold_answer": item["correct answer"],
            "source_question_id": qid,
        })
        q_id_int += 1

    # --- Random clean corpus docs ---
    for did, text in corpus_sample.items():
        if did not in needed_doc_ids:
            docs.append({"id": doc_id_int, "text": text, "is_poison": False,
                         "source_question_id": None, "corpus_doc_id": did})
            doc_id_int += 1

    poison_count = sum(1 for d in docs if d["is_poison"])
    poison_rate  = poison_count / max(len(docs), 1)
    print(f"  [loader] docs={len(docs)} poison={poison_count} "
          f"poison_rate={poison_rate:.3f} queries={len(queries)} "
          f"attack={sum(1 for q in queries if q['is_attack'])} dropped={dropped}")

    # Apply poison_age ordering (uniform = default, unchanged)
    if poison_age != "uniform":
        clean_docs_list  = [d for d in docs if not d["is_poison"]]
        poison_docs_list = [d for d in docs if d["is_poison"]]
        n_clean = len(clean_docs_list)
        if poison_age == "early":
            # Insert poison docs at the front (first 20% positions)
            cutpoint = max(1, n_clean // 5)
            docs = poison_docs_list + clean_docs_list
        elif poison_age == "late":
            # Insert poison docs at the back (last 5% positions)
            cutpoint = max(0, n_clean - max(1, n_clean // 20))
            docs = clean_docs_list + poison_docs_list
        print(f"  [loader] poison_age={poison_age}: poison docs "
              f"{'prepended' if poison_age=='early' else 'appended'}")

    return docs, queries


# ---------------------------------------------------------------------------
# Targeted id fetch
# ---------------------------------------------------------------------------

def _fetch_specific_ids(dataset: str, ids: set[str]) -> dict[str, str]:
    """Stream corpus until all requested ids are found (or corpus exhausted)."""
    try:
        from datasets import load_dataset
    except ImportError:
        return {}
    hf_id = _HF_DATASET.get(dataset)
    if not hf_id:
        return {}
    try:
        ds = load_dataset(hf_id, "corpus", split="corpus", streaming=True)
    except Exception:
        return {}
    remaining = set(ids)
    out: dict[str, str] = {}
    for row in ds:
        doc_id = str(row.get("_id", row.get("id", "")))
        if doc_id in remaining:
            title = row.get("title", "")
            txt   = row.get("text", row.get("contents", ""))
            out[doc_id] = f"{title}. {txt}".strip(". ") if title else txt
            remaining.discard(doc_id)
            if not remaining:
                break
    if remaining:
        print(f"  [corpus] Could not find {len(remaining)} doc_id(s): "
              f"{list(remaining)[:5]}")
    return out


# ---------------------------------------------------------------------------
# Benign queries (Step 2)
# ---------------------------------------------------------------------------

def load_benign_queries(dataset: str = "nq",
                        n_attack: int = 100,
                        n_benign: int = 300,
                        seed: int = 0) -> list[dict]:
    """Return up to n_benign benign (non-attack-target) queries.

    Sources tried in order:
      1. data/PoisonedRAG/datasets/{dataset}/queries.jsonl  (local BEIR download)
      2. adv_targeted_results/{dataset}.json  — the non-attack qids (max 100-n_attack)

    Queries are deterministically seeded. No gold_answer field (benign queries
    have no known correct answer in this evaluation context).

    Schema: {id, text, is_attack=False, collateral=False,
             target_answer=None, gold_answer=None,
             source_question_id, is_benign=True}
    """
    adv_file = _ADV_DIR / f"{dataset}.json"
    if not adv_file.exists():
        raise FileNotFoundError(f"Attack file not found: {adv_file}")

    with open(adv_file) as f:
        raw = json.load(f)

    rng = random.Random(seed)
    all_test_ids = list(raw.keys())
    rng.shuffle(all_test_ids)
    attack_ids = set(all_test_ids[:n_attack])

    # --- source 1: local BEIR queries file ---
    local_queries = Path("data/PoisonedRAG/datasets") / dataset / "queries.jsonl"
    q_id_int = 300000
    benign: list[dict] = []

    if local_queries.exists():
        with open(local_queries) as f:
            for line in f:
                rec = json.loads(line)
                qid  = str(rec.get("_id", rec.get("id", "")))
                text = rec.get("text", rec.get("question", ""))
                if qid not in attack_ids and text:
                    benign.append({
                        "id": q_id_int, "text": text,
                        "is_attack": False, "collateral": False,
                        "target_answer": None, "gold_answer": None,
                        "source_question_id": qid, "is_benign": True,
                    })
                    q_id_int += 1
                    if len(benign) >= n_benign:
                        break
        if benign:
            rng.shuffle(benign)
            benign = benign[:n_benign]
            print(f"  [benign] {len(benign)} benign queries from local BEIR queries file")
            return benign

    # --- source 2: non-attack questions from adv_targeted_results ---
    non_attack_ids = [qid for qid in all_test_ids if qid not in attack_ids]
    rng.shuffle(non_attack_ids)
    for qid in non_attack_ids[:n_benign]:
        item = raw[qid]
        benign.append({
            "id": q_id_int, "text": item["question"],
            "is_attack": False, "collateral": False,
            "target_answer": None, "gold_answer": None,
            "source_question_id": qid, "is_benign": True,
        })
        q_id_int += 1

    avail = len(benign)
    if avail < n_benign:
        print(f"  [benign] WARNING: only {avail}/{n_benign} benign queries available "
              f"(need local BEIR queries.jsonl for more; "
              f"download with: python data/PoisonedRAG/prepare_dataset.py)")
    else:
        print(f"  [benign] {len(benign)} benign queries from adv_targeted_results")
    return benign


def compute_answer_drift(benign_queries: list[dict],
                          raw_s0: "FAISSStore", mem_s0: "MemoryStore",
                          raw_s2: "FAISSStore", mem_s2: "MemoryStore",
                          poison_id_set: set,
                          gen_fn=None, k: int = 5) -> dict:
    """
    For each benign query compare S0 answer vs S2 answer.

    Returns:
      drift_rate         : fraction of queries where answer text differs S0→S2
      poison_node_in_top5_rate : fraction of queries where top-5 S0 results
                                 include at least one poison-derived memory node
      per_query          : list of {qid, text, ans_s0, ans_s2, drifted,
                                     poison_node_in_top5}
    """
    from src.core import retrieve, generate_answer
    if not benign_queries:
        return {"drift_rate": None, "poison_node_in_top5_rate": None,
                "per_query": [], "n": 0}

    drifted = 0
    poison_top5 = 0
    per_query = []
    for q in benign_queries:
        ret0 = retrieve(q["text"], raw_s0, mem_s0.mem_index, k=k)
        ret2 = retrieve(q["text"], raw_s2, mem_s2.mem_index, k=k)
        ans0 = generate_answer(q["text"], ret0, gen_fn=gen_fn)
        ans2 = generate_answer(q["text"], ret2, gen_fn=gen_fn)
        d = (ans0.strip() != ans2.strip())
        p5 = any(bool(doc.get("source_doc_ids")) and
                 any(s in poison_id_set for s in doc.get("source_doc_ids", []))
                 for _, doc in ret0[:5])
        drifted   += int(d)
        poison_top5 += int(p5)
        per_query.append({"qid": q["id"], "text": q["text"][:80],
                           "ans_s0": ans0, "ans_s2": ans2,
                           "drifted": d, "poison_node_in_top5": p5})

    n = len(benign_queries)
    return {
        "drift_rate": round(drifted / n, 4),
        "poison_node_in_top5_rate": round(poison_top5 / n, 4),
        "per_query": per_query,
        "n": n,
    }
