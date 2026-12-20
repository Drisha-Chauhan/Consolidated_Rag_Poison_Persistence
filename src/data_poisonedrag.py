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

def _cache_path(dataset: str, seed: int, n: int) -> Path:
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
    cache = _cache_path(dataset, seed, n_docs)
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
                     seed:         int = 0) -> tuple[list[dict], list[dict]]:
    """
    Returns (docs, queries) with the same schema as generate_corpus().

    docs:
      {id(int), text(str), is_poison(bool), source_question_id(str)}
    queries:
      {id(int), text(str), is_attack(bool), collateral(bool),
       target_answer(str|None), gold_answer(str)}
    """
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
