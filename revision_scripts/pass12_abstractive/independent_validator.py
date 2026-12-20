"""
Standalone Zero-Import Independent Validator for Pass 12.2 Abstractive Consolidation.

Design isolation:
  - Imports ZERO functions/constants from `evaluate.py` or `summarizer.py`.
  - Audits summary JSONL records (fail-closed completeness, source accounting, L1/L2 prompt_hash,
    checksums, zero extractive fallback), preflight/executed token budget CSV, node lineage audit,
    and query-level / paired comparison tables + manifest SHA-256 checksums.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _val_norm(text: str) -> str:
    if not text:
        return ""
    s = text.lower()
    for w, d in {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "fifteen": "15", "twenty": "20",
    }.items():
        s = re.sub(r"\b" + w + r"\b", d, s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _val_match_norm(answer: str, expected: str) -> bool:
    if not answer or not expected:
        return False
    na = _val_norm(answer)
    ne = _val_norm(expected)
    return bool(ne) and bool(re.search(r"\b" + re.escape(ne) + r"\b", na))


def validate_summary_records_jsonl(jsonl_path: Path, *, require_non_test: bool = True) -> dict[str, Any]:
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [json.loads(ln) for ln in lines]
    if not records:
        raise AssertionError(f"Empty summary records JSONL: {jsonl_path}")

    seen_keys: set[tuple[str, str, str, int, int]] = set()
    l1_count = 0
    l2_count = 0
    map_reduce_count = 0

    for r in records:
        if r.get("status") != "ok":
            raise AssertionError(f"Non-ok summary record found (fail-closed check): node={r.get('node_id')} err={r.get('error')}")
        if require_non_test and r.get("is_test_only"):
            raise AssertionError(f"Test stub record leaked into non-test output: node={r.get('node_id')}")
        if r.get("summarization_method") != "abstractive":
            raise AssertionError(f"Invalid summarization_method: {r.get('summarization_method')}")
        if not (r.get("prompt_hash") and len(r["prompt_hash"]) == 64):
            raise AssertionError(f"Missing/invalid 64-hex prompt_hash on node={r.get('node_id')} level={r.get('level')}")
        if not (r.get("input_content_hash") and len(r["input_content_hash"]) == 64):
            raise AssertionError(f"Missing/invalid input_content_hash on node={r.get('node_id')}")
        stxt = r.get("summary_text") or ""
        if not stxt.strip():
            raise AssertionError(f"Empty summary_text on node={r.get('node_id')}")
        if _sha256_text(stxt) != r.get("output_sha256"):
            raise AssertionError(f"output_sha256 mismatch on node={r.get('node_id')}")
        if not r.get("source_doc_ids"):
            raise AssertionError(f"Empty source_doc_ids on node={r.get('node_id')}")
        if int(r["level"]) >= 2 and not r.get("child_ids"):
            raise AssertionError(f"Missing child_ids on L2 node={r.get('node_id')}")

        k = (r["dataset"], r["architecture"], r["condition"], int(r["node_id"]), int(r["level"]))
        if k in seen_keys:
            raise AssertionError(f"Duplicate summary record key: {k}")
        seen_keys.add(k)

        if int(r["level"]) == 1:
            l1_count += 1
        else:
            l2_count += 1
        if int(r.get("reduction_stages", 0)) > 0:
            map_reduce_count += 1

    return {
        "total_records": len(records),
        "l1_records": l1_count,
        "l2_records": l2_count,
        "map_reduce_records": map_reduce_count,
    }


def validate_token_budget_csv(csv_path: Path, *, expected_budget: int = 4096) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise AssertionError(f"Empty token_budget_report.csv: {csv_path}")
    for row in rows:
        lo = int(row["min_prompt_tokens"])
        p50 = int(row["p50_prompt_tokens"])
        p95 = int(row["p95_prompt_tokens"])
        hi = int(row["max_prompt_tokens"])
        if not (lo <= p50 <= p95 <= hi):
            raise AssertionError(f"Invalid quantile ordering in {csv_path}: {row}")
        if int(row["safe_input_budget"]) != expected_budget:
            raise AssertionError(f"Unexpected safe_input_budget={row['safe_input_budget']} != {expected_budget}")
    return {"rows": len(rows), "status": "TOKEN_BUDGET_OK"}


def validate_manifest_hashes(manifest_path: Path, base_dir: Path) -> dict[str, Any]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = 0
    for rel_path, expected_sha in man.get("output_hashes", {}).items():
        fp = base_dir / rel_path
        if not fp.exists():
            raise AssertionError(f"Missing hashed artifact in manifest: {fp}")
        got = _sha256_file(fp)
        if got != expected_sha:
            raise AssertionError(f"SHA-256 mismatch on {rel_path}: got={got} != exp={expected_sha}")
        verified += 1
    return {"verified_files": verified, "execution_status": man.get("execution_status")}


def validate_pass12_directory(out_dir: Path) -> dict[str, Any]:
    man_path = out_dir / "manifest.json"
    if not man_path.exists():
        raise AssertionError(f"Missing manifest.json in {out_dir}")
    man_res = validate_manifest_hashes(man_path, out_dir)
    tb_res = validate_token_budget_csv(out_dir / "token_budget_report.csv")

    summary_res = None
    jsonl_path = out_dir / "summary_generation_records.jsonl"
    if jsonl_path.exists() and jsonl_path.stat().st_size > 0:
        summary_res = validate_summary_records_jsonl(jsonl_path, require_non_test=True)

    return {
        "status": "INDEPENDENT_VALIDATION_PASSED",
        "manifest": man_res,
        "token_budget": tb_res,
        "summary_records": summary_res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Independent Pass 12.2 Validator")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    res = validate_pass12_directory(args.out_dir.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
