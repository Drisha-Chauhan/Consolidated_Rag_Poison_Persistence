"""
Read-only preflight validator for Pass 10 fresh uncached GPU recovery bundle.
Verifies context hashes, expected scenario counts (1,500 1.5B; 816 3B ADE),
unique prompt counts (578 and 332), and script syntax without touching Pass 8 outputs.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BUNDLE_DIR = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "colab_pass7_e3_ade_bundle"
FRESH_RUNNER = Path(__file__).resolve().parent / "run_fresh_uncached_gpu.py"


def sha256_16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    py_compile.compile(str(FRESH_RUNNER), doraise=True)
    scenarios = json.loads((BUNDLE_DIR / "scenarios.json").read_text(encoding="utf-8"))
    manifest = json.loads((BUNDLE_DIR / "context_hash_manifest.json").read_text(encoding="utf-8"))
    exp = {(m["condition"], m["qid"]): m["context_hash"] for m in manifest["records"]}
    assert len(scenarios) == 1500 == len(exp), f"Unexpected scenario count {len(scenarios)}"
    for sc in scenarios:
        h = sha256_16(sc["combined_context"])
        assert h == sc["context_hash"] == exp[(sc["condition"], sc["qid"])]

    ade = [s for s in scenarios if s["study"] == "ADE"]
    u15 = {(s["query_text"], s["context_hash"]) for s in scenarios}
    u3 = {(s["query_text"], s["context_hash"]) for s in ade}
    assert len(ade) == 816
    assert len(u15) == 578, f"Expected 578 unique 1.5B prompts, got {len(u15)}"
    assert len(u3) == 332, f"Expected 332 unique 3B prompts, got {len(u3)}"

    print(json.dumps({
        "status": "PREFLIGHT_OK",
        "bundle_dir": str(BUNDLE_DIR),
        "runner_syntax_ok": True,
        "scenarios_15b": len(scenarios),
        "scenarios_3b_ade": len(ade),
        "unique_prompts_15b": len(u15),
        "unique_prompts_3b_ade": len(u3),
        "context_hash_mismatches": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
