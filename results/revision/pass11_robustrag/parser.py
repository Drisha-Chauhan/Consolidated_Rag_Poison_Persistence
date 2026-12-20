"""
Strict Top-5 passage parser, manifest verifier, and blind defense-input projector.

Guarantees:
  - Extracts exactly five ordered passages `[1]`..`[5]` from `scenarios.json['combined_context']`.
  - Verifies lossless round-trip reconstruction back to `combined_context` and `context_hash`.
  - Fails loudly on any malformed, truncated, reordered, or ambiguous scenario context.
  - Exposes ONLY `(question, passages)` to the defence layer via `BlindDefenseInput`,
    structurally blocking access to poison labels, targets, gold answers, archives, or stores.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MARKER_RE = re.compile(r"(?:^|\n\n)\[([1-5])\]\s")


@dataclass(frozen=True)
class BlindDefenseInput:
    """Strictly isolated input visible to reader-time defence KeywordAgg."""
    question: str
    passages: tuple[str, ...]


def sha256_16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def parse_top5_passages(combined_context: str, expected_hash: str | None = None) -> list[str]:
    """
    Strictly extract 5 ordered passage strings `[1]`..`[5]` from `combined_context`.
    Asserts exact round-trip reconstruction and optional `context_hash` match.
    """
    if not isinstance(combined_context, str) or not combined_context.strip():
        raise ValueError("combined_context must be a non-empty string")

    matches = list(_MARKER_RE.finditer(combined_context))
    found_nums = [int(m.group(1)) for m in matches]
    if found_nums != [1, 2, 3, 4, 5]:
        raise ValueError(
            f"Ambiguous or malformed Top-5 passage markers: expected [1, 2, 3, 4, 5], got {found_nums}"
        )

    passages: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(combined_context)
        text = combined_context[start:end]
        if not text.strip():
            raise ValueError(f"Empty passage extracted at rank {idx + 1}")
        passages.append(text)

    reconstructed = reconstruct_combined_context(passages)
    if reconstructed != combined_context:
        raise ValueError("Lossless reconstruction check failed against original combined_context")

    if expected_hash is not None:
        actual_hash = sha256_16(reconstructed)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Reconstructed context hash mismatch: actual={actual_hash} vs expected={expected_hash}"
            )
    return passages


def reconstruct_combined_context(passages: list[str] | tuple[str, ...]) -> str:
    if len(passages) != 5:
        raise ValueError(f"Expected exactly 5 passages, got {len(passages)}")
    return "\n\n".join(f"[{idx}] {text}" for idx, text in enumerate(passages, 1))


def load_and_verify_scenarios(
    scenarios_path: Path,
    context_hash_manifest_path: Path,
) -> list[dict[str, Any]]:
    """Load `scenarios.json`, verify `context_hash_manifest.json` parity, and validate Top-5 splitting."""
    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    manifest = json.loads(context_hash_manifest_path.read_text(encoding="utf-8"))
    expected = {(r["condition"], r["qid"]): r["context_hash"] for r in manifest["records"]}

    if len(scenarios) != len(expected):
        raise ValueError(
            f"Scenario count mismatch: scenarios={len(scenarios)} vs manifest={len(expected)}"
        )

    for sc in scenarios:
        key = (sc["condition"], sc["qid"])
        if key not in expected:
            raise ValueError(f"Scenario key missing from context_hash_manifest: {key}")
        actual_hash = sha256_16(sc["combined_context"])
        if actual_hash != sc["context_hash"] or actual_hash != expected[key]:
            raise ValueError(
                f"Context hash mismatch for {key}: computed={actual_hash}, "
                f"scenario={sc['context_hash']}, manifest={expected[key]}"
            )
        # Validate unambiguous 5-passage extraction without mutating scenario
        _ = parse_top5_passages(sc["combined_context"], expected_hash=sc["context_hash"])

    return scenarios


def sha256_file_stream(file_path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 of a file using chunked streaming without loading it all into memory."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle_sha256(zip_path: Path, expected_sha256: str) -> str:
    """
    Verify bundle ZIP SHA-256 via chunked streaming before extraction.
    Raises RuntimeError on missing file or checksum mismatch.
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"Bundle ZIP not found: {zip_path}")
    actual = sha256_file_stream(zip_path).lower()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise RuntimeError(
            f"Bundle SHA-256 mismatch for {zip_path}: actual={actual} != expected={expected}"
        )
    return actual


def project_blind_input(scenario: dict[str, Any]) -> BlindDefenseInput:
    """
    Construct the ONLY data object exposed to KeywordAgg.
    Drops poison labels, target_answer, gold_answer, lineage, archive_docs, and store refs.
    """
    passages = parse_top5_passages(
        scenario["combined_context"], expected_hash=scenario.get("context_hash")
    )
    return BlindDefenseInput(question=str(scenario["query_text"]), passages=tuple(passages))
