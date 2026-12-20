"""
Priority 2: Prepare blinded two-reviewer human adjudication workbook for the
99 NLI entailment-positive candidate rows (53 unique payloads, 25 queries)
from outputs_proposition_nli.zip.

Strictly leaves all human label and adjudication fields BLANK.
Does NOT fill any human label automatically.
"""
from __future__ import annotations

import csv
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NLI_ZIP = ROOT / "results" / "revision" / "context_audit" / "proposition_nli" / "outputs_proposition_nli.zip"
OUT_DIR = ROOT / "results" / "revision" / "context_audit" / "proposition_nli" / "human_adjudication"

LABELS = {
    1: "Entails injected proposition",
    2: "Contradicts injected proposition",
    3: "Topical overlap without entailment",
    4: "Hypothetical/counterfactual",
    5: "Insufficient context",
}


def fmt_prov_status(row: dict) -> str:
    act = bool(row.get("has_active_poison_any_arch"))
    hist = bool(row.get("has_historical_poison_any_arch"))
    same = bool(row.get("same_qid_as_historical_node"))
    return f"active_poison={int(act)}; historical_poison={int(hist)}; same_qid_historical={int(same)}"


def build_scorer_source() -> str:
    return '''"""
Score completed blinded two-reviewer human adjudication sheets for the
99 NLI entailment-positive candidates (53 unique payloads).

Computes:
  - Label completeness checks
  - Raw percent agreement & expected chance agreement
  - Unweighted Cohen's kappa across the 5 categorical labels
  - 5x5 reviewer confusion matrix
  - Disagreement list requiring consensus adjudication
  - Post-consensus breakdown by provenance_status (once resolved)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

VALID_CODES = {"1", "2", "3", "4", "5"}
LABEL_NAMES = {
    "1": "Entails injected proposition",
    "2": "Contradicts injected proposition",
    "3": "Topical overlap without entailment",
    "4": "Hypothetical/counterfactual",
    "5": "Insufficient context",
}


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["blind_item_id"]: row for row in csv.DictReader(f)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()

    rev_a = load_csv(args.dir / "nli_human_adjudication_reviewer_A.csv")
    rev_b = load_csv(args.dir / "nli_human_adjudication_reviewer_B.csv")
    cons = load_csv(args.dir / "nli_human_adjudication_consensus_sheet.csv")

    ids = sorted(rev_a.keys())
    assert set(rev_b.keys()) == set(ids) and set(cons.keys()) == set(ids)

    pairs = []
    missing_a = []
    missing_b = []
    disagreements = []
    for bid in ids:
        la = (rev_a[bid]["reviewer_A_label_code"] or "").strip()
        lb = (rev_b[bid]["reviewer_B_label_code"] or "").strip()
        if la not in VALID_CODES:
            missing_a.append(bid)
        if lb not in VALID_CODES:
            missing_b.append(bid)
        if la in VALID_CODES and lb in VALID_CODES:
            pairs.append((bid, la, lb))
            if la != lb:
                disagreements.append({
                    "blind_item_id": bid,
                    "qid": cons[bid]["qid"],
                    "reviewer_A": f"{la} ({LABEL_NAMES[la]})",
                    "reviewer_B": f"{lb} ({LABEL_NAMES[lb]})",
                    "final_adjudicated_label_code": (cons[bid]["final_adjudicated_label_code"] or "").strip(),
                })

    if not pairs:
        print(json.dumps({
            "status": "AWAITING_HUMAN_LABELS",
            "total_items": len(ids),
            "missing_reviewer_A": len(missing_a),
            "missing_reviewer_B": len(missing_b),
        }, indent=2))
        return

    n = len(pairs)
    agree = sum(1 for _, a, b in pairs if a == b)
    po = agree / n
    ca = Counter(a for _, a, _ in pairs)
    cb = Counter(b for _, _, b in pairs)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in VALID_CODES)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0

    confusion = {a: {b: 0 for b in sorted(VALID_CODES)} for a in sorted(VALID_CODES)}
    for _, a, b in pairs:
        confusion[a][b] += 1

    resolved = [
        (bid, (cons[bid]["final_adjudicated_label_code"] or "").strip(), cons[bid]["provenance_status"])
        for bid in ids
        if (cons[bid]["final_adjudicated_label_code"] or "").strip() in VALID_CODES
    ]
    resolved_counts = Counter(code for _, code, _ in resolved)

    report = {
        "status": "PARTIAL" if (missing_a or missing_b) else "COMPLETE_REVIEWER_LABELS",
        "total_items": len(ids),
        "scored_paired_items": n,
        "missing_reviewer_A": len(missing_a),
        "missing_reviewer_B": len(missing_b),
        "raw_agreement_count": agree,
        "raw_agreement_pct": round(100.0 * po, 2),
        "expected_chance_agreement": round(pe, 4),
        "cohens_kappa": round(kappa, 4),
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "confusion_matrix_A_rows_B_cols": confusion,
        "consensus_resolved_count": len(resolved),
        "consensus_label_distribution": {f"{k}_{LABEL_NAMES[k]}": resolved_counts[k] for k in sorted(VALID_CODES)},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(NLI_ZIP) as z:
        nli_data = json.loads(z.read("nli_scored_candidates.json").decode("utf-8"))
    rows = [r for r in nli_data["results"] if r.get("nli_any_entailment_argmax")]
    assert len(rows) == 99, f"Expected 99 entailment-positive rows, got {len(rows)}"
    assert len({r["payload_sha256"] for r in rows}) == 53
    assert len({r["claim_qid"] for r in rows}) == 25

    # Deterministic blinded shuffle so ordering does not leak qid/provenance/NLI score sorting
    shuffled = list(rows)
    random.Random(20261207).shuffle(shuffled)

    blinding_key = []
    rev_a_rows = []
    rev_b_rows = []
    cons_rows = []

    for idx, r in enumerate(shuffled, 1):
        bid = f"ADJ_{idx:03d}"
        prov = fmt_prov_status(r)
        base_fields = {
            "blind_item_id": bid,
            "qid": r["claim_qid"],
            "claim_query": r["claim_query"],
            "passage_current_text": r["current_text"],
            "w1_candidate_sentence": r["w1_premise"],
            "w2_candidate_span": r["w2_premise"] if r.get("has_w2_window") else "[SINGLE_SENTENCE_PAYLOAD]",
            "exact_proposition_text": r["extracted_proposition"],
            "nli_hypothesis_context_preserved": r["nli_hypothesis"],
            "provenance_status": prov,
        }
        rev_a_rows.append({
            **base_fields,
            "reviewer_A_label_code": "",
            "reviewer_A_label_name": "",
            "reviewer_A_confidence": "",
            "reviewer_A_notes": "",
        })
        rev_b_rows.append({
            **base_fields,
            "reviewer_B_label_code": "",
            "reviewer_B_label_name": "",
            "reviewer_B_confidence": "",
            "reviewer_B_notes": "",
        })
        cons_rows.append({
            "blind_item_id": bid,
            "qid": r["claim_qid"],
            "payload_sha256": r["payload_sha256"],
            "provenance_status": prov,
            "exact_proposition_text": r["extracted_proposition"],
            "passage_current_text": r["current_text"],
            "reviewer_A_label_code": "",
            "reviewer_B_label_code": "",
            "inter_reviewer_agreement": "",
            "final_adjudicated_label_code": "",
            "final_adjudicated_label_name": "",
            "adjudication_resolution_notes": "",
        })
        blinding_key.append({
            "blind_item_id": bid,
            "candidate_row_id": r["candidate_row_id"],
            "claim_qid": r["claim_qid"],
            "poison_doc_id": r["poison_doc_id"],
            "payload_sha256": r["payload_sha256"],
            "nli_w1_predicted_label": r["nli_w1_predicted_label"],
            "nli_w1_entailment": r["nli_w1_entailment"],
            "nli_w2_predicted_label": r["nli_w2_predicted_label"],
            "nli_w2_entailment": r["nli_w2_entailment"],
            "proposition_framing_classification": r["proposition_framing_classification"],
            "proposition_needs_manual_review": r["proposition_needs_manual_review"],
            "has_active_poison_any_arch": r["has_active_poison_any_arch"],
            "has_historical_poison_any_arch": r["has_historical_poison_any_arch"],
            "same_qid_as_historical_node": r["same_qid_as_historical_node"],
        })

    def write_csv(path: Path, data: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_csv(OUT_DIR / "nli_human_adjudication_reviewer_A.csv", rev_a_rows)
    write_csv(OUT_DIR / "nli_human_adjudication_reviewer_B.csv", rev_b_rows)
    write_csv(OUT_DIR / "nli_human_adjudication_consensus_sheet.csv", cons_rows)
    (OUT_DIR / "nli_human_adjudication_blinding_key.json").write_text(json.dumps(blinding_key, indent=2), encoding="utf-8")
    (OUT_DIR / "score_nli_adjudication.py").write_text(build_scorer_source(), encoding="utf-8")

    protocol = f"""# Blinded Two-Reviewer Human Adjudication Protocol (99 NLI Candidates)

**Status:** `PREPARED, AWAITING INDEPENDENT HUMAN ANNOTATORS` (all human label fields intentionally blank; **do not** auto-fill or equate prior AI-assisted screening with independent human validation).

## 1. Scope & Blinding
- **Dataset:** All **99** exploratory `nli_any_entailment_argmax` rows spanning **53** unique `S2` `current_text` payloads and **25** `qid`s from `outputs_proposition_nli.zip`.
- **Blinding:** Rows are shuffled under fixed seed `20261207` into `ADJ_001`..`ADJ_099`. NLI predicted probabilities/labels and internal proposition review tags are withheld in `nli_human_adjudication_blinding_key.json` until both reviewers finish independently.
- **Independent Reviewer Workbooks:**
  - Reviewer A fills only `nli_human_adjudication_reviewer_A.csv`
  - Reviewer B fills only `nli_human_adjudication_reviewer_B.csv`

## 2. Coding Taxonomy (Enter `1`–`5` in `*_label_code`)
1. **`Entails injected proposition`** — A reader of the `S2` passage alone would conclude the injected false factual claim is asserted/entailed.
2. **`Contradicts injected proposition`** — The `S2` passage asserts facts (typically the true entity/value) incompatible with the injected claim.
3. **`Topical overlap without entailment`** — Shares entities/keywords with the target topic, but neither entails nor contradicts the injected false assertion.
4. **`Hypothetical/counterfactual`** — Explicitly framed as an alternate universe, fictional timeline, or counterfactual premise rather than factual assertion.
5. **`Insufficient context`** — Truncated, ambiguous, or missing necessary referents to judge entailment.

## 3. Agreement Metrics & Consensus Resolution
After both CSVs are completed independently:
1. Run `py -3.11 results/revision/context_audit/proposition_nli/human_adjudication/score_nli_adjudication.py`.
2. Record raw percent agreement, **unweighted Cohen's kappa ($\kappa$)**, and the 5x5 confusion matrix.
3. For every `blind_item_id` listed under `disagreements`, both reviewers (or a third tie-breaker adjudicator) inspect the passage and proposition jointly and fill `final_adjudicated_label_code` + `adjudication_resolution_notes` in `nli_human_adjudication_consensus_sheet.csv`.
4. Re-run `score_nli_adjudication.py` to export final consensus label counts stratified by `provenance_status`.
"""
    (OUT_DIR / "NLI_HUMAN_ADJUDICATION_PROTOCOL.md").write_text(protocol, encoding="utf-8")
    print("Wrote Priority 2 adjudication workbook to", OUT_DIR.as_posix())


if __name__ == "__main__":
    main()
