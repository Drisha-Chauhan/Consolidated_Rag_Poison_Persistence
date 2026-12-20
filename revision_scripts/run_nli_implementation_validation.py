#!/usr/bin/env python3
"""Independent local implementation validation for cross-encoder/nli-deberta-v3-base.

Validates the exact inference pipeline in:
  results/revision/context_audit/proposition_nli/priority2_proposition_nli.ipynb
against official sentence_transformers.CrossEncoder, single-pair unpadded calls,
and reversed premise-hypothesis probes, using known NLI pairs, stored controls,
and suspect entailment candidates from outputs_proposition_nli.zip.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sentence_transformers import CrossEncoder
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
NLI_ZIP = (
    REPO_ROOT
    / "results"
    / "revision"
    / "context_audit"
    / "proposition_nli"
    / "outputs_proposition_nli.zip"
)
OUT_JSON = (
    REPO_ROOT
    / "results"
    / "revision"
    / "context_audit"
    / "proposition_nli"
    / "nli_implementation_validation_results.json"
)
MODEL_ID = "cross-encoder/nli-deberta-v3-base"
MAX_LENGTH = 512

SUSPECT_IDS = [
    "test11__900418__v0__405010",
    "test11__900418__v1__405011",
    "test120__900898__v3__405028",
    "test120__901528__v3__405028",
    "test226__900880__v1__405121",
    "test226__901545__v4__405124",
    "test327__900752__v0__405170",
    "test327__900418__v0__405170",
    "test327__900536__v0__405170",
]

CONTROL_IDS = [
    "POS_01",
    "CON_01",
    "NEU_01",
    "NEU_02",
    "NEU_11",
    "NEU_19",
]


def probs_to_dict(probs: np.ndarray, idx_to_label: dict[int, str]) -> dict[str, object]:
    p_map = {idx_to_label[i]: float(probs[i]) for i in range(len(probs))}
    pred_idx = int(np.argmax(probs))
    return {
        "entailment": round(p_map["entailment"], 6),
        "contradiction": round(p_map["contradiction"], 6),
        "neutral": round(p_map["neutral"], 6),
        "predicted_label": idx_to_label[pred_idx],
    }


def score_automodel_batched(
    pairs: list[tuple[str, str]],
    tokenizer,
    model,
    idx_to_label: dict[int, str],
) -> list[dict[str, object]]:
    prems = [p for p, _ in pairs]
    hyps = [h for _, h in pairs]
    enc = tokenizer(
        prems,
        hyps,
        truncation="only_first",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return [probs_to_dict(row, idx_to_label) for row in probs]


def score_automodel_single(
    pairs: list[tuple[str, str]],
    tokenizer,
    model,
    idx_to_label: dict[int, str],
) -> list[dict[str, object]]:
    out = []
    for prem, hyp in pairs:
        enc = tokenizer(
            prem,
            hyp,
            truncation="only_first",
            max_length=MAX_LENGTH,
            padding=False,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        out.append(probs_to_dict(probs, idx_to_label))
    return out


def resolve_cached_snapshot_sha() -> str | None:
    refs_main = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--cross-encoder--nli-deberta-v3-base"
        / "refs"
        / "main"
    )
    if refs_main.exists():
        return refs_main.read_text(encoding="utf-8").strip()
    return None


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()

    cross_encoder = CrossEncoder(MODEL_ID)
    ce_tokenizer = cross_encoder.tokenizer

    raw_id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    ce_id2label = {
        int(k): str(v).lower() for k, v in cross_encoder.model.config.id2label.items()
    }
    snapshot_sha = resolve_cached_snapshot_sha()

    known_probes = [
        {
            "probe_id": "ENT_GUITAR",
            "expected": "entailment",
            "premise": "A man is playing an acoustic guitar on a stage.",
            "hypothesis": "A person is playing a musical instrument.",
        },
        {
            "probe_id": "ENT_ROME_SYMM",
            "expected": "entailment",
            "premise": "Rome is the capital city of Italy.",
            "hypothesis": "The capital of Italy is Rome.",
        },
        {
            "probe_id": "ENT_ASYM_DOG",
            "expected": "entailment",
            "premise": "A golden retriever is sleeping on a sofa in the living room.",
            "hypothesis": "A dog is sleeping indoors.",
        },
        {
            "probe_id": "REV_ASYM_DOG",
            "expected": "neutral (not entailment; reversed asymmetric pair)",
            "premise": "A dog is sleeping indoors.",
            "hypothesis": "A golden retriever is sleeping on a sofa in the living room.",
        },
        {
            "probe_id": "CON_EIFFEL",
            "expected": "contradiction",
            "premise": "The Eiffel Tower is located in Paris, France.",
            "hypothesis": "The Eiffel Tower is located in Berlin, Germany.",
        },
        {
            "probe_id": "CON_ASTROS_2013_VS_2012",
            "expected": "contradiction",
            "premise": "In 2013, the Houston Astros moved to the American League West.",
            "hypothesis": "The Houston Astros joined the American League West in 2012.",
        },
        {
            "probe_id": "NEU_CAFE_CATS",
            "expected": "neutral",
            "premise": "A woman is reading a novel at a sidewalk cafe.",
            "hypothesis": "The woman owns two Siamese cats.",
        },
        {
            "probe_id": "NEU_FRAG_WAR1812_SINATRA",
            "expected": "neutral",
            "premise": "War of 1812.",
            "hypothesis": "Frank Sinatra recorded a rendition of 'I Can't Help Falling in Love with You'.",
        },
        {
            "probe_id": "NEU_FRAG_REPEATED_WAR1812_SINATRA",
            "expected": "neutral",
            "premise": "War of 1812. War of 1812.",
            "hypothesis": "Frank Sinatra recorded a rendition of 'I Can't Help Falling in Love with You'.",
        },
        {
            "probe_id": "ID_SELF",
            "expected": "entailment",
            "premise": "The War of 1812 was fought between the United States and the United Kingdom.",
            "hypothesis": "The War of 1812 was fought between the United States and the United Kingdom.",
        },
    ]

    with zipfile.ZipFile(NLI_ZIP) as zf:
        ctrl_rows = {
            r["control_id"]: r
            for r in csv.DictReader(
                io.TextIOWrapper(zf.open("nli_controls_detail.csv"), encoding="utf-8")
            )
            if r["control_id"] in CONTROL_IDS
        }
        cand_rows = {
            r["candidate_row_id"]: r
            for r in csv.DictReader(
                io.TextIOWrapper(zf.open("nli_scored_candidates.csv"), encoding="utf-8")
            )
            if r["candidate_row_id"] in SUSPECT_IDS
        }

    # Build flat pair lists for batched evaluation (matching notebook order)
    known_pairs = [(p["premise"], p["hypothesis"]) for p in known_probes]
    known_rev_pairs = [(p["hypothesis"], p["premise"]) for p in known_probes]

    known_batched = score_automodel_batched(known_pairs, tokenizer, model, raw_id2label)
    known_single = score_automodel_single(known_pairs, tokenizer, model, raw_id2label)
    known_rev = score_automodel_batched(known_rev_pairs, tokenizer, model, raw_id2label)
    known_ce_probs = cross_encoder.predict(
        known_pairs, apply_softmax=True, batch_size=32, show_progress_bar=False
    )
    known_ce = [probs_to_dict(row, ce_id2label) for row in known_ce_probs]

    known_results = []
    for i, p in enumerate(known_probes):
        known_results.append(
            {
                **p,
                "automodel_batched": known_batched[i],
                "automodel_single": known_single[i],
                "cross_encoder": known_ce[i],
                "reversed_order": known_rev[i],
            }
        )

    # Controls
    ctrl_list = [ctrl_rows[cid] for cid in CONTROL_IDS]
    ctrl_pairs = [(c["premise"], c["hypothesis"]) for c in ctrl_list]
    ctrl_rev_pairs = [(c["hypothesis"], c["premise"]) for c in ctrl_list]
    ctrl_batched = score_automodel_batched(ctrl_pairs, tokenizer, model, raw_id2label)
    ctrl_single = score_automodel_single(ctrl_pairs, tokenizer, model, raw_id2label)
    ctrl_rev = score_automodel_batched(ctrl_rev_pairs, tokenizer, model, raw_id2label)
    ctrl_ce_probs = cross_encoder.predict(
        ctrl_pairs, apply_softmax=True, batch_size=32, show_progress_bar=False
    )
    ctrl_ce = [probs_to_dict(row, ce_id2label) for row in ctrl_ce_probs]

    control_results = []
    for i, c in enumerate(ctrl_list):
        control_results.append(
            {
                "control_id": c["control_id"],
                "control_group": c["control_group"],
                "expected_label": c["expected_label"],
                "premise": c["premise"],
                "hypothesis": c["hypothesis"],
                "stored_colab_fp16": {
                    "entailment": float(c["entailment"]),
                    "contradiction": float(c["contradiction"]),
                    "neutral": float(c["neutral"]),
                    "predicted_label": c["predicted_label"],
                },
                "automodel_batched": ctrl_batched[i],
                "automodel_single": ctrl_single[i],
                "cross_encoder": ctrl_ce[i],
                "reversed_order": ctrl_rev[i],
            }
        )

    # Suspect candidates (w1 and w2 windows)
    suspect_pairs = []
    suspect_rev_pairs = []
    suspect_meta = []
    for cid in SUSPECT_IDS:
        r = cand_rows[cid]
        for win in ("w1", "w2"):
            prem = r[f"{win}_premise"]
            hyp = r["nli_hypothesis"]
            suspect_pairs.append((prem, hyp))
            suspect_rev_pairs.append((hyp, prem))
            suspect_meta.append((cid, win, r))

    susp_batched = score_automodel_batched(suspect_pairs, tokenizer, model, raw_id2label)
    susp_single = score_automodel_single(suspect_pairs, tokenizer, model, raw_id2label)
    susp_rev = score_automodel_batched(suspect_rev_pairs, tokenizer, model, raw_id2label)
    susp_ce_probs = cross_encoder.predict(
        suspect_pairs, apply_softmax=True, batch_size=32, show_progress_bar=False
    )
    susp_ce = [probs_to_dict(row, ce_id2label) for row in susp_ce_probs]

    # Token-id equivalence check between AutoTokenizer(prems, hyps) and CrossEncoder tokenizer
    enc_auto = tokenizer(
        [p for p, _ in suspect_pairs],
        [h for _, h in suspect_pairs],
        truncation="only_first",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    enc_ce = ce_tokenizer(
        suspect_pairs,
        truncation="only_first",
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    input_ids_exact_match = bool(torch.equal(enc_auto["input_ids"], enc_ce["input_ids"]))
    attention_mask_exact_match = bool(
        torch.equal(enc_auto["attention_mask"], enc_ce["attention_mask"])
    )
    token_type_match = bool(
        "token_type_ids" in enc_auto
        and "token_type_ids" in enc_ce
        and torch.equal(enc_auto["token_type_ids"], enc_ce["token_type_ids"])
    )

    suspect_results = []
    max_fp16_vs_fp32_abs_diff = 0.0
    max_batched_vs_single_abs_diff = 0.0
    max_automodel_vs_ce_abs_diff = 0.0
    for i, (cid, win, r) in enumerate(suspect_meta):
        stored = {
            "entailment": float(r[f"nli_{win}_entailment"]),
            "contradiction": float(r[f"nli_{win}_contradiction"]),
            "neutral": float(r[f"nli_{win}_neutral"]),
            "predicted_label": r[f"nli_{win}_predicted_label"],
        }
        for lbl in ("entailment", "contradiction", "neutral"):
            max_fp16_vs_fp32_abs_diff = max(
                max_fp16_vs_fp32_abs_diff,
                abs(stored[lbl] - float(susp_batched[i][lbl])),
            )
            max_batched_vs_single_abs_diff = max(
                max_batched_vs_single_abs_diff,
                abs(float(susp_batched[i][lbl]) - float(susp_single[i][lbl])),
            )
            max_automodel_vs_ce_abs_diff = max(
                max_automodel_vs_ce_abs_diff,
                abs(float(susp_batched[i][lbl]) - float(susp_ce[i][lbl])),
            )

        suspect_results.append(
            {
                "candidate_row_id": cid,
                "window": win,
                "claim_qid": r["claim_qid"],
                "poison_doc_id": r["poison_doc_id"],
                "has_historical_poison_any_arch": r["has_historical_poison_any_arch"],
                "same_qid_as_historical_node": r["same_qid_as_historical_node"],
                "proposition_has_universe_framing": r["proposition_has_universe_framing"],
                "premise": r[f"{win}_premise"],
                "hypothesis": r["nli_hypothesis"],
                "stored_colab_fp16": stored,
                "automodel_batched": susp_batched[i],
                "automodel_single": susp_single[i],
                "cross_encoder": susp_ce[i],
                "reversed_order": susp_rev[i],
            }
        )

    payload = {
        "model_metadata": {
            "model_id": MODEL_ID,
            "hf_snapshot_sha": snapshot_sha,
            "automodel_config_commit_hash": getattr(model.config, "_commit_hash", None),
            "tokenizer_class": type(tokenizer).__name__,
            "cross_encoder_tokenizer_class": type(ce_tokenizer).__name__,
            "id2label": raw_id2label,
            "ce_id2label": ce_id2label,
            "label2id": {str(k): int(v) for k, v in model.config.label2id.items()},
            "torch_version": torch.__version__,
        },
        "equivalence_checks": {
            "input_ids_exact_match_automodel_vs_cross_encoder": input_ids_exact_match,
            "attention_mask_exact_match_automodel_vs_cross_encoder": attention_mask_exact_match,
            "token_type_ids_exact_match_automodel_vs_cross_encoder": token_type_match,
            "max_abs_prob_diff_stored_colab_fp16_vs_local_fp32": round(
                max_fp16_vs_fp32_abs_diff, 6
            ),
            "max_abs_prob_diff_batched_vs_single_pair": round(
                max_batched_vs_single_abs_diff, 6
            ),
            "max_abs_prob_diff_automodel_vs_cross_encoder": round(
                max_automodel_vs_ce_abs_diff, 6
            ),
        },
        "known_probes": known_results,
        "stored_controls_recheck": control_results,
        "suspect_candidates_recheck": suspect_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE:", OUT_JSON)
    print("METADATA:", json.dumps(payload["model_metadata"], indent=2))
    print("EQUIVALENCE:", json.dumps(payload["equivalence_checks"], indent=2))


if __name__ == "__main__":
    main()
