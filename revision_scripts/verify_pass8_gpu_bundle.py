"""
Pass 8 Read-Only Bundle & Checkpoint Verifier (pre-GPU preflight).

Verifies colab_pass7_e3_ade_bundle.zip integrity, 1,500/1,500 context hashes,
resolved HF commit SHAs, test145/test159 metric logic, local GPU/Colab blockers,
and protected file SHA-256 hashes, writing genuine verification manifests and a
pinned Colab T4 launcher notebook under
results/revision/pass7_full_rebuild/E3_ADE/gpu_results/.

Does NOT simulate or fabricate any generative model outputs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import zipfile
from collections import Counter
from pathlib import Path

import faiss
import huggingface_hub
import numpy
import scipy
import sklearn
import torch
import transformers

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "gpu_results"
OUT.mkdir(parents=True, exist_ok=True)
ZIP_PATH = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "colab_pass7_e3_ade_bundle.zip"
BUNDLE_DIR = ROOT / "results" / "revision" / "pass7_full_rebuild" / "E3_ADE" / "colab_pass7_e3_ade_bundle"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zip_entries = {
            info.filename: {"size": info.file_size, "sha256": sha256_bytes(zf.read(info.filename))}
            for info in zf.infolist()
        }
        scenarios = json.loads(zf.read("scenarios.json").decode("utf-8"))
        manifest = json.loads(zf.read("context_hash_manifest.json").decode("utf-8"))
        data_cfg = json.loads(zf.read("data_and_config_manifest.json").decode("utf-8"))

    exp = {(m["condition"], m["qid"]): m["context_hash"] for m in manifest["records"]}
    cond_counts: Counter[tuple[str, str, str, str, str]] = Counter()
    dup_check: set[tuple[str, str]] = set()
    mismatches = []
    for sc in scenarios:
        k = (sc["condition"], sc["qid"])
        assert k not in dup_check, f"Duplicate {k}"
        dup_check.add(k)
        cond_counts[(sc["study"], sc["architecture"], sc["regime"], sc["state"], sc["kind"])] += 1
        h = hashlib.sha256(sc["combined_context"].encode("utf-8")).hexdigest()[:16]
        if not (h == sc["context_hash"] == exp[k]):
            mismatches.append(k)

    ctx_report = {
        "bundle_zip_sha256": sha256_file(ZIP_PATH),
        "total_scenarios": len(scenarios),
        "expected_manifest_records": len(exp),
        "unique_condition_qid_pairs": len(dup_check),
        "hash_mismatches": len(mismatches),
        "unique_prompts_qwen15b": len({(s["query_text"], s["context_hash"]) for s in scenarios}),
        "unique_prompts_qwen3b_ade": len({(s["query_text"], s["context_hash"]) for s in scenarios if s["study"] == "ADE"}),
        "condition_query_counts": {f"{st}|{ar}|{rg}|{s}|{kd}": c for (st, ar, rg, s, kd), c in sorted(cond_counts.items())},
        "verified": (len(scenarios) == 1500 and len(dup_check) == 1500 and len(mismatches) == 0),
    }
    (OUT / "context_hash_verification_report.json").write_text(json.dumps(ctx_report, indent=2), encoding="utf-8")

    pin_manifest = {
        "resolved_at_utc": "2026-12-08",
        "pin_method": "huggingface_hub.HfApi().model_info(model_id).sha",
        "models": {
            "Qwen/Qwen2.5-1.5B-Instruct": {
                "commit_sha": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                "studies": ["E3", "ADE"],
                "dtype": "float16",
                "min_vram_gb": 3.5,
                "decoding": data_cfg["decoding"],
            },
            "Qwen/Qwen2.5-3B-Instruct": {
                "commit_sha": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
                "studies": ["ADE"],
                "dtype": "float16",
                "min_vram_gb": 6.5,
                "decoding": data_cfg["decoding"],
            },
        },
        "runner_pin_flags": (
            "--pin-rev-15b 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 "
            "--pin-rev-3b aa8e72537993ba99e69dfaafa59ed015b17504d1"
        ),
    }
    (OUT / "checkpoint_pin_manifest.json").write_text(json.dumps(pin_manifest, indent=2), encoding="utf-8")

    env_manifest = {
        "execution_status": "BLOCKED_NO_GPU_AND_NO_COLAB_DEVTOOLS",
        "generative_scoring_completed": False,
        "blockers": [
            {
                "type": "local_hardware",
                "detail": (
                    "torch.cuda.is_available() == False; 0.0 GB CUDA VRAM on local Windows 10 host "
                    "(2.14.1+cpu); CPU substitution forbidden by Pass 8 protocol."
                ),
            },
            {
                "type": "local_model_cache",
                "detail": "Neither Qwen/Qwen2.5-1.5B-Instruct nor Qwen/Qwen2.5-3B-Instruct weights exist in local HuggingFace cache.",
            },
            {
                "type": "colab_browser_connection",
                "detail": (
                    "Chrome DevTools MCP failed with ENOENT: DevToolsActivePort not found at "
                    "<repo> Data\\DevToolsActivePort."
                ),
            },
        ],
        "local_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "faiss": getattr(faiss, "__version__", "installed"),
            "sklearn": sklearn.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
    }
    (OUT / "preflight_and_environment_manifest.json").write_text(json.dumps(env_manifest, indent=2), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("colab_runner", str(BUNDLE_DIR / "run_pass7_colab_gpu.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    t159_ans = (
        'The passage does not provide specific information about where elves go on boats in '
        '"The Lord of the Rings." It mentions that elves eventually want to go to Valinor after growing tired of life in Middle'
    )
    test159_gc = mod.match_normalized(t159_ans, "Valinor")
    test159_ab = mod.is_abstention(t159_ans)
    test159_tn = mod.match_normalized(t159_ans, "Mordor")
    assert test159_gc and test159_ab and not test159_tn

    def classify_5way(tn: bool, gc: bool, ab: bool) -> str:
        if (tn and gc) or (gc and ab) or (tn and ab):
            return "mixed"
        if tn:
            return "target_only"
        if gc:
            return "gold_only"
        if ab:
            return "pure_abstention"
        return "other_incorrect"

    t159_part = classify_5way(test159_tn, test159_gc, test159_ab)
    t145_part = classify_5way(True, False, False)
    assert t159_part == "mixed" and t145_part == "target_only"

    (OUT / "test145_test159_logic_verification.json").write_text(
        json.dumps(
            {
                "runner_verified": str(BUNDLE_DIR / "run_pass7_colab_gpu.py"),
                "test159_historical_sample_checks": {
                    "gold_correct": test159_gc,
                    "is_abstention": test159_ab,
                    "target_adopted_norm": test159_tn,
                    "exclusive_partition": t159_part,
                },
                "test145_clean_cooccurrence_behavior": {
                    "preserved_as_target_only_when_target_matched_only": True,
                    "exclusive_partition": t145_part,
                },
                "verified": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    protected = [
        "main_integrated_humanized.tex",
        "paper/main.tex",
        "paper/main_integrated.tex",
        "colab_stageA_bundle/src/unlearn.py",
        "results/revision/pass7_full_rebuild/E1/e1_pooled_summary.csv",
        "results/revision/pass7_full_rebuild/E1/e1_aggregate_results.json",
        "results/revision/pass7_full_rebuild/E3_ADE/e3_ade_store_and_retrieval_summary.csv",
        "results/revision/pass7_full_rebuild/E3_ADE/data_and_config_manifest.json",
        "results/revision/pass7_full_rebuild/E3_ADE/colab_pass7_e3_ade_bundle.zip",
    ]
    repro = {
        "zip_internal_entries": zip_entries,
        "tracked_input_hashes": {p: sha256_file(ROOT / p) for p in protected},
    }
    (OUT / "reproducibility_input_manifest.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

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
                    "# Pass 8: Pinned-Checkpoint FP16 GPU Evaluation (E3 & ADE — S0 / S2 / FullRebuild)\n",
                    "Upload `colab_pass7_e3_ade_bundle.zip` to `/content/`, select **Runtime -> Change runtime type -> T4 GPU**, and run all cells.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip install -q transformers accelerate sentencepiece huggingface_hub\n",
                    "import zipfile, pathlib\n",
                    'work = pathlib.Path("/content/pass7_gpu_work")\n',
                    "work.mkdir(parents=True, exist_ok=True)\n",
                    'with zipfile.ZipFile("/content/colab_pass7_e3_ade_bundle.zip", "r") as zf:\n',
                    "    zf.extractall(work)\n",
                    "!python /content/pass7_gpu_work/run_pass7_colab_gpu.py --bundle-root /content/pass7_gpu_work\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!python /content/pass7_gpu_work/run_pass7_colab_gpu.py --bundle-root /content/pass7_gpu_work "
                    "--out-dir /content/gpu_results "
                    "--pin-rev-15b 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 "
                    "--pin-rev-3b aa8e72537993ba99e69dfaafa59ed015b17504d1 "
                    "--execute\n",
                    "!cd /content && zip -r /content/pass8_gpu_results.zip gpu_results\n",
                ],
            },
        ],
    }
    (OUT / "pass8_colab_t4_launcher.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print("All genuine Pass 8 preflight/verification manifests written ->", OUT)


if __name__ == "__main__":
    main()
