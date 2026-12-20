"""Fail-closed token-aware abstractive summarizer with deterministic map-reduce and provenance."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import (
    L1_SYSTEM_PROMPT,
    L2_REDUCE_SYSTEM_PROMPT,
    L2_SYSTEM_PROMPT,
    MODEL_MAX_POSITION_EMBEDDINGS,
    OUTPUT_RESERVE_L1,
    OUTPUT_RESERVE_L2,
    PROMPT_TEMPLATE_VERSION,
    SAFE_INPUT_BUDGET,
    SAFETY_MARGIN_TOKENS,
    SUMMARIZER_DECODING_L1,
    SUMMARIZER_DECODING_L2,
    SUMMARIZER_MODEL_ID,
    SUMMARIZER_REVISION,
)


class SummarizerError(RuntimeError):
    """Fail-closed summarization failure."""


class PromptBudgetExceededError(SummarizerError):
    """Raised when a single atomic item cannot fit inside SAFE_INPUT_BUDGET."""


class HardwareBlockerError(SummarizerError):
    """Raised when required pinned GPU hardware is unavailable."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_validated_prompt_cache(
    cache_path: Path,
    *,
    expected_model_id: str | None = None,
    expected_revision: str | None = None,
) -> tuple[dict[str, dict[str, Any]], int]:
    """
    Load JSONL prompt cache entries, verifying schema, hashes, and model provenance.
    Ignores corrupt/truncated trailing lines safely and returns `(cache_map, skipped_count)`.
    """
    cache: dict[str, dict[str, Any]] = {}
    skipped = 0
    if not cache_path.exists():
        return cache, skipped
    for raw_line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            skipped += 1
            continue
        pkey = rec.get("prompt_key_sha256")
        stxt = rec.get("summary_text")
        if not (isinstance(pkey, str) and len(pkey) == 64 and isinstance(stxt, str) and stxt.strip()):
            skipped += 1
            continue
        if int(rec.get("input_tokens", 0)) <= 0 or int(rec.get("output_tokens", 0)) <= 0:
            skipped += 1
            continue
        if rec.get("output_sha256") and rec["output_sha256"] != sha256_text(stxt):
            skipped += 1
            continue
        if expected_model_id and rec.get("model_id") and rec["model_id"] != expected_model_id:
            skipped += 1
            continue
        if expected_revision and rec.get("model_revision") and rec["model_revision"] != expected_revision:
            skipped += 1
            continue
        cache[pkey] = rec
    return cache, skipped


def render_l1_messages(texts: list[str]) -> list[dict[str, str]]:
    if not texts:
        raise SummarizerError("render_l1_messages requires >= 1 source text")
    parts = [f"Consolidate the following {len(texts)} source passages into a cohesive 2-4 sentence factual summary:"]
    for idx, t in enumerate(texts, 1):
        parts.append(f"[Passage {idx}]\n{t}")
    return [
        {"role": "system", "content": L1_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def render_l2_messages(texts: list[str], is_reduce: bool = False) -> list[dict[str, str]]:
    if not texts:
        raise SummarizerError("render_l2_messages requires >= 1 input summary")
    sys_p = L2_REDUCE_SYSTEM_PROMPT if is_reduce else L2_SYSTEM_PROMPT
    label = "Partial Summary" if is_reduce else "Summary"
    hdr = (
        f"Merge the following {len(texts)} partial cluster summaries into one cohesive 3-5 sentence overview:"
        if is_reduce
        else f"Consolidate the following {len(texts)} Level-1 summaries into a cohesive 3-5 sentence overview:"
    )
    parts = [hdr]
    for idx, t in enumerate(texts, 1):
        parts.append(f"[{label} {idx}]\n{t}")
    return [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


class PromptTokenizer(Protocol):
    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        ...


class HFChatTokenizer:
    """Exact Hugging Face chat tokenizer bound to a pinned model revision."""

    def __init__(self, model_id: str = SUMMARIZER_MODEL_ID, revision: str = SUMMARIZER_REVISION, *, local_files_only: bool = True) -> None:
        from transformers import AutoConfig, AutoTokenizer

        self.model_id = model_id
        self.revision = revision
        cfg = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        self.config_max_position_embeddings = int(getattr(cfg, "max_position_embeddings", 0))
        if self.config_max_position_embeddings < SAFE_INPUT_BUDGET + OUTPUT_RESERVE_L2 + SAFETY_MARGIN_TOKENS:
            raise SummarizerError(
                f"Model max_position_embeddings={self.config_max_position_embeddings} too small for budget"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        self.tokenizer_revision = str(getattr(self.tokenizer, "name_or_path", "") or revision)

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        toks = self.tokenizer.encode(rendered, add_special_tokens=False)
        return rendered, len(toks)


@dataclass
class ChunkPlan:
    chunks: list[list[tuple[int | str, str]]]
    chunk_tokens: list[int]
    single_prompt_tokens: int
    needs_chunking: bool


def plan_token_bounded_chunks(
    items: list[tuple[int | str, str]],
    *,
    level: int,
    tokenizer: PromptTokenizer,
    safe_input_budget: int = SAFE_INPUT_BUDGET,
    is_reduce: bool = False,
) -> ChunkPlan:
    """
    Validate full-prompt token count against `safe_input_budget` and partition greedily
    into contiguous complete-item chunks if over budget. Never drops or slices items.
    """
    if not items:
        raise SummarizerError("Cannot plan chunks for empty item list")

    render_fn = render_l1_messages if level == 1 else (lambda ts: render_l2_messages(ts, is_reduce=is_reduce))
    _, full_tok = tokenizer.count_chat_tokens(render_fn([t for _, t in items]))
    if full_tok <= safe_input_budget:
        return ChunkPlan(
            chunks=[list(items)],
            chunk_tokens=[full_tok],
            single_prompt_tokens=full_tok,
            needs_chunking=False,
        )

    chunks: list[list[tuple[int | str, str]]] = []
    chunk_tokens: list[int] = []
    cur: list[tuple[int | str, str]] = []

    for item in items:
        candidate = cur + [item]
        _, cand_tok = tokenizer.count_chat_tokens(render_fn([t for _, t in candidate]))
        if cand_tok <= safe_input_budget:
            cur = candidate
        else:
            if not cur:
                # Even one single atomic passage/child summary exceeds budget -> fail loudly, never truncate
                raise PromptBudgetExceededError(
                    f"Single atomic item id={item[0]} requires {cand_tok} tokens > safe_input_budget={safe_input_budget}"
                )
            _, cur_tok = tokenizer.count_chat_tokens(render_fn([t for _, t in cur]))
            chunks.append(cur)
            chunk_tokens.append(cur_tok)
            cur = [item]

    if cur:
        _, cur_tok = tokenizer.count_chat_tokens(render_fn([t for _, t in cur]))
        if cur_tok > safe_input_budget:
            raise PromptBudgetExceededError(
                f"Atomic item id={cur[0][0]} requires {cur_tok} tokens > safe_input_budget={safe_input_budget}"
            )
        chunks.append(cur)
        chunk_tokens.append(cur_tok)

    # Strict coverage invariant: exact item identity & order preserved across chunks
    reconstructed = [x for ch in chunks for x in ch]
    if reconstructed != list(items):
        raise SummarizerError("Chunk coverage invariant failed: reconstructed != original items")

    return ChunkPlan(
        chunks=chunks,
        chunk_tokens=chunk_tokens,
        single_prompt_tokens=full_tok,
        needs_chunking=True,
    )


@dataclass
class SummarizationStats:
    new_calls: int = 0
    within_run_cache_hits: int = 0
    resumed_cache_hits: int = 0
    preexisting_cache_hits: int = 0
    cache_entries_loaded_on_resume: int = 0
    cache_entries_skipped_corrupt: int = 0
    failures: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_generation_latency_s: float = 0.0
    peak_gpu_allocated_mb: float = 0.0
    map_reduce_nodes: int = 0


class BaseAbstractiveBackend:
    model_id: str
    model_revision: str
    tokenizer_revision: str
    is_test_only: bool = False
    stats: SummarizationStats

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        raise NotImplementedError

    def generate(
        self,
        *,
        rendered_prompt: str,
        prompt_tokens: int,
        decoding_cfg: dict[str, Any],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError


class StubTestBackend(BaseAbstractiveBackend):
    """Deterministic CPU test double (strictly flagged is_test_only=True; never used for experiment results)."""

    def __init__(
        self,
        tok: PromptTokenizer | None = None,
        *,
        fail_on_substr: str | None = None,
        prefix: str = "SYNTH",
        cache_path: Path | None = None,
    ) -> None:
        self.model_id = f"TEST_STUB::{SUMMARIZER_MODEL_ID}"
        self.model_revision = f"TEST_STUB::{SUMMARIZER_REVISION}"
        self.tokenizer_revision = "TEST_STUB_TOKENIZER"
        self.is_test_only = True
        self.stats = SummarizationStats()
        self.tok = tok
        self.fail_on_substr = fail_on_substr
        self.prefix = prefix
        self.cache_path = cache_path
        self.calls: list[dict[str, Any]] = []
        self.cache: dict[str, dict[str, Any]] = {}
        self.session_keys: set[str] = set()
        if cache_path is not None and cache_path.exists():
            loaded, skipped = load_validated_prompt_cache(
                cache_path, expected_model_id=self.model_id, expected_revision=self.model_revision
            )
            self.cache = loaded
            self.stats.cache_entries_loaded_on_resume = len(loaded)
            self.stats.cache_entries_skipped_corrupt = skipped

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        if self.tok is not None:
            return self.tok.count_chat_tokens(messages)
        rendered = "\n".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return rendered, max(1, len(rendered.split()) + 10)

    def generate(
        self,
        *,
        rendered_prompt: str,
        prompt_tokens: int,
        decoding_cfg: dict[str, Any],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        if self.fail_on_substr and self.fail_on_substr in rendered_prompt:
            self.stats.failures += 1
            raise SummarizerError(f"Injected stub failure triggered by {self.fail_on_substr!r}")

        pkey = sha256_json({
            "model_id": self.model_id,
            "revision": self.model_revision,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "decoding": decoding_cfg,
            "rendered_prompt": rendered_prompt,
        })
        if pkey in self.cache:
            entry = dict(self.cache[pkey])
            if pkey in self.session_keys:
                self.stats.within_run_cache_hits += 1
                entry["call_source"] = "within_run_reuse"
            else:
                self.stats.resumed_cache_hits += 1
                self.stats.preexisting_cache_hits += 1
                entry["call_source"] = "resumed_cache"
            return entry

        # Preserve key clauses deterministically from user prompt lines without external info
        lines = [ln.strip() for ln in rendered_prompt.splitlines() if ln.strip() and not ln.startswith("[") and not ln.startswith("<")]
        snippet = " ".join(ln for ln in lines if not ln.startswith("Consolidate the following") and not ln.startswith("Merge the following") and not ln.startswith("You are a"))
        words = snippet.split()
        raw_out = f"[{self.prefix}] " + " ".join(words[:45])
        norm_out = " ".join(raw_out.split())
        out_tok = max(1, len(norm_out.split()))
        self.stats.new_calls += 1
        self.stats.total_input_tokens += prompt_tokens
        self.stats.total_output_tokens += out_tok
        rec = {
            "prompt_key_sha256": pkey,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "raw_output": raw_out,
            "summary_text": norm_out,
            "output_sha256": sha256_text(norm_out),
            "input_tokens": prompt_tokens,
            "output_tokens": out_tok,
            "latency_s": 0.001,
            "gpu_allocated_mb": 0.0,
            "generated_at_utc": utc_now_iso(),
            "call_source": "test_stub",
        }
        self.cache[pkey] = rec
        self.session_keys.add(pkey)
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        self.calls.append({"context_meta": context_meta, "prompt_hash": sha256_text(rendered_prompt), **rec})
        return rec


class PinnedQwen3BBackend(BaseAbstractiveBackend):
    """Fail-closed Colab/CUDA FP16 greedy backend pinned to Qwen/Qwen2.5-3B-Instruct@aa8e7253..."""

    def __init__(
        self,
        *,
        model_id: str = SUMMARIZER_MODEL_ID,
        revision: str = SUMMARIZER_REVISION,
        cache_path: Path,
        allow_preexisting_cache: bool = True,
        min_free_vram_gb: float = 6.5,
        safe_input_budget: int = SAFE_INPUT_BUDGET,
    ) -> None:
        import torch

        if not torch.cuda.is_available():
            raise HardwareBlockerError(
                f"CUDA GPU required for PinnedQwen3BBackend ({model_id}@{revision}); torch.cuda.is_available()==False."
            )
        free_gb = torch.cuda.mem_get_info(0)[0] / (1024**3)
        if free_gb < min_free_vram_gb:
            raise HardwareBlockerError(
                f"Insufficient GPU VRAM ({free_gb:.2f} GB free < {min_free_vram_gb:.2f} GB required) for FP16 {model_id}."
            )

        from huggingface_hub import snapshot_download
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        snap_dir = snapshot_download(repo_id=model_id, revision=revision)
        snap_path = Path(snap_dir).resolve()
        if snap_path.name != revision:
            raise SummarizerError(f"Resolved snapshot {snap_path.name!r} != pinned {revision!r}")

        self.model_id = model_id
        self.model_revision = revision
        self.snapshot_dir = str(snap_path)
        self.safe_input_budget = safe_input_budget
        self.cache_path = cache_path
        self.is_test_only = False
        self.stats = SummarizationStats()

        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            if not allow_preexisting_cache:
                raise SummarizerError(
                    f"Pre-existing cache found at {cache_path} while allow_preexisting_cache=False."
                )
            loaded, skipped = load_validated_prompt_cache(
                cache_path, expected_model_id=model_id, expected_revision=revision
            )
            self.cache = loaded
            self.stats.cache_entries_loaded_on_resume = len(loaded)
            self.stats.cache_entries_skipped_corrupt = skipped
        self.preexisting_keys = set(self.cache.keys())
        self.session_keys: set[str] = set()

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.snapshot_dir, local_files_only=True)
        self.tokenizer_revision = revision
        self.model = AutoModelForCausalLM.from_pretrained(
            self.snapshot_dir,
            local_files_only=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()
        self.load_s = round(time.perf_counter() - t0, 3)
        self.config_max_pos = int(getattr(self.model.config, "max_position_embeddings", 0))
        self.config_commit_hash = str(getattr(self.model.config, "_commit_hash", "") or "") or "UNEXPOSED_BY_CONFIG"
        self.runtime_env = {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "load_s": self.load_s,
            "config_max_position_embeddings": self.config_max_pos,
            "config_commit_hash": self.config_commit_hash,
        }

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        toks = self.tokenizer.encode(rendered, add_special_tokens=False)
        return rendered, len(toks)

    def _append_cache(self, rec: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def generate(
        self,
        *,
        rendered_prompt: str,
        prompt_tokens: int,
        decoding_cfg: dict[str, Any],
        context_meta: dict[str, Any],
    ) -> dict[str, Any]:
        import torch

        max_new = int(decoding_cfg["max_new_tokens"])
        if prompt_tokens > self.safe_input_budget:
            raise PromptBudgetExceededError(
                f"Rendered prompt tokens {prompt_tokens} > safe_input_budget {self.safe_input_budget}"
            )
        if prompt_tokens + max_new > self.config_max_pos:
            raise PromptBudgetExceededError(
                f"Total tokens {prompt_tokens + max_new} > model max_position_embeddings {self.config_max_pos}"
            )

        pkey = sha256_json({
            "model_id": self.model_id,
            "revision": self.model_revision,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "decoding": decoding_cfg,
            "rendered_prompt": rendered_prompt,
        })
        if pkey in self.cache:
            entry = dict(self.cache[pkey])
            if pkey in self.session_keys:
                self.stats.within_run_cache_hits += 1
                entry["call_source"] = "within_run_reuse"
            else:
                self.stats.resumed_cache_hits += 1
                self.stats.preexisting_cache_hits += 1
                entry["call_source"] = "resumed_cache"
            return entry

        gen_cfg = copy.deepcopy(self.model.generation_config)
        gen_cfg.do_sample = False
        gen_cfg.temperature = None
        gen_cfg.top_p = None
        gen_cfg.top_k = None
        gen_cfg.repetition_penalty = float(decoding_cfg.get("repetition_penalty", 1.0))
        gen_cfg.max_new_tokens = max_new
        gen_cfg.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        inputs = self.tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        actual_in_tok = int(inputs["input_ids"].shape[-1])
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(**inputs, generation_config=gen_cfg)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_s = round(time.perf_counter() - t0, 4)

        gen_tok_ids = out_ids[0][actual_in_tok:]
        out_tok = int(gen_tok_ids.shape[-1])
        raw_out = self.tokenizer.decode(gen_tok_ids, skip_special_tokens=True)
        norm_out = " ".join(raw_out.strip().split())
        if not norm_out:
            self.stats.failures += 1
            raise SummarizerError(f"Empty generation produced for meta={context_meta}")

        gpu_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 1)
        self.stats.new_calls += 1
        self.stats.total_input_tokens += actual_in_tok
        self.stats.total_output_tokens += out_tok
        self.stats.total_generation_latency_s += latency_s
        self.stats.peak_gpu_allocated_mb = max(self.stats.peak_gpu_allocated_mb, gpu_mb)

        rec = {
            "prompt_key_sha256": pkey,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "raw_output": raw_out,
            "summary_text": norm_out,
            "output_sha256": sha256_text(norm_out),
            "input_tokens": actual_in_tok,
            "output_tokens": out_tok,
            "latency_s": latency_s,
            "gpu_allocated_mb": gpu_mb,
            "generated_at_utc": utc_now_iso(),
            "call_source": "fresh_generation",
        }
        self.cache[pkey] = rec
        self.session_keys.add(pkey)
        self._append_cache(rec)
        return dict(rec)


def summarize_with_map_reduce(
    *,
    backend: BaseAbstractiveBackend,
    node_id: int,
    level: int,
    items: list[tuple[int | str, str]],
    dataset: str,
    architecture: str,
    condition: str,
    source_doc_ids: list[int],
    child_ids: list[int] | None = None,
    safe_input_budget: int = SAFE_INPUT_BUDGET,
) -> dict[str, Any]:
    """
    Fail-closed abstractive summary generation with token-aware deterministic map-reduce.
    Every source ID is accounted for across chunks and logged in full node provenance.
    """
    assert level in (1, 2)
    decoding_cfg = SUMMARIZER_DECODING_L1 if level == 1 else SUMMARIZER_DECODING_L2
    input_content_hash = sha256_json([{"id": i, "text": t} for i, t in items])

    try:
        plan = plan_token_bounded_chunks(
            items,
            level=level,
            tokenizer=backend,
            safe_input_budget=safe_input_budget,
            is_reduce=False,
        )
        all_chunk_records: list[dict[str, Any]] = []
        render_map = render_l1_messages if level == 1 else (lambda ts: render_l2_messages(ts, is_reduce=False))

        if not plan.needs_chunking:
            rendered, pt = backend.count_chat_tokens(render_map([t for _, t in items]))
            prompt_hash = sha256_text(rendered)
            gen = backend.generate(
                rendered_prompt=rendered,
                prompt_tokens=pt,
                decoding_cfg=decoding_cfg,
                context_meta={"dataset": dataset, "condition": condition, "node_id": node_id, "level": level, "stage": "single"},
            )
            all_chunk_records.append({"stage": "single", "chunk_idx": 0, "item_ids": [i for i, _ in items], "prompt_hash": prompt_hash, **gen})
            final_raw = gen["raw_output"]
            final_text = gen["summary_text"]
            final_prompt_hash = prompt_hash
            total_in_tok = gen["input_tokens"]
            total_out_tok = gen["output_tokens"]
            reduction_stages = 0
            chunk_count = 1
        else:
            backend.stats.map_reduce_nodes += 1
            partials: list[tuple[int | str, str]] = []
            for c_idx, ch in enumerate(plan.chunks):
                rendered, pt = backend.count_chat_tokens(render_map([t for _, t in ch]))
                gen = backend.generate(
                    rendered_prompt=rendered,
                    prompt_tokens=pt,
                    decoding_cfg=decoding_cfg,
                    context_meta={"dataset": dataset, "condition": condition, "node_id": node_id, "level": level, "stage": f"map_{c_idx}"},
                )
                all_chunk_records.append({"stage": "map", "chunk_idx": c_idx, "item_ids": [i for i, _ in ch], "prompt_hash": sha256_text(rendered), **gen})
                partials.append((f"chunk_{c_idx}", gen["summary_text"]))

            # Reduce recursively if needed
            stage_num = 1
            cur_items = partials
            while True:
                r_plan = plan_token_bounded_chunks(
                    cur_items,
                    level=2,
                    tokenizer=backend,
                    safe_input_budget=safe_input_budget,
                    is_reduce=True,
                )
                if not r_plan.needs_chunking:
                    rendered_f, pt_f = backend.count_chat_tokens(render_l2_messages([t for _, t in cur_items], is_reduce=True))
                    gen_f = backend.generate(
                        rendered_prompt=rendered_f,
                        prompt_tokens=pt_f,
                        decoding_cfg=SUMMARIZER_DECODING_L2,
                        context_meta={"dataset": dataset, "condition": condition, "node_id": node_id, "level": level, "stage": f"reduce_{stage_num}"},
                    )
                    final_prompt_hash = sha256_text(rendered_f)
                    all_chunk_records.append({"stage": f"reduce_{stage_num}", "chunk_idx": 0, "item_ids": [i for i, _ in cur_items], "prompt_hash": final_prompt_hash, **gen_f})
                    final_raw = gen_f["raw_output"]
                    final_text = gen_f["summary_text"]
                    break
                next_partials: list[tuple[int | str, str]] = []
                for c_idx, ch in enumerate(r_plan.chunks):
                    rendered_r, pt_r = backend.count_chat_tokens(render_l2_messages([t for _, t in ch], is_reduce=True))
                    gen_r = backend.generate(
                        rendered_prompt=rendered_r,
                        prompt_tokens=pt_r,
                        decoding_cfg=SUMMARIZER_DECODING_L2,
                        context_meta={"dataset": dataset, "condition": condition, "node_id": node_id, "level": level, "stage": f"reduce_{stage_num}_{c_idx}"},
                    )
                    all_chunk_records.append({"stage": f"reduce_{stage_num}", "chunk_idx": c_idx, "item_ids": [i for i, _ in ch], "prompt_hash": sha256_text(rendered_r), **gen_r})
                    next_partials.append((f"r{stage_num}_c{c_idx}", gen_r["summary_text"]))
                cur_items = next_partials
                stage_num += 1

            total_in_tok = sum(r["input_tokens"] for r in all_chunk_records)
            total_out_tok = sum(r["output_tokens"] for r in all_chunk_records)
            reduction_stages = stage_num
            chunk_count = len(plan.chunks)

        if not final_text or not final_text.strip():
            raise SummarizerError(f"Malformed empty summary_text for node_id={node_id}")

        return {
            "dataset": dataset,
            "architecture": architecture,
            "condition": condition,
            "node_id": node_id,
            "level": level,
            "summarization_method": "abstractive",
            "model_id": backend.model_id,
            "model_revision": backend.model_revision,
            "tokenizer_revision": backend.tokenizer_revision,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "prompt_hash": final_prompt_hash,
            "input_content_hash": input_content_hash,
            "source_doc_ids": list(source_doc_ids),
            "child_ids": list(child_ids) if child_ids is not None else [],
            "single_prompt_tokens": plan.single_prompt_tokens,
            "chunk_count": chunk_count,
            "reduction_stages": reduction_stages,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "decoding_config": decoding_cfg,
            "generated_at_utc": all_chunk_records[-1]["generated_at_utc"],
            "raw_output": final_raw,
            "summary_text": final_text,
            "output_sha256": sha256_text(final_text),
            "status": "ok",
            "error": None,
            "chunk_calls": all_chunk_records,
            "is_test_only": bool(backend.is_test_only),
        }
    except Exception as exc:
        return {
            "dataset": dataset,
            "architecture": architecture,
            "condition": condition,
            "node_id": node_id,
            "level": level,
            "summarization_method": "abstractive",
            "model_id": backend.model_id,
            "model_revision": backend.model_revision,
            "tokenizer_revision": backend.tokenizer_revision,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "prompt_hash": None,
            "input_content_hash": input_content_hash,
            "source_doc_ids": list(source_doc_ids),
            "child_ids": list(child_ids) if child_ids is not None else [],
            "single_prompt_tokens": None,
            "chunk_count": 0,
            "reduction_stages": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "decoding_config": decoding_cfg,
            "generated_at_utc": utc_now_iso(),
            "raw_output": None,
            "summary_text": None,
            "output_sha256": None,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "chunk_calls": [],
            "is_test_only": bool(backend.is_test_only),
        }
