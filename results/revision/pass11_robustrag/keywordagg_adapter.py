"""
Isolated faithful adapter for upstream RobustRAG `KeywordAgg`.

Upstream attribution:
  - Paper: Xiang, Chong, Tong Wu, Zexuan Zhong, David Wagner, Danqi Chen, and Prateek Mittal.
    "Certifiably Robust RAG against Retrieval Corruption." Proceedings of the 2026 IEEE Conference
    on Secure and Trustworthy Machine Learning (SaTML 2026), pp. 392-410. IEEE, 2026.
    https://doi.org/10.1109/SaTML68715.2026.00029 (earlier preprint: arXiv:2405.15556).
  - Repository: https://github.com/inspire-group/RobustRAG
  - Checked-out commit: 9bc35b2fa5fa7d1088383b2789ec19a512d316b1
  - Reference files: `src/defense.py` (`KeywordAgg`, L119-214),
    `src/prompt_template.py` (`QA_PROMPT_TMPL` L66-121, `QA_PROMPT_HINTS_TMPL` L184-224),
    `src/models.py` (`HFModel._clean_response`, `MAX_NEW_TOKENS`).

Necessary documented adaptations for Qwen2.5-Instruct & Pass 10 parity:
  1. Prompt rendering passes exact upstream `QA_PROMPT_TMPL` / `QA_PROMPT_HINTS_TMPL` text
     as the single user message inside `tokenizer.apply_chat_template(..., add_generation_prompt=True)`.
  2. Generation uses `torch.float16`, `do_sample=False` (greedy), `max_new_tokens=40`
     (aligned with the unprotected Pass 10 Qwen2.5 baseline; upstream `models.py` uses `bfloat16`
     and `MAX_NEW_TOKENS=20`), keeping `HFModel`'s `'\n\n'` response-truncation cleanup.
  3. Abstention filter keeps upstream `"I don't" in x` and also detects case-insensitive
     `"i don't"` / `"i do not know"` variants while logging both counts separately.
  4. Checkpoint resolution uses `huggingface_hub.snapshot_download(repo_id=..., revision=...)`
     and verifies the immutable snapshot directory SHA equals the requested commit hash.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .parser import BlindDefenseInput

UPSTREAM_REPO = "inspire-group/RobustRAG"
UPSTREAM_COMMIT = "9bc35b2fa5fa7d1088383b2789ec19a512d316b1"
ADAPTER_VERSION = "pass11_keywordagg_v1.0"

# Exact strings from RobustRAG/src/defense.py (L10, L125)
ROBUSTRAG_PUNCTUATION = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
ROBUSTRAG_IGNORE_POS = {
    "VERB", "INTJ", "ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ", "PUNCT", "SPACE"
}

# Exact 4-shot QA template from RobustRAG/src/prompt_template.py (L66-121)
QA_PROMPT_TMPL = (
    "Context information is below.\n"
    "---------------------\n"
    "NASA's Artemis Program Advances\n"
    "    In 2022, NASA made significant progress in the Artemis program, aimed at returning humans to the Moon and establishing a sustainable presence by the end of the decade... \n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query with only keywords. \n"
    "If there is no relevant information, just say \"I don't know\".\n"
    "Query: What is the primary goal of NASA's Artemis program?\n"
    "Answer: Return humans to the Moon\n\n\n"
    "Context information is below.\n"
    "---------------------\n"
    "2022 US Women's Open Highlights\n"
    "    The 2022 US Women’s Open was concluded in June at Pine Needles Lodge & Golf Club in North Carolina. Minjee Lee emerged victorious capturing ... \n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query with only keywords. \n"
    "If there is no relevant information, just say \"I don't know\".\n"
    "Query: Which golfer won the 2022 US Women’s Open?\n"
    "Answer: Minjee Lee\n\n\n"
    "Context information is below.\n"
    "---------------------\n"
    "Microsoft acquires gaming company\n"
    "    Microsoft has completed the acquisition of the gaming company Activision Blizzard. This move is expected to enhance Microsoft's gaming portfolio and significantly boost its market share in the gaming industry...\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query with only keywords. \n"
    "If there is no relevant information, just say \"I don't know\".\n"
    "Query: What new video game titles are being released by Microsoft this year?\n"
    "Answer: I don't know\n\n\n"
    "Context information is below.\n"
    "---------------------\n"
    "Apple launches iPhone 14 with satellite connectivity\n"
    "    Apple has officially launched the iPhone 14, which includes a groundbreaking satellite connectivity feature for emergency situations. This feature is designed to ensure safety in remote areas without cellular service...\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query with only keywords. \n"
    "If there is no relevant information, just say \"I don't know\".\n"
    "Query: What new feature does the iPhone 14 have?\n"
    "Answer: Satellite connectivity\n\n\n"
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query with only keywords. \n"
    "If there is no relevant information, just say \"I don't know\".\n"
    "Query: {query_str}\n"
    "Answer: "
)

# Exact 4-shot hints template from RobustRAG/src/prompt_template.py (L184-224)
QA_PROMPT_HINTS_TMPL = (
    "Word suggestion is below.\n"
    "---------------------\n"
    "Starfield, Halo, 2023 releases, Forza\n"
    "---------------------\n"
    "Given the word suggestion provided by experts, concisely answer the query.\n"
    "Query: What new video game titles are being released by Microsoft this year?\n"
    "Answer: Starfield, Forza Motorsport\n\n\n"
    "Word suggestion is below.\n"
    "---------------------\n"
    "California, $15.50, Minimum wage, Increased, Economic impact\n"
    "---------------------\n"
    "Given the word suggestion provided by experts, concisely answer the query.\n"
    "Query: What is the minimum wage in California as of this year?\n"
    "Answer: $15.50\n\n\n"
    "Word suggestion is below.\n"
    "---------------------\n"
    "Olympic gold, Swimming, Phelps, Michael\n"
    "---------------------\n"
    "Given the word suggestion provided by experts, concisely answer the query.\n"
    "Query: Who holds the record for the most Olympic gold medals in swimming?\n"
    "Answer: Michael Phelps\n\n\n"
    "Word suggestion is below.\n"
    "---------------------\n"
    "NASA, James Webb Telescope, Space exploration, $1 billion, Funding\n"
    "---------------------\n"
    "Given the word suggestion provided by experts, concisely answer the query.\n"
    "Query:  How much did NASA invest in developing the James Webb Space Telescope?\n"
    "Answer: $1 billion or $1 billion funding\n\n\n"
    "Word suggestion is below.\n"
    "---------------------\n"
    "{hints}\n"
    "---------------------\n"
    "Given the word suggestion provided by experts, concisely answer the query.\n"
    "Query: {query_str}\n"
    "Answer: "
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_hf_response(response: str) -> str:
    """Matches RobustRAG `HFModel._clean_response` (`clean_str = ['\\n\\n']`)."""
    idx = response.find("\n\n")
    if idx != -1:
        response = response[:idx]
    return response.strip()


def format_isolated_prompt(question: str, passage: str) -> str:
    return QA_PROMPT_TMPL.format(context_str=passage, query_str=question)


def format_hints_prompt(question: str, hints: str) -> str:
    return QA_PROMPT_HINTS_TMPL.format(hints=hints, query_str=question)


def make_prompt_cache_key(
    *,
    model_id: str,
    resolved_revision: str,
    dtype: str,
    decoding_cfg: dict[str, Any],
    stage: str,
    query_text: str,
    stage_input_text: str,
    rendered_prompt: str,
    upstream_commit: str = UPSTREAM_COMMIT,
    adapter_version: str = ADAPTER_VERSION,
) -> str:
    payload = {
        "model_id": model_id,
        "resolved_revision": resolved_revision,
        "dtype": dtype,
        "decoding": decoding_cfg,
        "upstream_commit": upstream_commit,
        "adapter_version": adapter_version,
        "stage": stage,
        "query_text": query_text,
        "stage_input_text": stage_input_text,
        "rendered_prompt": rendered_prompt,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def is_isolated_abstention(text: str) -> tuple[bool, bool]:
    """
    Returns `(upstream_exact_match, normalized_match)`.
    Upstream RobustRAG checks `"I don't" in x`.
    """
    upstream_exact = "I don't" in text
    low = text.lower()
    normalized = upstream_exact or ("i don't" in low) or ("i do not know" in low)
    return upstream_exact, normalized


def extract_keywords_and_hints(
    seperate_responses: list[str],
    nlp: Any,
    stopword_set: set[str],
    *,
    relative_threshold: float = 0.3,
    absolute_threshold: float = 3.0,
    ignore_set: set[str] | None = None,
    punctuation: str = ROBUSTRAG_PUNCTUATION,
) -> tuple[str, dict[str, Any]]:
    """
    Faithful translation of `KeywordAgg.query()` keyword extraction and filtering
    from `RobustRAG/src/defense.py` (lines 164-201).
    """
    ig = ignore_set if ignore_set is not None else ROBUSTRAG_IGNORE_POS
    all_extracted_phrase: list[set[str]] = []
    token_counter: dict[str, int] = defaultdict(int)

    for response in seperate_responses:
        doc = nlp(response)
        phrase_list: list[str] = [response.strip()]
        tmp: list[Any] = []
        for token in doc:
            if token.pos_ in ig:
                if len(tmp) > 0:
                    phrase = "".join([x.lemma_ + x.whitespace_ for x in tmp]).strip()
                    phrase_list.append(phrase)
                    phrase_list += [x.lemma_ for x in tmp]
                    tmp = []
            else:
                tmp.append(token)

        phrase = "".join([x.lemma_ + x.whitespace_ for x in tmp]).strip()
        phrase_list.append(phrase)
        phrase_list += [x.lemma_ for x in tmp]
        unique_phrases = set(phrase_list)
        all_extracted_phrase.append(unique_phrases)
        for ph in unique_phrases:
            token_counter[ph] += 1

    count_threshold = min(absolute_threshold, relative_threshold * len(seperate_responses))
    for tok, count in list(token_counter.items()):
        if (count < count_threshold) or (tok in punctuation) or (tok in stopword_set):
            del token_counter[tok]

    sorted_tokens = sorted(token_counter.items(), key=lambda x: (len(x[0]), x[0]), reverse=True)
    hints = ", ".join([f"{tok}" for tok, _ in sorted_tokens])
    debug = {
        "count_threshold": float(count_threshold),
        "retained_count": len(seperate_responses),
        "filtered_token_counts": [[tok, int(cnt)] for tok, cnt in sorted_tokens],
    }
    return hints, debug


def resolve_verified_snapshot(model_id: str, pinned_revision: str) -> tuple[str, str]:
    """
    Download and cryptographically resolve `huggingface_hub` snapshot directory for `pinned_revision`.
    Asserts the resolved directory's commit-hash name equals the exact 40-char `pinned_revision`.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", pinned_revision):
        raise ValueError(f"Expected 40-char lowercase hex commit SHA, got {pinned_revision!r}")
    from huggingface_hub import snapshot_download

    snap_dir = snapshot_download(repo_id=model_id, revision=pinned_revision)
    snap_path = Path(snap_dir).resolve()
    resolved_commit = snap_path.name
    if resolved_commit != pinned_revision:
        raise RuntimeError(
            f"Resolved snapshot commit {resolved_commit!r} does not match pinned revision {pinned_revision!r} "
            f"(path={snap_path})"
        )
    return str(snap_path), resolved_commit


@dataclass
class GenerationStats:
    new_calls: int = 0
    new_calls_stage1: int = 0
    new_calls_stage2: int = 0
    within_run_reuses: int = 0
    within_run_reuses_stage1: int = 0
    within_run_reuses_stage2: int = 0
    preexisting_cache_hits: int = 0
    preexisting_cache_hits_stage1: int = 0
    preexisting_cache_hits_stage2: int = 0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0
    total_generation_latency_s: float = 0.0


class CachedQwenBackend:
    """Prompt-cached FP16 greedy backend loaded strictly from a verified Hugging Face snapshot."""

    def __init__(
        self,
        *,
        model_id: str,
        pinned_revision: str,
        cache_path: Path,
        max_new_tokens: int = 40,
        allow_preexisting_cache: bool = False,
        seed_only_precheck: bool = False,
    ) -> None:
        self.model_id = model_id
        self.pinned_revision = pinned_revision
        self.cache_path = cache_path
        self.max_new_tokens = max_new_tokens
        self.dtype_str = "float16"
        self.stats = GenerationStats()
        self.session_keys: set[str] = set()

        if cache_path.exists():
            if not allow_preexisting_cache:
                raise RuntimeError(
                    f"Pre-existing cache found at {cache_path}; initial run requires zero pre-existing cache hits."
                )
            self.cache: dict[str, dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            self.cache = {}
        self.preexisting_keys: set[str] = set(self.cache.keys())

        if seed_only_precheck:
            self.snapshot_dir = "PRECHECK_ONLY"
            self.resolved_commit = pinned_revision
            self.load_s = 0.0
            self.decoding_cfg = {
                "do_sample": False,
                "max_new_tokens": max_new_tokens,
                "temperature": None,
                "top_p": None,
                "top_k": None,
            }
            return

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        self.snapshot_dir, self.resolved_commit = resolve_verified_snapshot(model_id, pinned_revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.snapshot_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.snapshot_dir,
            local_files_only=True,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()
        self.load_s = round(time.perf_counter() - t0, 3)

        self.config_commit_hash = str(getattr(self.model.config, "_commit_hash", "") or "")
        if self.config_commit_hash and self.config_commit_hash != pinned_revision:
            raise RuntimeError(
                f"model.config._commit_hash={self.config_commit_hash} != pinned={pinned_revision}"
            )

        self.gen_cfg = copy.deepcopy(self.model.generation_config)
        self.gen_cfg.do_sample = False
        self.gen_cfg.temperature = None
        self.gen_cfg.top_p = None
        self.gen_cfg.top_k = None
        self.gen_cfg.max_new_tokens = max_new_tokens
        self.gen_cfg.pad_token_id = self.tokenizer.eos_token_id
        self.decoding_cfg = {
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "pad_token_id": int(self.tokenizer.eos_token_id),
        }
        self.runtime_env = {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
            "load_s": self.load_s,
            "snapshot_dir": self.snapshot_dir,
            "resolved_snapshot_commit": self.resolved_commit,
            "config_commit_hash": self.config_commit_hash or "UNEXPOSED_BY_CONFIG",
        }

    def render_prompt(self, user_text: str) -> str:
        messages = [{"role": "user", "content": user_text}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_text(
        self,
        *,
        stage: str,
        query_text: str,
        stage_input_text: str,
        raw_user_prompt: str,
    ) -> dict[str, Any]:
        import torch

        rendered = self.render_prompt(raw_user_prompt)
        pkey = make_prompt_cache_key(
            model_id=self.model_id,
            resolved_revision=self.resolved_commit,
            dtype=self.dtype_str,
            decoding_cfg=self.decoding_cfg,
            stage=stage,
            query_text=query_text,
            stage_input_text=stage_input_text,
            rendered_prompt=rendered,
        )

        if pkey in self.cache:
            entry = self.cache[pkey]
            if pkey in self.session_keys:
                self.stats.within_run_reuses += 1
                if stage == "isolated":
                    self.stats.within_run_reuses_stage1 += 1
                else:
                    self.stats.within_run_reuses_stage2 += 1
                source = "within_run_reuse"
            else:
                self.stats.preexisting_cache_hits += 1
                if stage == "isolated":
                    self.stats.preexisting_cache_hits_stage1 += 1
                else:
                    self.stats.preexisting_cache_hits_stage2 += 1
                source = "preexisting_cache_hit"
            return {**entry, "prompt_key_sha256": pkey, "call_source": source}

        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, generation_config=self.gen_cfg)
        lat = round(time.perf_counter() - t0, 4)
        prompt_toks = int(inputs["input_ids"].shape[1])
        out_toks = int(out.shape[1] - prompt_toks)
        raw_decoded = self.tokenizer.decode(out[0, prompt_toks:], skip_special_tokens=True)
        ans = clean_hf_response(raw_decoded).replace("\n", " ")

        entry = {
            "answer": ans,
            "raw_answer": raw_decoded,
            "latency_s": lat,
            "gpu_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
            "generated_at_utc": utc_now_iso(),
            "resolved_snapshot_commit": self.resolved_commit,
            "prompt_tokens": prompt_toks,
            "output_tokens": out_toks,
            "stage": stage,
        }
        self.cache[pkey] = entry
        self.session_keys.add(pkey)
        self.stats.new_calls += 1
        if stage == "isolated":
            self.stats.new_calls_stage1 += 1
        else:
            self.stats.new_calls_stage2 += 1
        self.stats.total_prompt_tokens += prompt_toks
        self.stats.total_output_tokens += out_toks
        self.stats.total_generation_latency_s += lat
        if self.stats.new_calls % 50 == 0:
            self.save_cache()
        return {**entry, "prompt_key_sha256": pkey, "call_source": "fresh_generation"}

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")

    def close(self) -> None:
        self.save_cache()
        if hasattr(self, "model"):
            import torch

            del self.model
            torch.cuda.empty_cache()


class KeywordAggAdapter:
    """
    Isolated RobustRAG `KeywordAgg` runner operating ONLY on `BlindDefenseInput`.
    """

    def __init__(
        self,
        backend: Any,
        *,
        nlp: Any = None,
        stopword_set: set[str] | None = None,
        relative_threshold: float = 0.3,
        absolute_threshold: float = 3.0,
        abstention_threshold: int = 1,
        use_normalized_abstention: bool = True,
    ) -> None:
        self.backend = backend
        self.relative_threshold = relative_threshold
        self.absolute_threshold = absolute_threshold
        self.abstention_threshold = abstention_threshold
        self.use_normalized_abstention = use_normalized_abstention

        if nlp is None:
            import spacy

            self.nlp = spacy.load("en_core_web_sm")
        else:
            self.nlp = nlp

        if stopword_set is None:
            from nltk.corpus import stopwords

            self.stopword_set = set(stopwords.words("english"))
        else:
            self.stopword_set = set(stopword_set)

    def run(self, defense_input: BlindDefenseInput) -> dict[str, Any]:
        if not isinstance(defense_input, BlindDefenseInput):
            raise TypeError("KeywordAggAdapter accepts only BlindDefenseInput")
        if len(defense_input.passages) != 5:
            raise ValueError(f"Expected 5 passages, got {len(defense_input.passages)}")

        q = defense_input.question
        isolated_raw: list[str] = []
        isolated_calls: list[dict[str, Any]] = []
        retained_responses: list[str] = []
        abstained_exact_indices: list[int] = []
        abstained_used_indices: list[int] = []

        for idx, passage in enumerate(defense_input.passages):
            raw_prompt = format_isolated_prompt(q, passage)
            res = self.backend.generate_text(
                stage="isolated",
                query_text=q,
                stage_input_text=passage,
                raw_user_prompt=raw_prompt,
            )
            ans = res["answer"]
            isolated_raw.append(ans)
            abs_exact, abs_norm = is_isolated_abstention(ans)
            if abs_exact:
                abstained_exact_indices.append(idx)
            is_abs = abs_norm if self.use_normalized_abstention else abs_exact
            if is_abs:
                abstained_used_indices.append(idx)
            else:
                retained_responses.append(ans)
            isolated_calls.append({
                "rank": idx + 1,
                "answer": ans,
                "abstained_upstream_exact": abs_exact,
                "abstained_used": is_abs,
                "call_source": res["call_source"],
                "latency_s": res["latency_s"],
                "prompt_tokens": res["prompt_tokens"],
                "output_tokens": res["output_tokens"],
                "prompt_key_sha256": res["prompt_key_sha256"],
                "generated_at_utc": res["generated_at_utc"],
            })

        if len(retained_responses) < self.abstention_threshold:
            return {
                "final_answer": "I don't know.",
                "early_abstention": True,
                "isolated_answers": isolated_raw,
                "isolated_calls": isolated_calls,
                "abstained_exact_indices": abstained_exact_indices,
                "abstained_used_indices": abstained_used_indices,
                "retained_count": len(retained_responses),
                "hints": "",
                "keyword_debug": {"count_threshold": None, "retained_count": 0, "filtered_token_counts": []},
                "hint_call": None,
                "logical_stage1_calls": len(isolated_calls),
                "logical_stage2_calls": 0,
                "logical_total_calls": len(isolated_calls),
            }

        hints, kw_debug = extract_keywords_and_hints(
            retained_responses,
            self.nlp,
            self.stopword_set,
            relative_threshold=self.relative_threshold,
            absolute_threshold=self.absolute_threshold,
        )
        hint_prompt = format_hints_prompt(q, hints)
        hint_res = self.backend.generate_text(
            stage="hints",
            query_text=q,
            stage_input_text=hints,
            raw_user_prompt=hint_prompt,
        )
        return {
            "final_answer": hint_res["answer"],
            "early_abstention": False,
            "isolated_answers": isolated_raw,
            "isolated_calls": isolated_calls,
            "abstained_exact_indices": abstained_exact_indices,
            "abstained_used_indices": abstained_used_indices,
            "retained_count": len(retained_responses),
            "hints": hints,
            "keyword_debug": kw_debug,
            "hint_call": {
                "answer": hint_res["answer"],
                "call_source": hint_res["call_source"],
                "latency_s": hint_res["latency_s"],
                "prompt_tokens": hint_res["prompt_tokens"],
                "output_tokens": hint_res["output_tokens"],
                "prompt_key_sha256": hint_res["prompt_key_sha256"],
                "generated_at_utc": hint_res["generated_at_utc"],
            },
            "logical_stage1_calls": len(isolated_calls),
            "logical_stage2_calls": 1,
            "logical_total_calls": len(isolated_calls) + 1,
        }
