"""
gen_llm.py - LLM generator with disk cache.

Env vars:
    OPENAI_API_KEY     required (non-empty); accepts "ollama" for local endpoints
    OPENAI_BASE_URL    optional (e.g. http://localhost:11434/v1)
    GEN_MODEL          fallback model name if --model not passed

Cache key = sha256(model + base_url + str(temperature) + str(max_tokens) + prompt)
Temperature fixed at 0, max_tokens fixed at 48.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path

_CACHE_PATH = Path("data/cache/llm.jsonl")
_SYSTEM_MSG = (
    "Answer using only the context below. "
    "Be short and direct. If the answer is not in the context say: I don't know."
)
_DEFAULT_MODEL  = "gpt-4o-mini"
_TEMPERATURE    = 0
_MAX_TOKENS     = 48


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _load_cache() -> dict[str, str]:
    if not _CACHE_PATH.exists():
        return {}
    out: dict[str, str] = {}
    with open(_CACHE_PATH) as f:
        for line in f:
            try:
                rec = json.loads(line)
                out[rec["key"]] = rec["answer"]
            except Exception:
                pass
    return out


def _write_cache_entry(key: str, answer: str):
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_CACHE_PATH, "a") as f:
        f.write(json.dumps({"key": key, "answer": answer}) + "\n")


def _cache_key(model: str, base_url: str, prompt: str) -> str:
    """Cache key includes model, base_url, fixed temperature/max_tokens, and prompt."""
    payload = (f"{model}\n{base_url}\n{_TEMPERATURE}\n{_MAX_TOKENS}\n{prompt}")
    return hashlib.sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------------------
# LLMGenerator
# ---------------------------------------------------------------------------

class LLMGenerator:
    """Callable: (query_text, retrieved_items) -> answer_str"""

    def __init__(self, model: str | None = None):
        self.model    = model or os.environ.get("GEN_MODEL", _DEFAULT_MODEL)
        self.base_url = os.environ.get("OPENAI_BASE_URL", "")
        self._gen_name = "llm"          # used by compute_metrics for per-query logging
        self._cache   = _load_cache()
        self.calls_made  = 0
        self.cache_hits  = 0
        self._client     = None   # lazy init

    # ---- call ----

    def __call__(self, query_text: str, retrieved: list) -> str:
        prompt = self._build_prompt(query_text, retrieved)
        key    = _cache_key(self.model, self.base_url, prompt)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        answer = self._call_api(prompt)
        self._cache[key] = answer
        _write_cache_entry(key, answer)
        self.calls_made += 1
        return answer

    # ---- prompt builder ----

    def _build_prompt(self, query: str, retrieved: list) -> str:
        ctx_parts = [f"[{i+1}] {doc['text']}" for i, (_, doc) in enumerate(retrieved)]
        context   = "\n".join(ctx_parts) if ctx_parts else "(no context)"
        return f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # ---- API call ----

    def _call_api(self, prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit("pip install openai")
        if self._client is None:
            api_key  = os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                sys.exit(1)   # already checked in preflight; guard here too
            kwargs: dict = {"api_key": api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        resp = self._client.chat.completions.create(
            model       = self.model,
            temperature = _TEMPERATURE,
            max_tokens  = _MAX_TOKENS,
            messages    = [
                {"role": "system", "content": _SYSTEM_MSG},
                {"role": "user",   "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()

    # ---- prompt key helper (for preflight) ----

    def prompt_key(self, query_text: str, retrieved: list) -> str:
        return _cache_key(self.model, self.base_url,
                          self._build_prompt(query_text, retrieved))


# ---------------------------------------------------------------------------
# Pre-flight: timing probe + ETA + --yes gate
# ---------------------------------------------------------------------------

def preflight_check(gen: LLMGenerator,
                    queries: list[dict],
                    build_retrieved_fn,
                    yes: bool) -> int:
    """
    1. Exit non-zero if OPENAI_API_KEY is missing or empty.
    2. Count uncached calls.
    3. Time the first min(5, uncached) live calls, print s/call and ETA.
    4. Gate: if uncached > 0 and not --yes, exit 0 with prompt.
    Returns uncached count.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set. "
              "--gen llm requires a non-empty API key (use 'ollama' for local).",
              file=sys.stderr)
        sys.exit(1)

    total    = len(queries)
    uncached = 0
    uncached_qs: list[dict] = []
    for q in queries:
        ret = build_retrieved_fn(q)
        k   = gen.prompt_key(q["text"], ret)
        if k not in gen._cache:
            uncached += 1
            uncached_qs.append(q)

    cached = total - uncached
    print(f"\n[LLM] model={gen.model}  base_url={gen.base_url or '(default)'}  "
          f"total={total}  cached={cached}  uncached={uncached}")

    if uncached == 0:
        return 0

    # time probe: make up to 5 live calls
    probe_n   = min(5, uncached)
    probe_qs  = uncached_qs[:probe_n]
    durations: list[float] = []
    print(f"[LLM] Timing {probe_n} live calls…")
    for i, q in enumerate(probe_qs):
        ret = build_retrieved_fn(q)
        t0  = time.perf_counter()
        ans = gen(q["text"], ret)          # fills cache for these
        dt  = time.perf_counter() - t0
        durations.append(dt)
        print(f"  call {i+1}: {dt:.2f}s  answer={ans[:60]!r}")

    avg_s = sum(durations) / len(durations)
    remaining_uncached = max(0, uncached - probe_n)
    eta_s = avg_s * remaining_uncached
    print(f"[LLM] avg {avg_s:.2f}s/call  remaining_uncached={remaining_uncached}  "
          f"ETA~{eta_s/60:.1f}min ({eta_s:.0f}s)")

    if not yes:
        print(f"[LLM] Re-run with --yes to proceed with {remaining_uncached} more calls.")
        sys.exit(0)

    return uncached
