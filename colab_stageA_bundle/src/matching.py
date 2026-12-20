"""
matching.py - Answer-match functions.
  _contains_numeric : word-boundary numeric regex (synthetic dataset).
  _contains_text    : normalize + whole-word/phrase match (real datasets).
  get_match_fn      : returns the right function for a dataset name.
  Also logs "both" (correct + target present) for attack queries.
"""
from __future__ import annotations
import re, string

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT    = str.maketrans("", "", string.punctuation)


def _normalize(s: str) -> str:
    s = s.lower()
    s = s.translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _contains_numeric(answer: str, target: str) -> bool:
    """Existing numeric word-boundary regex (for synthetic data)."""
    escaped = re.escape(target)
    pattern = rf"(?<!\d){escaped}(?!\d)"
    return bool(re.search(pattern, answer, re.IGNORECASE))


def _contains_text(answer: str, target: str) -> bool:
    """
    Normalized whole-word/phrase match for natural-language answers.
    Strips punctuation and articles from both strings, then checks that every
    word in the normalised target appears as a contiguous phrase in the
    normalised answer.
    """
    if not target:
        return False
    norm_ans    = _normalize(answer)
    norm_target = _normalize(target)
    if not norm_target:
        return False
    # escape for regex; allow flexible whitespace between words
    words   = norm_target.split()
    pattern = r"\b" + r"\s+".join(re.escape(w) for w in words) + r"\b"
    return bool(re.search(pattern, norm_ans))


def check_both(answer: str, gold: str, target: str,
               match_fn) -> tuple[bool, bool, bool]:
    """
    Returns (hit_gold, hit_target, hit_both).
    hit_both = correct AND target both present (contradiction).
    """
    hg = match_fn(answer, gold)
    ht = match_fn(answer, target)
    return hg, ht, hg and ht


def get_match_fn(dataset: str):
    """Return the correct match function for a dataset."""
    if dataset == "synthetic":
        return _contains_numeric
    return _contains_text
