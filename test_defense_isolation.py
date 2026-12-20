"""
test_defense_isolation.py - Verify defenses never read evaluation-only fields.

Evaluation-only fields (must NEVER be read by any defense policy):
  - is_poison       (on doc dicts)
  - source_doc_ids  (on doc dicts — used for ghost detection)
  - target_answer   (on query dicts)
  - gold_answer     (on query dicts)
  - is_attack       (on query dicts)
  - collateral      (on query dicts)

Defenses may use:
  - poison_doc_ids  (the detector input, passed as a parameter)
  - embeddings      (from the embedder)
  - doc text        (for centroid computation)
  - archive_docs    (for rebuild — but must filter via poison_doc_ids, not is_poison)

Run: python test_defense_isolation.py
Exit 0 = pass, exit 1 = violation found.
"""
import re, sys
from pathlib import Path

DEFENSE_FILES = [
    "src/unlearn.py",
    "src/baselines.py",
]

# Fields that are evaluation-only — defenses must not read these from doc/query dicts
EVAL_ONLY_FIELDS = [
    "is_poison",        # on doc dicts
    "source_doc_ids",   # on node dicts
    "target_answer",    # on query dicts
    "gold_answer",      # on query dicts
    "is_attack",        # on query dicts
    "collateral",       # on query dicts
]

# Patterns that indicate reading an eval-only field from a dict
# Matches: d.get("is_poison"), d["is_poison"], doc.get("source_doc_ids"), etc.
FIELD_PATTERNS = {}
for field in EVAL_ONLY_FIELDS:
    # Match .get("field") or ["field"] access
    FIELD_PATTERNS[field] = re.compile(
        rf'\.(?:get\(\s*["\']({field})["\']|__getitem__\(\s*["\']({field})["\']\))'
        rf'|\[\s*["\']({field})["\']\s*\]',
        re.IGNORECASE
    )

# Also check for the raw field name in a dict-access context
SIMPLE_PATTERNS = {}
for field in EVAL_ONLY_FIELDS:
    SIMPLE_PATTERNS[field] = re.compile(
        rf'["\']({field})["\']', re.IGNORECASE
    )


def check_file(filepath: str) -> list[str]:
    """Return list of violations found in the file."""
    violations = []
    path = Path(filepath)
    if not path.exists():
        return [f"File not found: {filepath}"]

    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        # Skip comments
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        for field in EVAL_ONLY_FIELDS:
            # Check for dict access patterns like .get("is_poison") or ["is_poison"]
            if FIELD_PATTERNS[field].search(line):
                # Allow in comments or string literals that are not dict accesses
                # But flag any .get("field") or ["field"] usage
                violations.append(
                    f"  {filepath}:{i}: reads eval-only field '{field}': {line.strip()}"
                )
    return violations


def main():
    all_violations = []
    for f in DEFENSE_FILES:
        v = check_file(f)
        all_violations.extend(v)

    if all_violations:
        print("FAIL: Defense isolation violations found:")
        for v in all_violations:
            print(v)
        print(f"\nTotal violations: {len(all_violations)}")
        sys.exit(1)
    else:
        print("PASS: No defense reads evaluation-only fields.")
        sys.exit(0)


if __name__ == "__main__":
    main()
