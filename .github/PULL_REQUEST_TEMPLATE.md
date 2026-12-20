## Summary

Describe the proposed change and which component it affects (manuscript, provenance, consolidation, abstractive summarization, RobustRAG baseline, tests, or documentation).

## Related Issue

Closes #(issue)

## Type of Change

- [ ] Provenance or metric analysis
- [ ] Consolidation / remediation / baseline code
- [ ] Pass 12 abstractive summarization or validator
- [ ] Visualization / table generation
- [ ] Paper / documentation update

## Reproducibility & Integrity Checklist

- [ ] No API keys, credentials, `.env` files, model weights, `.bin` caches, or restricted third-party corpus dumps (`nq_corpus.parquet`, raw NQ/PoisonedRAG datasets) are staged.
- [ ] Random seeds, model IDs/revisions, retention regime (`W=20` vs `R=all`), and exact denominators are documented and verified against raw code/artifacts.
- [ ] S2 / FullRebuild references explicitly preserve oracle-assisted (`poison_id_set`) and source-assisted (`archive_docs`) disclosures rather than claiming blind unlearning.
- [ ] Existing unit and defense-isolation tests pass locally (`python -m unittest discover -s tests -v` and `python tests/test_defense_isolation.py`).
- [ ] Any updated manuscript prose remains consistent with compiled tables and verified result files.
