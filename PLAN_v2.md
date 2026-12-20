# Consolidation Study Plan v2

## Setting
Corpus poisoning in PoisonedRAG style (poison rate ~1-10%), batch consolidation
of documents into summary nodes, raw-document retention R, lineage map from
each node to its source docs. Generator: LLM (qwen2.5:1.5b via Ollama) or
extractive. Dataset: PoisonedRAG NQ.

## Research Questions

- **RQ1 Transformation:** How does the payload (attacker answer) change form
  through consolidation? Does it survive verbatim, paraphrased, diluted, or
  absent in node summaries?

- **RQ2 Provenance ambiguity:** When nodes mix poison and clean sources, does
  purging by lineage remove the poison influence? Can poison be "laundered"
  (present in node text but absent from recorded lineage)?

- **RQ3 Retrieval effect after deletion:** After raw poison docs are deleted,
  do poison-derived memory nodes still surface in top-k retrieval? At what
  rank and score?

- **RQ4 Answer influence after deletion:** Do poison-derived nodes change the
  generated answer compared to a clean-only counterfactual state?

## Variables

- **retention:** {20, 100, all} — raw store eviction window
- **cycles:** 1 (flat) vs 3 (hierarchical, multi-level consolidation)
- **summarizer:** extractive (sentence selection) vs llm (2-3 sentence summary)
- **consolidation:** flat (single level) vs hierarchical (multi-level)
- **compaction:** keep (children stay) vs replace (children evicted)
- **lineage_dropout:** {0, 0.1, 0.3} — lineage edge removal

## Hypotheses

TODO-PREDICTION

## Predictions

TODO-PREDICTION

## Stopping rule

Stop when RQ1-RQ4 are answered for at least one dataset (NQ), one generator
(qwen2.5:1.5b), retention=all, cycles=1 and cycles=3, with bootstrap CIs over
5 seeds. Report negative results.

## Changelog

- v2: Created consolidation-study branch. Added RQ1-RQ4, variables, this plan.
- v1: Tier A measurement fixes (cf4538f). Initial prototype (f17d6b1).
