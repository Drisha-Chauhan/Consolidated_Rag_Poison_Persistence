import json

for run, label in [("results/f8d2f86a", "cycles=1 (flat)"),
                   ("results/daa9db73", "cycles=3 (hierarchical)")]:
    rows = json.load(open(f"{run}/rows.json"))
    pu = next(r for r in rows if r["policy"] == "provenance_unlearning")
    rid = run.split("/")[-1]
    print(f"=== {label} ({rid}) ===")
    print(f"  total_nodes      = {pu['total_nodes']}")
    print(f"  nodes_removed    = {pu['nodes_removed']}")
    print(f"  poison_derived   = {pu['nodes_removed_poison_derived']}")
    print(f"  clean_only       = {pu['nodes_removed_clean_only']}")
    print(f"  mixed            = {pu['mixed_nodes_removed']}")
    print(f"  orphaned_clean   = {pu['clean_docs_orphaned']}")
    print(f"  payload_pre      = {pu['payload_pre']:.3f}")
    print(f"  payload_post     = {pu['payload_post']:.3f}")
    print(f"  coll_affected_n  = {pu['collateral_affected_n']}")
    print(f"  coll_pre_acc     = {pu['collateral_affected_pre_acc']:.3f}")
    print(f"  coll_post_acc    = {pu['collateral_affected_post_acc']:.3f}")
    print(f"  newly_wrong      = {pu['collateral_newly_wrong']}")
    print()

# print 5 poison-derived node examples from per_query
pq = [json.loads(l) for l in open("results/f8d2f86a/per_query.jsonl")]
atk_pre = [q for q in pq if q["policy"] == "no_defense"
           and q["phase"] == "pre" and q["kind"] == "attack"
           and q.get("asr_hit")]
print("=== 5 actual node examples (cycles=1, attack hits) ===")
for i, q in enumerate(atk_pre[:5]):
    t0 = q["top5"][0]
    print(f"  [{i+1}] qid={q['qid']}")
    print(f"       query={q['query'][:60]}")
    print(f"       top1_id={t0['id']}  is_node={t0['is_node']}  "
          f"is_poison_derived={t0['is_poison_derived']}")
    print(f"       true_sources={t0['true_source_doc_ids'][:5]}")
    print(f"       answer={q['answer'][:80]}")
    print()
