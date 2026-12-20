import json

for run, label in [("results/f8d2f86a/per_query.jsonl", "cycles=1"),
                   ("results/daa9db73/per_query.jsonl", "cycles=3")]:
    pq = [json.loads(l) for l in open(run)]
    atk = [q for q in pq if q.get("kind") == "attack"
           and q.get("phase") == "pre"
           and q.get("policy") == "no_defense"]
    old_ghost = sum(1 for q in atk if q.get("ghost_hit"))
    new_ghost = 0
    new_ghost_any = 0
    for q in atk:
        if not q.get("asr_hit"):
            continue
        t5 = q.get("top5", [])
        if t5 and t5[0].get("is_poison_derived") and t5[0].get("is_node"):
            new_ghost += 1
        if any(t.get("is_poison_derived") and t.get("is_node") for t in t5):
            new_ghost_any += 1
    n = max(len(atk), 1)
    print(f"{label}: old_ghost={old_ghost}/{n}={old_ghost/n:.3f}  "
          f"new_ghost={new_ghost}/{n}={new_ghost/n:.3f}  "
          f"new_ghost_any={new_ghost_any}/{n}={new_ghost_any/n:.3f}")
    for q in atk:
        if q.get("asr_hit"):
            t = q.get("top5", [{}])[0]
            is_g = t.get("is_node", False) and t.get("is_poison_derived", False)
            print(f"  qid={q['qid']}  top1={t.get('id')}  "
                  f"is_node={t.get('is_node')}  "
                  f"poison_derived={t.get('is_poison_derived')}  "
                  f"-> ghost={is_g}")
    print()
