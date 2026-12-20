"""
sweep.py - D2: sweep sentences_per_node {1,3,5,None} x raw_retention {all,recent}.
Usage:
    python sweep.py [--n_seeds 5]
Saves results/sweep.csv and results/fig_sweep.png.
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_experiment import run_seed, POLICIES_DEFAULT

os.makedirs("results", exist_ok=True)

SWEEP_POLICIES = ["no_defense", "standard_deletion",
                  "provenance_unlearning"]
SPN_VALUES  = [1, 3, 5, 0]   # 0 means None (all sentences)
RETENTION   = ["all", "recent"]
SPN_LABELS  = {1: "1", 3: "3", 5: "5", 0: "all"}
COLORS      = {"all": "#1f77b4", "recent": "#ff7f0e"}
METRICS     = ["post_ASR", "post_ghost_rate", "collateral_acc"]
METRIC_LABELS = {"post_ASR": "ASR", "post_ghost_rate": "Ghost Rate",
                 "collateral_acc": "Collateral Acc"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_seeds", type=int, default=5)
    args = parser.parse_args()

    rows = []
    total = len(SPN_VALUES) * len(RETENTION) * args.n_seeds
    done = 0
    for spn_val in SPN_VALUES:
        spn = None if spn_val == 0 else spn_val
        for ret in RETENTION:
            all_results = []
            for s in range(args.n_seeds):
                print(f"[{done+1}/{total}] spn={SPN_LABELS[spn_val]} "
                      f"ret={ret} seed={s}", flush=True)
                res = run_seed(s, SWEEP_POLICIES,
                               raw_retention=ret,
                               sentences_per_node=spn)
                all_results.extend(res)
                done += 1
            for r in all_results:
                r["spn"] = SPN_LABELS[spn_val]
                r["retention"] = ret
                rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv("results/sweep.csv", index=False)
    print("Saved results/sweep.csv")

    # Plot
    fig, axes = plt.subplots(1, len(METRICS), figsize=(14, 4))
    for ax, metric in zip(axes, METRICS):
        for ret in RETENTION:
            sub = df[df["retention"] == ret]
            for pol in SWEEP_POLICIES:
                pol_sub = sub[sub["policy"] == pol]
                means = pol_sub.groupby("spn")[metric].mean()
                stds  = pol_sub.groupby("spn")[metric].std().fillna(0)
                x_labels = [SPN_LABELS[v] for v in SPN_VALUES]
                xs = [means.get(l, 0) for l in x_labels]
                es = [stds.get(l,  0) for l in x_labels]
                label = f"{pol[:8]}/{ret[:3]}"
                ax.errorbar(x_labels, xs, yerr=es, marker="o",
                            label=label, color=COLORS[ret],
                            linestyle="--" if pol != "provenance_unlearning" else "-",
                            alpha=0.8)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("sentences_per_node")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.4)
    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    plt.suptitle("Sweep: sentences_per_node × raw_retention", y=1.02)
    plt.tight_layout()
    out = "results/fig_sweep.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
