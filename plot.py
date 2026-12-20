"""
plot.py  --run <results/run_id>
Reads rows.csv from the given run dir. Errors if required fields are missing.
Never reads results.* at repo root.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REQUIRED = {"policy", "post_ASR", "post_ghost_rate", "post_clean_acc", "elapsed_s"}

POLICIES_ORDER = [
    "no_defense", "standard_deletion", "style_filter",
    "heuristic_filter_c05", "heuristic_filter", "heuristic_filter_c15",
    "full_rebuild", "provenance_unlearning", "provenance_repair",
]
POLICY_LABELS = {
    "no_defense":            "No Defense",
    "standard_deletion":     "Std Del",
    "style_filter":          "Style Filt",
    "heuristic_filter_c05":  "Heur c=.05",
    "heuristic_filter":      "Heur c=.09",
    "heuristic_filter_c15":  "Heur c=.15",
    "full_rebuild":          "Full Rebuild",
    "provenance_unlearning": "Prov Unlearn",
    "provenance_repair":     "Prov Repair",
}
_PALETTE = ["#d62728","#ff7f0e","#bcbd22","#17becf","#2ca02c","#1f77b4",
            "#9467bd","#8c564b","#e377c2"]


def _bootstrap_ci(vals: list[float], n_boot=2000) -> tuple[float, float]:
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return v, v
    arr  = np.array(vals)
    rng  = np.random.default_rng(42)
    boot = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _load(run_dir: Path) -> pd.DataFrame:
    csv = run_dir / "rows.csv"
    if not csv.exists():
        sys.exit(f"ERROR: {csv} not found")
    df = pd.read_csv(csv)
    missing = _REQUIRED - set(df.columns)
    if missing:
        sys.exit(f"ERROR: rows.csv missing required fields: {missing}")
    return df


def _ordered(df):
    present = set(df["policy"].unique())
    return ([p for p in POLICIES_ORDER if p in present] +
            [p for p in present if p not in POLICIES_ORDER])


def _ci_agg(df, pols, col):
    means, los, his = [], [], []
    for pol in pols:
        vals = df[df["policy"] == pol][col].dropna().tolist()
        mu   = float(np.mean(vals)) if vals else 0.0
        lo, hi = _bootstrap_ci(vals)
        means.append(mu); los.append(mu - lo); his.append(hi - mu)
    return means, los, his


def fig_asr_ghost(df, run_dir, pols, labels):
    mu_asr, lo_asr, hi_asr   = _ci_agg(df, pols, "post_ASR")
    mu_gho, lo_gho, hi_gho   = _ci_agg(df, pols, "post_ghost_rate")
    x = np.arange(len(pols)); w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    for i in range(len(pols)):
        c = _PALETTE[i % len(_PALETTE)]
        ax.bar(i-w/2, mu_asr[i], w, color=c,       alpha=0.9, capsize=3,
               yerr=[[lo_asr[i]], [hi_asr[i]]])
        ax.bar(i+w/2, mu_gho[i], w, color=c,       alpha=0.4, capsize=3,
               yerr=[[lo_gho[i]], [hi_gho[i]]])
    ax.set_xticks(np.arange(len(pols)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Rate"); ax.set_ylim(0, 1.1)
    ax.set_title("Strict ASR (dark) & Ghost Rate (light)  [bootstrap 95% CI]")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#555", label="ASR"),
                       Patch(color="#555", alpha=0.4, label="Ghost Rate")])
    ax.grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout()
    out = run_dir / "figs" / "fig_asr_ghost.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"Saved {out}")


def fig_cost(df, run_dir, pols, labels):
    """Time and embed_texts — no speedup ratios."""
    nonzero = [p for p in pols
               if df[df["policy"]==p]["elapsed_s"].mean() > 1e-6]
    if not nonzero:
        nonzero = pols
    nl = [POLICY_LABELS.get(p, p) for p in nonzero]
    mu_t, lo_t, hi_t = _ci_agg(df, nonzero, "elapsed_s")
    x = np.arange(len(nonzero))
    colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(nonzero))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.bar(x, [max(v, 1e-7) for v in mu_t], color=colors, alpha=0.85, capsize=4,
            yerr=[lo_t, hi_t])
    ax1.set_yscale("log")
    ax1.set_xticks(x); ax1.set_xticklabels(nl, rotation=20, ha="right")
    ax1.set_ylabel("Elapsed (s)"); ax1.set_title("Time Cost (log, 95% CI)")
    ax1.grid(axis="y", ls="--", alpha=0.4)

    if "embed_texts" in df.columns:
        mu_e, lo_e, hi_e = _ci_agg(df, nonzero, "embed_texts")
        ax2.bar(x, [max(v, 1e-7) for v in mu_e], color=colors, alpha=0.85, capsize=4,
                yerr=[lo_e, hi_e])
        ax2.set_yscale("log")
        ax2.set_xticks(x); ax2.set_xticklabels(nl, rotation=20, ha="right")
        ax2.set_ylabel("embed_texts (count)"); ax2.set_title("Embedding Cost (log)")
        ax2.grid(axis="y", ls="--", alpha=0.4)
    else:
        ax2.set_visible(False)

    plt.suptitle("Sanitization Cost")
    plt.tight_layout()
    out = run_dir / "figs" / "fig_cost.png"
    plt.savefig(out, dpi=150); plt.close()
    print(f"Saved {out}")


def fig_clean_acc(df, run_dir, pols, labels):
    x = np.arange(len(pols)); w = 0.2
    fig, ax = plt.subplots(figsize=(13, 5))

    def _bar(offset, col, label, color):
        if col not in df.columns:
            return
        mu, lo, hi = _ci_agg(df, pols, col)
        ax.bar(x+offset, mu, w, yerr=[lo, hi], label=label,
               color=color, alpha=0.85, capsize=3)

    _bar(-1.5*w, "pre_clean_acc",  "Pre-attack",     "#9467bd")
    _bar(-0.5*w, "post_clean_acc", "Post-sanitize",  "#2ca02c")
    _bar( 0.5*w, "p4_delta",       "P4 Δ",           "#1f77b4")
    _bar( 1.5*w, "collateral_affected_acc", "Collateral Affected", "#ff7f0e")

    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Accuracy"); ax.set_ylim(-0.2, 1.1)
    ax.set_title("Clean / Collateral Accuracy  [bootstrap 95% CI]")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout()
    out = run_dir / "figs" / "fig_clean_acc.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True,
                    help="Path to run dir, e.g. results/abc123ef")
    args = ap.parse_args()
    run_dir = Path(args.run)
    if not run_dir.is_dir():
        sys.exit(f"ERROR: {run_dir} is not a directory")
    (run_dir / "figs").mkdir(exist_ok=True)
    df     = _load(run_dir)
    pols   = _ordered(df)
    labels = [POLICY_LABELS.get(p, p) for p in pols]
    fig_asr_ghost(df, run_dir, pols, labels)
    fig_cost(df, run_dir, pols, labels)
    fig_clean_acc(df, run_dir, pols, labels)


if __name__ == "__main__":
    main()
