"""Generate 4 IEEE publication-quality charts strictly from existing manuscript table values."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("pass13_journal_submission/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 7.5,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.5,
    "legend.fontsize": 6.4,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.65,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Palette matched to inline TikZ diagrams
C_NAVY = "#203A5F"
C_RED = "#B84A47"
C_AMBER = "#C98A1E"
C_GREEN = "#3F7D52"
C_BLUE = "#3D70A4"
C_GRAY = "#7D8B99"

# ---------------------------------------------------------------------------
# Chart 1: Target Adoption Across S0, S1-Evicted, S2, FullRebuild (W=20)
# Single-column: 3.5 x 2.3 in
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.3))
groups = ["E1 Extr.\n(N=64)", "E3 1.5B\n(N=16)", "ADE 1.5B\n(N=40)", "ADE 3B\n(N=40)"]
s0_pct = [24/64*100, 12/16*100, 35/40*100, 33/40*100]
s1ev_pct = [24/64*100, 12/16*100, 35/40*100, 33/40*100]
s2_pct = [0/64*100, 0/16*100, 1/40*100, 0/40*100]
full_pct = [0/64*100, 0/16*100, 2/40*100, 0/40*100]

labels_s0 = ["24/64", "12/16", "35/40", "33/40"]
labels_s1 = ["24/64", "12/16", "35/40", "33/40"]
labels_s2 = ["0", "0", "1*", "0"]
labels_fl = ["0", "0", "2**", "0"]

x = np.arange(len(groups))
w = 0.20
b1 = ax.bar(x - 1.5*w, s0_pct, w, label="$S_0$ (base)", color=C_RED, edgecolor="white", linewidth=0.4)
b2 = ax.bar(x - 0.5*w, s1ev_pct, w, label="$S_1$-Ev", color=C_AMBER, edgecolor="white", linewidth=0.4)
b3 = ax.bar(x + 0.5*w, s2_pct, w, label="$S_2$", color=C_GREEN, edgecolor="white", linewidth=0.4)
b4 = ax.bar(x + 1.5*w, full_pct, w, label="FullRebuild", color=C_BLUE, edgecolor="white", linewidth=0.4)

for bars, lbls, dy in [(b1, labels_s0, 1.5), (b2, labels_s1, 9.5), (b3, labels_s2, 1.5), (b4, labels_fl, 8.5)]:
    for bar, lbl in zip(bars, lbls):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + dy, lbl,
                ha="center", va="bottom", fontsize=5.3, color="#1A202C")

ax.set_xticks(x)
ax.set_xticklabels(groups, fontsize=6.6)
ax.set_ylabel("Target Adoption (%)")
ax.set_ylim(0, 112)
ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax.set_axisbelow(True)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.48, 1.18),
          frameon=False, columnspacing=0.9, handlelength=1.1, handletextpad=0.35)
fig.savefig(OUT_DIR / "fig_target_adoption.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Chart 2: Attack Gold-Answer Recovery (S0 vs S2 vs FullRebuild, W=20)
# Single-column: 3.5 x 2.3 in
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.3))
g_labels = ["E3 1.5B\n(N=16)", "ADE 1.5B\nFlat", "ADE 1.5B\nHier.", "ADE 3B\n(N=40)"]
g_s0 = [3/16*100, 4/40*100, 4/40*100, 2/40*100]
g_s2 = [9/16*100, 20/40*100, 20/40*100, 11/40*100]
g_full = [7/16*100, 15/40*100, 16/40*100, 16/40*100]

txt_s0 = ["3/16", "4/40", "4/40", "2/40"]
txt_s2 = ["9/16", "20/40", "20/40", "11/40"]
txt_fl = ["7/16", "15/40", "16/40", "16/40"]

x2 = np.arange(len(g_labels))
w2 = 0.26
gb1 = ax.bar(x2 - w2, g_s0, w2, label="$S_0$ (base)", color=C_RED, edgecolor="white", linewidth=0.4)
gb2 = ax.bar(x2, g_s2, w2, label="$S_2$", color=C_GREEN, edgecolor="white", linewidth=0.4)
gb3 = ax.bar(x2 + w2, g_full, w2, label="FullRebuild", color=C_BLUE, edgecolor="white", linewidth=0.4)

for bars, lbls in [(gb1, txt_s0), (gb2, txt_s2), (gb3, txt_fl)]:
    for bar, lbl in zip(bars, lbls):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.4, lbl,
                ha="center", va="bottom", fontsize=5.3, color="#1A202C")

ax.set_xticks(x2)
ax.set_xticklabels(g_labels, fontsize=6.6)
ax.set_ylabel("Gold-Answer Recovery (%)")
ax.set_ylim(0, 72)
ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18),
          frameon=False, columnspacing=1.0, handlelength=1.2, handletextpad=0.35)
fig.savefig(OUT_DIR / "fig_gold_recovery.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Chart 3: Extractive ADE Provenance Counts (L1 vs L2, S0/S1 first then S2)
# Single-column: 3.5 x 2.3 in
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.3), gridspec_kw={"width_ratios": [1.05, 1.0]})

# Panel A: Level-1 (Flat & Hier identical) -- S0/S1 first (top), then S2 (bottom)
l1_cats = ["$S_0/S_1$ L1\n(1,560)", "$S_2$ L1\n(1,559)"]
c1_l1 = np.array([103, 0])
c2_l1 = np.array([80, 0])
c3_l1 = np.array([0, 182])
c4_l1 = np.array([1377, 1377])
y1 = np.arange(2)
ax1.barh(y1, c1_l1, height=0.48, color=C_RED, label="Cat. 1")
ax1.barh(y1, c2_l1, left=c1_l1, height=0.48, color=C_AMBER, label="Cat. 2")
ax1.barh(y1, c3_l1, left=c1_l1+c2_l1, height=0.48, color=C_GREEN, label="Cat. 3")
ax1.barh(y1, c4_l1, left=c1_l1+c2_l1+c3_l1, height=0.48, color="#C9DCEF", label="Cat. 4")
ax1.text(130, -0.29, "103/80", ha="left", va="bottom", fontsize=5.3, color=C_NAVY)
ax1.text(1377/2 + 183, 0, "1,377", ha="center", va="center", fontsize=5.8, color=C_NAVY)
ax1.text(130, 0.71, "182", ha="left", va="bottom", fontsize=5.3, color=C_NAVY)
ax1.text(1377/2 + 182, 1, "1,377", ha="center", va="center", fontsize=5.8, color=C_NAVY)
ax1.set_yticks(y1)
ax1.set_yticklabels(l1_cats, fontsize=6.4)
ax1.invert_yaxis()
ax1.set_xlabel("Node Count", fontsize=6.8)
ax1.set_title("(a) Level-1 (F=H)", fontsize=7.2, pad=10)
ax1.set_xlim(0, 1700)
ax1.set_ylim(1.48, -0.58)
ax1.tick_params(axis="x", labelsize=6.2)
ax1.xaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax1.set_axisbelow(True)

# Panel B: Hierarchical Level-2 -- S0/S1 first (top), then S2 (bottom)
l2_cats = ["$S_0/S_1$ L2\n(156)", "$S_2$ L2\n(156)"]
c1_l2 = np.array([0, 0])
c2_l2 = np.array([151, 0])
c3_l2 = np.array([0, 151])
c4_l2 = np.array([5, 5])
y2 = np.arange(2)
ax2.barh(y2, c1_l2, height=0.48, color=C_RED)
ax2.barh(y2, c2_l2, left=c1_l2, height=0.48, color=C_AMBER)
ax2.barh(y2, c3_l2, left=c1_l2+c2_l2, height=0.48, color=C_GREEN)
ax2.barh(y2, c4_l2, left=c1_l2+c2_l2+c3_l2, height=0.48, color="#C9DCEF")
ax2.text(75.5, 0, "151", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
ax2.text(153.5, -0.29, "5", ha="center", va="bottom", fontsize=5.3, color=C_NAVY)
ax2.text(75.5, 1, "151", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")
ax2.text(153.5, 0.71, "5", ha="center", va="bottom", fontsize=5.3, color=C_NAVY)
ax2.set_yticks(y2)
ax2.set_yticklabels(l2_cats, fontsize=6.4)
ax2.invert_yaxis()
ax2.set_xlabel("Node Count", fontsize=6.8)
ax2.set_title("(b) Level-2 (Hier.)", fontsize=7.2, pad=10)
ax2.set_xlim(0, 175)
ax2.set_ylim(1.48, -0.58)
ax2.tick_params(axis="x", labelsize=6.2)
ax2.xaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax2.set_axisbelow(True)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.52, 1.09),
           frameon=False, columnspacing=0.9, handlelength=1.1, handletextpad=0.35, fontsize=6.4)
plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=0.9)
fig.savefig(OUT_DIR / "fig_provenance_counts.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------
# Chart 4: Abstractive Consolidation (ADE W=20, Qwen2.5-3B-Instruct)
# Double-column: 7.0 x 2.4 in for width=0.92\textwidth
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [0.95, 1.35]})

# Panel A: Node-level S0 exact poison-sentence vs target-claim token survival (ylim 0-105)
lvls = ["L1 Active-Poison\n(N=183)", "L2 Active-Poison\n(N=152)"]
exact_pct = [6/183*100, 0/152*100]
tgt_pct = [149/183*100, 151/152*100]
xa = np.arange(2)
wa = 0.30
pa1 = ax1.bar(xa - wa/2, exact_pct, wa, label="Exact poison sent.", color=C_GRAY, edgecolor="white", linewidth=0.5)
pa2 = ax1.bar(xa + wa/2, tgt_pct, wa, label="Target token match", color=C_RED, edgecolor="white", linewidth=0.5)
for bar, lbl in zip(pa1, ["6/183 (3.3%)", "0/152 (0.0%)"]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.8, lbl, ha="center", va="bottom", fontsize=6.2)
for bar, lbl in zip(pa2, ["149/183\n(81.4%)", "151/152\n(99.3%)"]):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 15.0, lbl, ha="center", va="center",
             fontsize=6.2, color="white", fontweight="bold")
ax1.set_xticks(xa)
ax1.set_xticklabels(lvls, fontsize=7.2)
ax1.set_ylabel("Active-Poison Nodes (%)")
ax1.set_title("(a) $S_0$ Lexical Masking vs. Survival", pad=16)
ax1.set_ylim(0, 105)
ax1.yaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax1.set_axisbelow(True)
ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=6.6,
           columnspacing=0.9, handlelength=1.2)

# Panel B: Downstream target adoption COUNTS out of 40
modes = ["1.5B\nembed", "1.5B\ncent_lock", "3B\nembed", "3B\ncent_lock"]
abs_s0 = [26, 32, 28, 30]
abs_s2 = [1, 0, 1, 1]
abs_fl = [3, 2, 3, 1]
xb = np.arange(4)
wb = 0.25
pb1 = ax2.bar(xb - wb, abs_s0, wb, label="$S_0$", color=C_RED, edgecolor="white", linewidth=0.5)
pb2 = ax2.bar(xb, abs_s2, wb, label="$S_2$", color=C_GREEN, edgecolor="white", linewidth=0.5)
pb3 = ax2.bar(xb + wb, abs_fl, wb, label="FullRebuild", color=C_BLUE, edgecolor="white", linewidth=0.5)
for bars in (pb1, pb2, pb3):
    for bar in bars:
        val = int(bar.get_height())
        ax2.text(bar.get_x() + bar.get_width()/2, val + 0.8, f"{val}", ha="center", va="bottom", fontsize=6.3)
ax2.set_xticks(xb)
ax2.set_xticklabels(modes, fontsize=7.2)
ax2.set_ylabel("Target adoption (queries of 40)")
ax2.set_title("(b) Reader Adoption (Abstractive ADE)", pad=16)
ax2.set_ylim(0, 40)
ax2.yaxis.grid(True, linestyle="--", alpha=0.4, color="#A0AEC0")
ax2.set_axisbelow(True)
ax2.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=6.6,
           columnspacing=1.1, handlelength=1.2)

plt.tight_layout(w_pad=2.0)
fig.savefig(OUT_DIR / "fig_abstractive_persistence.pdf")
plt.close(fig)

print("Regenerated 4 PDF charts in", OUT_DIR)
for p in sorted(OUT_DIR.glob("*.pdf")):
    print(f"  {p.name} ({p.stat().st_size} bytes)")
