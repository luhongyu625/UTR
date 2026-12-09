"""Generate DANDI 001701 results figure for AAAI paper.
Three panels + robustness table:
  A: Rebind index (Delta_rho_diff) by Phase x Region
  B: Per-subject NMTS-MTS differences (MEC vs HPC)
  C: H(T) transfer entropy
  D: Robustness checks table
"""

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JSON_PATH = "D:/学术之路/UTR/pilot_outputs/combined_stats_v23.json"
OUTDIR = "D:/学术之路/UTR/outputs/figures"
os.makedirs(OUTDIR, exist_ok=True)

with open(JSON_PATH) as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.8, "legend.frameon": False,
})

MEC_COLOR = "#1b9e77"
HPC_COLOR = "#d95f02"

fig = plt.figure(figsize=(13, 4))
gs = fig.add_gridspec(1, 4, width_ratios=[3, 3, 2, 3])

# ── Panel A: Rebind index by Phase x Region ─────────────────
ax = fig.add_subplot(gs[0])
cc = data["mixed_effects_cc"]["by_cell"]

labels = ["MTS\nHPC", "MTS\nMEC", "NMTS\nHPC", "NMTS\nMEC"]
means = [cc["MTS_HPC"]["mean"], cc["MTS_MEC"]["mean"],
         cc["NMTS_HPC"]["mean"], cc["NMTS_MEC"]["mean"]]
sems = [cc["MTS_HPC"]["sem"], cc["MTS_MEC"]["sem"],
        cc["NMTS_HPC"]["sem"], cc["NMTS_MEC"]["sem"]]
colors_a = [HPC_COLOR, MEC_COLOR, HPC_COLOR, MEC_COLOR]
alphas = [0.5, 0.5, 0.9, 0.9]

x = np.arange(4)
bars = ax.bar(x, means, yerr=sems, color=colors_a, capsize=4,
              edgecolor="white", linewidth=0.5, width=0.6)
for bar, a in zip(bars, alphas):
    bar.set_alpha(a)

ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel(r"$\Delta\rho_{\mathrm{diff}}$", fontsize=9)
ax.set_title("A  Rebind index", fontsize=10, fontweight="bold", loc="left")
ax.axvline(1.5, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
ax.text(0.5, 0.02, "MTS", transform=ax.transAxes, ha="center", fontsize=7, alpha=0.5)
ax.text(0.85, 0.02, "NMTS", transform=ax.transAxes, ha="center", fontsize=7, alpha=0.5)
ax.set_ylim(-0.02, 0.18); ax.grid(axis="y", alpha=0.2)

# ── Panel B: Per-subject differences ─────────────────────────
ax = fig.add_subplot(gs[1])
sl = data["subject_level_cc"]
mec_subjects = [d["subject"] for d in sl["subject_diffs"] if d["region"] == "MEC"]
hpc_subjects = [d["subject"] for d in sl["subject_diffs"] if d["region"] == "HPC"]

for i, (subj, d) in enumerate(zip(mec_subjects, sl["mec_diffs"])):
    ax.scatter(i+0.5, d, c=MEC_COLOR, s=60, zorder=3, edgecolors="white", linewidth=0.5)
    ax.annotate(subj[:4], (i+0.5, d), fontsize=5.5, ha="center",
                textcoords="offset points", xytext=(0, 7 if d > 0 else -7))
for i, (subj, d) in enumerate(zip(hpc_subjects, sl["hpc_diffs"])):
    ax.scatter(i+4.5, d, c=HPC_COLOR, s=60, zorder=3, edgecolors="white", linewidth=0.5)
    ax.annotate(subj[:4], (i+4.5, d), fontsize=5.5, ha="center",
                textcoords="offset points", xytext=(0, 7 if d > 0 else -7))

ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
ax.axhline(sl["mec_mean"], 0.03, 0.47, color=MEC_COLOR, linewidth=1.5, linestyle="--")
ax.axhline(sl["hpc_mean"], 0.53, 0.97, color=HPC_COLOR, linewidth=1.5, linestyle="--")
ax.set_xticks([1.5, 5.5]); ax.set_xticklabels(["MEC\n(n=4)", "HPC\n(n=4)"], fontsize=7)
ax.set_ylabel("NMTS \u2212 MTS \u0394\u03c1_diff", fontsize=9)
ax.set_title("B  Per-subject differences", fontsize=10, fontweight="bold", loc="left")
ax.set_xlim(-0.5, 7.5); ax.grid(axis="y", alpha=0.2)

from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([0],[0], marker="o", color="w", markerfacecolor=MEC_COLOR, markersize=7, label="MEC"),
    Line2D([0],[0], marker="o", color="w", markerfacecolor=HPC_COLOR, markersize=7, label="HPC"),
], loc="lower left", fontsize=7, frameon=True, facecolor="white", edgecolor="gray")

# ── Panel C: H(T) transfer entropy ───────────────────────────
ax = fig.add_subplot(gs[2])
ht_labels = ["MTS\nMEC", "NMTS\nMEC", "MTS\nHPC", "NMTS\nHPC"]
ht_vals = [5.09, 5.26, 5.00, 5.32]
ht_colors = [MEC_COLOR, MEC_COLOR, HPC_COLOR, HPC_COLOR]
ht_alphas = [0.5, 0.9, 0.5, 0.9]
x = np.arange(4)
bars = ax.bar(x, ht_vals, color=ht_colors, width=0.55, edgecolor="white", linewidth=0.5)
for bar, a in zip(bars, ht_alphas): bar.set_alpha(a)
ax.set_xticks(x); ax.set_xticklabels(ht_labels, fontsize=6.5)
ax.set_ylabel(r"$H(T)$ (bits)", fontsize=9)
ax.set_ylim(4.8, 5.5); ax.grid(axis="y", alpha=0.2)
ax.set_title("C  Transfer entropy $H(T)$", fontsize=10, fontweight="bold", loc="left")
ax.text(0.98, 0.95, "NMTS > MTS\np = 4.2e\u207b\u2075",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))

# ── Panel D: Robustness table ────────────────────────────────
ax = fig.add_subplot(gs[3]); ax.axis("off")
table_data = [
    ["Test", "\u03b2", "p"],
    ["Phase\u00d7Region (primary)", "\u22120.084", "0.028"],
    ["Drop Franklin + HPC exp", "\u22120.130", "0.016"],
    ["Duration covariate", "\u22120.105", "0.031"],
    ["$H(T)$ NMTS vs MTS", "\u2014", "4.2e\u207b\u2075"],
]
tbl = ax.table(cellText=table_data, cellLoc="center", loc="center",
                colWidths=[0.52, 0.24, 0.24])
tbl.auto_set_font_size(False); tbl.set_fontsize(7); tbl.scale(1.0, 1.5)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("lightgray"); cell.set_linewidth(0.5)
    if r == 0: cell.set_facecolor("#e8e8e8"); cell.set_text_props(weight="bold")
    else: cell.set_facecolor("white")
ax.set_title("D  Robustness", fontsize=10, fontweight="bold", loc="left", pad=15)

# ── Save ─────────────────────────────────────────────────────
plt.tight_layout()
for fmt in ["png", "pdf"]:
    path = os.path.join(OUTDIR, f"fig_dandi_001701.{fmt}")
    fig.savefig(path, dpi=300 if fmt == "png" else None, bbox_inches="tight")
    print(f"Saved: {path}")
print("Done.")
