#!/usr/bin/env python3
"""
70_fig_library.py — Fig 1: (A) the EarthChirp pipeline schematic — audio -> frozen Perch embedding -> nearest
prototype -> confidence gate -> named species / morphospecies / non-insect reject; (B) the reference library
composition (2,012 species by taxonomic group and by contributing source).
USAGE: python3 70_fig_library.py
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUTD = "figures"
d = pd.read_parquet("./data/insect_global/global_index.parquet")
# one cricket (Cycloptilum trigonipalpum) came from SINA labelled only at class level ("Insecta");
# its whole genus is Orthoptera, so fold it in to keep the two-group split summing to 2,012
d.loc[d.group == "Insecta", "group"] = "Orthoptera"
grp = d.drop_duplicates("species").group.value_counts()
src = d.groupby("species").source.agg(lambda x: x.iloc[0]).value_counts()
SRCN = {"lib": "GBIF", "xc_netnew": "Xeno-canto", "sina": "SINA", "insectsingers": "InsectSingers"}

fig = plt.figure(figsize=(11, 5.2)); gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1])

# (A) schematic — top-down flow, fanning out to three outcomes across the bottom
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.text(-0.07, 1.04, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=c, ec="#444", lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color="#555", lw=1.3))
# main vertical chain, centred at x=5
box(3.7, 8.3, 2.6, 1.2, "5-s audio window", "#eef")
box(3.5, 6.2, 3.0, 1.2, "frozen Perch 2.0\n(1536-d embedding)", "#dff0ea")
box(3.5, 4.1, 3.0, 1.2, "nearest prototype\n+ confidence gate", "#fde9d9")
arrow(5.0, 8.3, 5.0, 7.4); arrow(5.0, 6.2, 5.0, 5.3)
# three outcome leaves across the bottom
box(0.45, 0.6, 2.3, 1.2, "named\nspecies", "#cdebd6")
box(3.85, 0.6, 2.3, 1.2, "morphospecies\n+ placement", "#cfe3f2")
box(7.25, 0.6, 2.3, 1.2, "non-insect\nreject", "#eee")
# fan out from just below the gate, leaving a small gap; labels ride along each branch
arrow(5.0, 3.85, 1.6, 2.15); arrow(5.0, 3.85, 5.0, 2.0); arrow(5.0, 3.85, 8.4, 2.15)
ax.text(3.15, 3.28, "strong match", fontsize=7, color="#2a8a78", style="italic", ha="center", va="center", rotation=27)
ax.text(5.0, 2.95, "weak match", fontsize=7, color="#3a6ea5", style="italic", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
ax.text(6.9, 3.2, "noise / biophony", fontsize=7, color="#888", style="italic", ha="center", va="center", rotation=-27)

# (B) library composition — two full-height stacked bars (same 2,012-species total, two decompositions)
ax2 = fig.add_subplot(gs[1])
ax2.text(-0.07, 1.04, "(b)", transform=ax2.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
X_TAX, X_SRC = 0.0, 1.0; W = .6

# left bar: stacked by taxonomic group
grpk = [("Orthoptera", "#2a9d8f"), ("Cicadidae", "#e08214")]
bot = 0; tax_handles = []
for name, c in grpk:
    v = int(grp.get(name, 0))
    h = ax2.bar(X_TAX, v, bottom=bot, color=c, width=W, label=f"{name} ({v})"); bot += v
    tax_handles.append(h)

# right bar: stacked by contributing source
bot = 0; cols = ["#457b9d", "#5fa8d3", "#a8dadc", "#cde7d6"]; src_handles = []
for k, c in zip(["lib", "xc_netnew", "sina", "insectsingers"], cols):
    v = int(src.get(k, 0))
    h = ax2.bar(X_SRC, v, bottom=bot, color=c, width=W, label=f"{SRCN[k]} ({v})"); bot += v
    src_handles.append(h)

ax2.set_ylim(0, 2620); ax2.set_xlim(-0.55, 1.55); ax2.set_xticks([X_TAX, X_SRC])
ax2.set_xticklabels(["by taxonomic\ngroup", "by contributing\nsource"], fontsize=8.5)
ax2.set_ylabel("number of species", fontsize=9)
# legends ordered smallest-at-top -> largest-at-bottom, matching each bar's visual stack
leg1 = ax2.legend(handles=tax_handles[::-1], fontsize=7.5, loc="upper left", framealpha=.9, title="taxonomic group", title_fontsize=7.5)
ax2.add_artist(leg1)
ax2.legend(handles=src_handles[::-1], fontsize=7.5, loc="upper right", framealpha=.9, title="contributing source", title_fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUTD}/fig1_system_library.png", dpi=600)
print(f"  groups {dict(grp)}  sources {dict(src)}; wrote fig1_system_library.png")
