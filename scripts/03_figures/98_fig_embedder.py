#!/usr/bin/env python3
"""
98_fig_embedder.py — Supplementary Figure: embedder ablation (Perch 2.0 vs AVES) on ECOSoundSet, the clean venue
that postdates both encoders (numbers from 97_embedder_comparison.py, recording-disjoint, one clip per
recording-species). Two fair metrics: recording-disjoint nearest-centroid species accuracy, and morphospecies
clustering AMI forced to the true number of clusters (so over-segmentation cannot confound the comparison).
USAGE: python3 98_fig_embedder.py
"""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np

OUTD = "figures"
groups = ["nearest-centroid\nspecies accuracy", "morphospecies\nclustering AMI"]
perch = [59, 43]; aves = [19, 17]   # % (AMI x100); from 97_embedder_comparison.py
x = np.arange(len(groups)); w = 0.36
fig, ax = plt.subplots(figsize=(5.2, 4.3))
b1 = ax.bar(x - w/2, perch, w, label="Perch 2.0 (1536-d)", color="#264653")
b2 = ax.bar(x + w/2, aves, w, label="AVES (768-d)", color="#bdbdbd")
for bars, vals in ((b1, perch), (b2, aves)):
    for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold")
ax.axhline(1.0, ls=":", c="#aaa", lw=1); ax.text(1.45, 2.5, "ID chance (~1%)", fontsize=7, c="#999", ha="right")
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9); ax.set_ylim(0, 70)
ax.set_ylabel("score (%)", fontsize=10); ax.legend(fontsize=9, loc="upper right")
ax.set_title("Frozen Perch separates insects far better than AVES\n(ECOSoundSet, 104 species)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUTD}/figS1_embedder.png", dpi=600); print("wrote figS1_embedder.png")
