#!/usr/bin/env python3
"""
67_fig_birdnet.py — Fig 5: EarthChirp vs the incumbent (BirdNET) on BirdWeather, framed as DEPLOYMENT MOTIVATION
(not an ID-accuracy benchmark; BirdNET's insect vocabulary is too small for that).
(A) insect-species coverage: BirdNET ~35 vs EarthChirp 2,012 (linear scale).
(B) on BirdWeather clips: EarthChirp recall on BirdNET's own insect detections, recovered-signal in clips BirdNET
    binned as "bird", and false-positive rate on off-season controls.
USAGE: python3 67_fig_birdnet.py
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BW = "./data/birdweather/bw_score_scored.parquet"
OUTD = "figures"
d = pd.read_parquet(BW); tau = 0.302
pos = (d[d.set == "positive_insect"].score > tau).mean() * 100
bre = (d[d.set == "breadth_bird_inseason"].score > tau).mean() * 100
neg = (d[d.set == "negative_bird_offseason"].score > tau).mean() * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.1))
ax1.bar(["BirdNET", "EarthChirp"], [35, 2012], color=["#bbb", "#264653"], width=.55)
ax1.set_ylabel("insect species in vocabulary", fontsize=10)
for i, v in enumerate([35, 2012]): ax1.text(i, v + 45, f"~{v}" if i == 0 else f"{v}", ha="center", fontsize=12, fontweight="bold")
ax1.text(-0.07, 1.04, "(a)", transform=ax1.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
ax1.set_ylim(0, 2250)

bars = ax2.bar(["recall\n(BirdNET insect\ndetections)", "recovered\n(insects in\n'bird' clips)", "false-pos\n(off-season\ncontrol)"],
               [pos, bre, neg], color=["#264653", "#5fa8d3", "#e76f51"], width=.6)
for b, v in zip(bars, [pos, bre, neg]):
    ax2.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
ax2.set_ylim(0, 110); ax2.set_ylabel("% of clips", fontsize=10)
ax2.text(-0.07, 1.04, "(b)", transform=ax2.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
fig.tight_layout(); fig.savefig(f"{OUTD}/fig5_birdnet.png", dpi=600, bbox_inches="tight")
print(f"  recall {pos:.0f}%, recovered {bre:.0f}%, FP {neg:.0f}%; wrote fig5_birdnet.png")
