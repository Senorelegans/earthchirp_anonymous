#!/usr/bin/env python3
"""
59_fig_urban_outgroup.py — Figure 2 (manuscript), the EarthChirp anthropogenic-noise finding. Writes
fig2_drone_robustness.png into the manuscript figures directory.
(A) max-cosine-to-insect score by sound class on ESC-50 — shows urban/mechanical noise overlaps insects
    (the residual failure mode) while animal biophony separates cleanly;
(B) insect-vs-urban AUROC BEFORE (insect-only) vs AFTER adding a training-free urban+geophony outgroup prototype,
    with the operating-point retention/rejection rates.
Reuses cached ESC-50 embeddings from 58_outgroup_reject.py. USAGE: python3 59_fig_urban_outgroup.py
"""
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ESC = "./data/esc50"; RL = "./data/insect_global/global"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
TIER = {"crickets": "insect", "insects": "insect",
        "chirping_birds": "biophony", "crow": "biophony", "hen": "biophony", "rooster": "biophony", "frog": "biophony",
        "cat": "biophony", "dog": "biophony", "cow": "biophony", "pig": "biophony", "sheep": "biophony",
        "rain": "geophony", "wind": "geophony", "sea_waves": "geophony", "thunderstorm": "geophony", "crackling_fire": "geophony"}
tier_of = lambda c: TIER.get(c, "urban")

E = np.load(f"{ESC}/og_esc50_emb.npy"); keep = np.load(f"{ESC}/og_esc50_keep.npy")
E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)
meta = pd.read_csv(glob.glob(f"{ESC}/**/esc50.csv", recursive=True)[0]).iloc[keep].reset_index(drop=True)
meta["tier"] = meta.category.map(tier_of)
P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
Pins = P[pidx.level.isin(["species", "genus"]).to_numpy()]
ins_cos = (E @ Pins.T).max(1)

# rebuild urban/geo prototypes on a train half (seed 0, same as script 58)
rng = np.random.RandomState(0)
def split(t):
    idx = np.where(meta.tier.values == t)[0]; rng.shuffle(idx); h = len(idx) // 2; return idx[:h], idx[h:]
urb_tr, urb_te = split("urban"); geo_tr, geo_te = split("geophony")
pu = E[urb_tr].mean(0); pu /= np.linalg.norm(pu); pg = E[geo_tr].mean(0); pg /= np.linalg.norm(pg)
Pout = np.vstack([pu, pg]); out_cos = (E @ Pout.T).max(1); margin = ins_cos - out_cos
pos = np.where(meta.tier.values == "insect")[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.9))
# A) score distributions
order = ["insect", "urban", "geophony", "biophony"]
col = {"insect": "#264653", "urban": "#e76f51", "geophony": "#8a6d9b", "biophony": "#457b9d"}
for i, t in enumerate(order):
    s = ins_cos[meta.tier.values == t]
    ax1.scatter(np.full(len(s), i) + rng.uniform(-.12, .12, len(s)), s, s=7, alpha=.45, c=col[t], edgecolors="none")
    ax1.hlines(np.median(s), i - .25, i + .25, color="k", lw=2)
ax1.set_xticks(range(4)); ax1.set_xticklabels(["insect\n(target)", "urban/\nmechanical", "geophony", "animal\nbiophony"], fontsize=9)
ax1.set_ylabel("max cosine to insect prototypes", fontsize=10)
ax1.text(-0.07, 1.04, "(a)", transform=ax1.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
ax1.axhline(np.median(ins_cos[pos]), ls=":", c="#264653", lw=1, alpha=.6)

# B) before/after AUROC
auc_before = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(urb_te))], np.r_[ins_cos[pos], ins_cos[urb_te]])
auc_after = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(urb_te))], np.r_[margin[pos], margin[urb_te]])
bars = ax2.bar(["BEFORE\n(insect-only)", "AFTER\n(+urban outgroup)"], [100*auc_before, 100*auc_after],
               color=["#bbb", "#264653"], width=.55)
for b, v in zip(bars, [auc_before, auc_after]):
    ax2.text(b.get_x() + b.get_width() / 2, 100*v + 1, f"{100*v:.0f}%", ha="center", fontsize=12, fontweight="bold")
ax2.set_ylim(50, 102); ax2.set_ylabel("AUROC, insect vs. urban noise (%)", fontsize=10)
ax2.text(-0.07, 1.04, "(b)", transform=ax2.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
ki = 100 * ((ins_cos[pos] > out_cos[pos]).mean()); kr = 100 * ((ins_cos[urb_te] <= out_cos[urb_te]).mean())
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_drone_robustness.png", dpi=600, bbox_inches="tight")
print(f"  AUROC before {auc_before:.3f} -> after {auc_after:.3f}; insects kept {ki:.0f}%, urban rejected {kr:.0f}%")
print(f"  wrote {OUT}/fig2_drone_robustness.png")
