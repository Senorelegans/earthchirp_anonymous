#!/usr/bin/env python3
"""
99_detection_perspecies.py — characterise insect-versus-not detection across the BREADTH of singing insects, not
just ESC-50's single insect class (crickets). Positives are the 104 ECOSoundSet species (recording-disjoint, one
clip per recording-species, as in §3.3); negatives are the ESC-50 vertebrate-biophony recordings used in §3.2. The
detection score is the max cosine of a clip to the insect library prototypes (species + genus). We report a
per-species reject/detection AUROC (each species' clips versus the shared biophony pool) and its distribution, so a
reviewer sees that detection holds across many species rather than one. Reuses cached embeddings, no re-embedding.
USAGE: python3 99_detection_perspecies.py
"""
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

SEG = "./data/ecosoundset"; ESC = "./data/esc50"
RL = "./data/insect_global/global"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
TIER = {"crickets": "insect", "insects": "insect", "chirping_birds": "bio", "crow": "bio", "hen": "bio",
        "rooster": "bio", "frog": "bio", "cat": "bio", "dog": "bio", "cow": "bio", "pig": "bio", "sheep": "bio"}

# insect library prototypes (species + genus) = the "is this insect-like" anchor
P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
Pins = l2(P[pidx.level.isin(["species", "genus"]).to_numpy()])
insect_score = lambda E: (l2(E) @ Pins.T).max(1)

# positives: recording-disjoint ECOSoundSet clips, one per (recording, species)
have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False); d = d[d.label_category.isin(INSECT)].copy()
d["sp"] = d.label.map(norm); d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"sp": sp, "rec": fn2rec[fn]})
sel = pd.DataFrame(rows); E = np.load(f"{SEG}/fewshot_emb.npy")
ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), E[ok]
first = sel.drop_duplicates(["rec", "sp"]).index.values
sel, E = sel.iloc[first].reset_index(drop=True), E[first]
sp_score = insect_score(E)

# negatives: ESC-50 vertebrate biophony
Eb = np.load(f"{ESC}/og_esc50_emb.npy"); keep = np.load(f"{ESC}/og_esc50_keep.npy")
meta = pd.read_csv(glob.glob(f"{ESC}/**/esc50.csv", recursive=True)[0]).iloc[keep].reset_index(drop=True)
bio = meta.category.map(lambda c: TIER.get(c, "urban")).values == "bio"
neg_score = insect_score(Eb[bio])

# per-species detection AUROC (each species vs the shared biophony pool)
aucs = []
for s in sorted(sel.sp.unique()):
    pos = sp_score[sel.sp.values == s]
    if len(pos) < 3: continue
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg_score))]
    aucs.append(roc_auc_score(y, np.r_[pos, neg_score]))
aucs = np.array(aucs)
pooled = roc_auc_score(np.r_[np.ones(len(sp_score)), np.zeros(len(neg_score))], np.r_[sp_score, neg_score])

print(f"  positives: {len(sel)} clips / {len(aucs)} species | negatives: {bio.sum()} biophony clips", flush=True)
print(f"  POOLED detection AUROC (all species vs biophony): {pooled:.3f}", flush=True)
print(f"  PER-SPECIES AUROC: median {np.median(aucs):.3f}  IQR [{np.percentile(aucs,25):.3f}, {np.percentile(aucs,75):.3f}]  min {aucs.min():.3f}  max {aucs.max():.3f}", flush=True)
for thr in (0.9, 0.8):
    print(f"    species with AUROC >= {thr}: {int((aucs>=thr).sum())}/{len(aucs)} ({100*(aucs>=thr).mean():.0f}%)", flush=True)

# Supplementary Figure S3: per-species detection AUROC distribution
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUTD = "figures"
fig, ax = plt.subplots(figsize=(5.4, 4.1))
aucs_pct = aucs * 100
ax.hist(aucs_pct, bins=np.linspace(85, 100.1, 17), color="#264653", edgecolor="white")
ax.axvline(np.median(aucs_pct), ls="--", c="#e76f51", lw=1.6, label=f"median {np.median(aucs_pct):.1f}%")
ax.set_xlabel("per-species detection AUROC (insect vs biophony, %)", fontsize=10)
ax.set_ylabel("number of species", fontsize=10)
ax.set_title(f"Detection holds across the breadth of singing insects\n({len(aucs)} ECOSoundSet species)", fontsize=10)
ax.legend(fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUTD}/figS2_detection.png", dpi=600); print("  wrote figS2_detection.png", flush=True)
