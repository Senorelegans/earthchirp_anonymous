#!/usr/bin/env python3
"""
66_fig_morphospecies.py — Fig 3: zero-shot morphospecies discovery on INDEPENDENT ECOSoundSet (no leakage).
(A) discovered morphospecies CENTROIDS land beside the known species in the embedding, organised by order
    (placement is clean for Orthoptera, noisier for Cicadidae); t-SNE of species means + morphospecies centroids.
(B) cluster quality vs agglomerative threshold: NMI, purity, and the chance-corrected AMI/ARI.
The species-coloured clip t-SNE (a given for any good FM) is written separately as Supplementary Fig S3.
Reuses 60's cached embeddings. USAGE: python3 66_fig_morphospecies.py
"""
import os, glob, numpy as np, pandas as pd
from sklearn.manifold import TSNE
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, adjusted_mutual_info_score as ami
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEG = "./data/ecosoundset"; CSV = f"{SEG}/annotated_audio_segments.csv"
EMB = f"{SEG}/fewshot_emb.npy"
OUTD = "figures"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN_CLIPS = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)

have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(CSV, low_memory=False); d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN_CLIPS].index)]
fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
spcat = d.drop_duplicates("sp").set_index("sp").label_category.to_dict()
order_of = lambda s: "Cicadidae" if spcat.get(s) == "Hemiptera" else "Orthoptera"
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"fn": fn, "sp": sp, "rec": fn2rec[fn]})
sel = pd.DataFrame(rows); E = np.load(EMB)
ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), l2(E[ok])
first = sel.drop_duplicates(["rec", "sp"]).index.values   # one clip per (recording, species): drops same-species same-recording near-duplicates, keeps co-occurring species (ECOSoundSet recordings are multi-species)
sel, E = sel.iloc[first].reset_index(drop=True), E[first]
y = pd.Categorical(sel.sp).codes; nsp = sel.sp.nunique()

# cluster quality (B) + the morphospecies partition used for the (A) centroids
ths = [0.3, 0.4, 0.5, 0.6, 0.7]; NMI, PUR, ARI, AMI, KC = [], [], [], [], []
for t in ths:
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(E)
    NMI.append(nmi(y, cl)); ARI.append(ari(y, cl)); AMI.append(ami(y, cl)); KC.append(len(set(cl)))
    df = pd.DataFrame({"c": cl, "y": y}); PUR.append(df.groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(df))

# ---- A: morphospecies centroids among the known CLIPS, coloured by order (dense map) ----
corder = np.array([order_of(s) for s in sel.sp.values])
clk = AgglomerativeClustering(n_clusters=nsp, metric="cosine", linkage="average").fit_predict(E)  # one morphospecies per true species count
CEN = np.array([E[clk == c].mean(0) for c in sorted(set(clk))])
Z2 = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(l2(np.vstack([E, CEN])))
Zclip, Zc = Z2[:len(E)], Z2[len(E):]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.5, 5.1))
for o, col, al in [("Orthoptera", "#2a9d8f", .35), ("Cicadidae", "#e08214", .65)]:  # lock taxonomy palette to Fig 1B
    msk = corder == o; axA.scatter(Zclip[msk, 0], Zclip[msk, 1], s=8, c=col, alpha=al, edgecolors="none", label=f"known {o}")
axA.scatter(Zc[:, 0], Zc[:, 1], s=42, marker="X", c="k", edgecolor="w", lw=.5, label="discovered morphospecies")
axA.set_xticks([]); axA.set_yticks([]); axA.legend(fontsize=8, loc="upper right", framealpha=1, edgecolor="#ccc")
axA.text(-0.07, 1.04, "(a)", transform=axA.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")

# 95% CI half-widths at the 0.40 operating point (leave-one-species-out jackknife, script 92)
CI40 = {"NMI": 0.018, "purity": 0.043, "AMI": 0.047, "ARI": 0.047}; i40 = ths.index(0.4)
axB.axvline(0.4, ls="--", c="#bbb", lw=1, zorder=0)
for arr, col, mk, lab, key in [(NMI, "#2a9d8f", "o", "NMI", "NMI"), (PUR, "#457b9d", "s", "purity", "purity"),
                               (AMI, "#e76f51", "^", "AMI (chance-corr.)", "AMI"), (ARI, "#999", "v", "ARI (chance-corr.)", "ARI")]:
    axB.plot(ths, arr, "-", marker=mk, c=col, lw=2, label=lab)
    axB.errorbar(0.4, arr[i40], yerr=CI40[key], fmt="none", ecolor=col, capsize=3, capthick=1.3, lw=1.3, zorder=5)
axB.text(0.405, 0.04, "operating\npoint", fontsize=6.5, c="#888")
axB.set_xlabel("agglomerative distance threshold (cosine)", fontsize=10); axB.set_ylabel("score", fontsize=10)
axB.set_ylim(0, 1); axB.legend(fontsize=8); axB.grid(alpha=.25)
axB.text(-0.07, 1.04, "(b)", transform=axB.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
fig.tight_layout(); fig.savefig(f"{OUTD}/fig3_morphospecies.png", dpi=600, bbox_inches="tight")

# ---- Supplementary S1: species-coloured clip t-SNE (a given for a good FM) ----
Z = TSNE(n_components=2, perplexity=25, init="pca", random_state=0).fit_transform(E)
figS, axS = plt.subplots(figsize=(5.6, 4.7))
cmap = plt.cm.gist_ncar(np.linspace(0, 1, nsp))
axS.scatter(Z[:, 0], Z[:, 1], c=cmap[y], s=10, alpha=.75, edgecolors="none"); axS.set_xticks([]); axS.set_yticks([])
axS.set_title(f"Frozen-Perch embeddings of insect clips cluster by species\n({nsp} species, {len(sel)} clips, independent ECOSoundSet)", fontsize=9)
figS.tight_layout(); figS.savefig(f"{OUTD}/figS3_species_tsne.png", dpi=600)

print(f"  RIGOR: {nsp} species, {len(sel)} clips | NMI {min(NMI):.2f}-{max(NMI):.2f} | ARI {min(ARI):.2f}-{max(ARI):.2f} | AMI {min(AMI):.2f}-{max(AMI):.2f} | purity {min(PUR):.2f}-{max(PUR):.2f} | clusters {min(KC)}-{max(KC)}; wrote fig3_morphospecies.png + figS3_species_tsne.png", flush=True)
