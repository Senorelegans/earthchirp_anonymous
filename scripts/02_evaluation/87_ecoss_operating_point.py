#!/usr/bin/env python3
"""
87_ecoss_operating_point.py — pick a defensible operating point for the §3.3 ECOSoundSet morphospecies result on
the full re-downloaded insect set: per-threshold NMI/ARI/AMI/purity/#clusters, plus the threshold where #clusters
is closest to the true species count. Labels reconstructed from CSV (now aligned: 2285 == cache). USAGE: python3 87_ecoss_operating_point.py
"""
import glob, os, numpy as np, pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, \
    adjusted_mutual_info_score as ami

SEG = "./data/ecosoundset"; INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)

have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False)
d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"fn": fn, "sp": sp, "rec": fn2rec[fn]})
sel = pd.DataFrame(rows); E = np.load(f"{SEG}/fewshot_emb.npy")
ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), l2(E[ok])
first = sel.drop_duplicates(["rec", "sp"]).index.values   # one clip per (recording, species)
sel, E = sel.iloc[first].reset_index(drop=True), E[first]
y = pd.Categorical(sel.sp).codes; K = len(set(y))
print(f"  {len(E)} clips (one per recording-species), {K} true species\n", flush=True)
print(f"  {'thr':>4} {'clusters':>8} {'NMI':>5} {'ARI':>5} {'AMI':>5} {'purity':>6}", flush=True)
best = None
for t in np.linspace(0.2, 0.9, 15):
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(E)
    k = len(set(cl))
    pur = pd.DataFrame({"c": cl, "y": y}).groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(y)
    row = (t, k, nmi(y, cl), ari(y, cl), ami(y, cl), pur)
    print(f"  {t:4.2f} {k:8d} {row[2]:5.2f} {row[3]:5.2f} {row[4]:5.2f} {pur:6.2f}", flush=True)
    if best is None or abs(k - K) < abs(best[1] - K): best = row
# also k = true K exactly
clk = AgglomerativeClustering(n_clusters=K, metric="cosine", linkage="average").fit_predict(E)
purk = pd.DataFrame({"c": clk, "y": y}).groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(y)
print(f"\n  nearest-#clusters-to-true-K operating point: thr {best[0]:.2f}, {best[1]} clusters -> NMI {best[2]:.2f} ARI {best[3]:.2f} AMI {best[4]:.2f} purity {best[5]:.2f}", flush=True)
print(f"  forced k = {K}: NMI {nmi(y, clk):.2f}  ARI {ari(y, clk):.2f}  AMI {ami(y, clk):.2f}  purity {purk:.2f}", flush=True)
