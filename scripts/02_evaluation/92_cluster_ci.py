#!/usr/bin/env python3
"""
92_cluster_ci.py — 95% CIs for the §3.3 ECOSoundSet morphospecies clustering metrics (NMI/ARI/AMI/purity)
at the fixed cosine-distance cutoff 0.40 (reviewer round-2, concern 4: clustering numbers had no uncertainty).
The resampling unit is the SPECIES, not the clip: resampling clips with replacement inflates clustering
agreement (a duplicated clip lands in the same true-species and the same cluster), so we use a
leave-one-species-out jackknife. For each of the K species we drop all its clips, re-cluster the remainder at
the same 0.40 cutoff, and recompute each metric; the jackknife SE gives a 95% CI that reflects species-level
sampling variability and is centred on the full-data estimate. Reuses 60's cached embeddings.
USAGE: python3 92_cluster_ci.py
"""
import glob, os, numpy as np, pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, \
    adjusted_mutual_info_score as ami

SEG = "./data/ecosoundset"; INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
THR = 0.40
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
y = pd.Categorical(sel.sp).codes; n = len(y)

cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                             distance_threshold=THR).fit_predict(E)
def purity(yt, cp):
    df = pd.DataFrame({"c": cp, "y": yt}); return df.groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(df)

def metrics(yt, cp):
    return {"NMI": nmi(yt, cp), "ARI": ari(yt, cp), "AMI": ami(yt, cp), "purity": purity(yt, cp)}

base = metrics(y, cl)
species = np.unique(y); K = len(species)
jack = {k: [] for k in base}
for s in species:                                  # leave-one-species-out
    m = y != s
    clj = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=THR).fit_predict(E[m])
    mj = metrics(y[m], clj)
    for k in base: jack[k].append(mj[k])

print(f"  ECOSoundSet morphospecies, {n} clips, {K} species, cutoff {THR}, leave-one-species-out jackknife", flush=True)
for k in ["NMI", "purity", "AMI", "ARI"]:
    th = np.array(jack[k]); thbar = th.mean()
    se = np.sqrt((K - 1) / K * np.sum((th - thbar) ** 2))   # delete-one jackknife SE
    lo, hi = base[k] - 1.96 * se, base[k] + 1.96 * se
    print(f"  {k:>6}: {base[k]:.2f}  95% CI [{lo:.2f}, {hi:.2f}]  (jackknife SE {se:.3f})", flush=True)
