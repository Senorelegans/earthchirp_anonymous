#!/usr/bin/env python3
"""
93_bat_cluster_ci.py — 95% CIs for the Supplementary S2 bat morphospecies clustering metrics (NMI/ARI/AMI) under
time-expansion x8 (reviewer round-2, concern 4: the bat clustering numbers were point estimates on small samples).
Replicates the S2 operating point exactly (the same procedure as the now-retired 84_rigor_stats.py: sweep the
agglomerative cosine-distance threshold over linspace(0.05, 1.5, 28) and report at the NMI-maximizing threshold),
then adds a leave-one-RECORDING-out jackknife for the CIs. The resampling unit is the recording, the independence
unit already used for the S2 reject-AUROC CIs (each bat clip comes from a separate recording); leave-one-species-out
is too aggressive on these tiny species counts (9-10 species) and yields a degenerate interval, whereas the
recording-level jackknife is stable and consistent with the rest of the table. Reuses 82's cache. This is the
canonical source for the S2 bat cluster numbers. USAGE: python3 93_bat_cluster_ci.py
"""
import numpy as np, pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, \
    adjusted_mutual_info_score as ami

BATS = "./data/datasets/bats"
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)

z = np.load(f"{BATS}/bat_openset_full_cache.npz", allow_pickle=True)
Ete, code, corpus, rec = l2(z["Ete"]), z["code"], z["corpus"], z["rec"]
species = sorted(set(code[(corpus == "nabat") & (code != "NOISE")]))
novel = set(species[::3])
GROUPS = {"in-fauna novel (NABat)": np.isin(code, list(novel)),
          "cross-corpus (MORCEGOTECA)": corpus == "morceg"}


def cluster_stats(E, y):
    """S2 operating point: agglomerative sweep, report metrics at the NMI-maximizing threshold."""
    best = (-1, None)
    for t in np.linspace(0.05, 1.5, 28):
        try:
            cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                         distance_threshold=t).fit_predict(E)
        except Exception:
            continue
        if 1 < len(set(cl)) < len(E) * 0.95:
            s = nmi(y, cl)
            if s > best[0]: best = (s, cl)
    cl = best[1]
    return {"NMI": nmi(y, cl), "ARI": ari(y, cl), "AMI": ami(y, cl), "k": len(set(cl))}


for gname, mask in GROUPS.items():
    idx = np.where(mask)[0]; E = Ete[idx]; y = code[idx]; rc = rec[idx]
    base = cluster_stats(E, y)
    recs = np.unique(rc); K = len(recs); nsp = len(np.unique(y))
    jack = {m: [] for m in ("NMI", "ARI", "AMI")}
    for r in recs:                                  # leave-one-recording-out (independence unit)
        keep = rc != r
        mj = cluster_stats(E[keep], y[keep])
        for m in jack: jack[m].append(mj[m])
    print(f"\n  {gname}: {len(idx)} clips, {K} recordings, {nsp} species, TE x8, {base['k']} clusters (NMI-max threshold)", flush=True)
    for m in ("NMI", "ARI", "AMI"):
        th = np.array(jack[m]); se = np.sqrt((K - 1) / K * np.sum((th - th.mean()) ** 2))
        lo, hi = base[m] - 1.96 * se, base[m] + 1.96 * se
        print(f"    {m:>4}: {base[m]:.2f}  95% CI [{lo:.2f}, {hi:.2f}]  (jackknife SE {se:.3f})", flush=True)
