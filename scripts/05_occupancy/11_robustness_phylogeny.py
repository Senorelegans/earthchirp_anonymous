#!/usr/bin/env python3
"""11_robustness_phylogeny.py — WHY did per-species occupancy trends change between the old run (InsectSet459-mean
prototypes) and the new run (global-library-mean prototypes)? The detector activity is per-species independent
(02_a2o_pilot line ~165: sim = (En @ protos.T).max(0), best window per species -> NOT a winner-take-all argmax),
so library SIZE cannot split detections. The only thing that changes a species' activity is its PROTOTYPE VECTOR.

Test: for each species in BOTH runs, compute (a) Delta occupancy slope (old->new) and (b) the cosine agreement
between its old InsectSet459-mean prototype and its new library-mean prototype. Hypothesis: trend instability
tracks prototype DISAGREEMENT (species whose reference audio differs most between the two corpora flip the most),
NOT acoustic crowding. Also reports nearest-neighbour crowding for comparison, and how many species are detected
in each run. USAGE: python3 11_robustness_phylogeny.py
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

NEW = "./data/a2o_full_v2_a2o_activity.parquet"
OLD = "./data/a2o_full_a2o_activity.parquet"
RL = "./data/insect_global/global"
S459_E = "./data/spec459_perch_emb.npy"
S459_I = "./data/spec459_spec_index.parquet"
OUT = "./data/a2o_full_v2_robustness_phylo.png"
WINTER, SUMMER = {6, 7, 8}, {12, 1, 2, 3}
l2 = lambda v: v / (np.linalg.norm(v) + 1e-9)
norm = lambda n: "_".join([p.capitalize() if i == 0 else p.lower()
                           for i, p in enumerate(str(n).replace("_", " ").split("(")[0].split()[:2])])


def slope_and_occ(parquet):
    d = pd.read_parquet(parquet)
    d["mon"] = d.year_month.str[5:7].astype(int); d["yr"] = d.year_month.str[:4].astype(int)
    sl, detected = {}, 0
    for sp, g in d.groupby("species"):
        w = g[g.mon.isin(WINTER)]
        if not len(w): continue
        thr = np.nanpercentile(w.activity, 95)
        s = g[g.mon.isin(SUMMER)].copy()
        if not len(s): continue
        s["det"] = (s.activity > thr).astype(float)
        if s.det.mean() > 0.02: detected += 1          # species actually detected somewhere
        per_yr = s.groupby(["yr", "site"]).det.mean().reset_index().groupby("yr").det.mean()
        if len(per_yr) >= 4:
            x = per_yr.index.values.astype(float)
            sl[sp] = float(np.polyfit(x - x.mean(), per_yr.values, 1)[0])
    return sl, detected, d.species.nunique()


old, old_det, old_n = slope_and_occ(OLD)
new, new_det, new_n = slope_and_occ(NEW)
common = sorted(set(old) & set(new))
print(f"  species in parquet: OLD {old_n} | NEW {new_n}")
print(f"  species DETECTED (summer det-rate >2%): OLD {old_det} | NEW {new_det}")
print(f"  species with a fittable slope in BOTH runs: {len(common)}\n")

# new library prototypes
P = np.load(f"{RL}_reflib_protos.npy"); idx = pd.read_parquet(f"{RL}_reflib_index.parquet")
m = (idx.level == "species").values
names = np.array([norm(n) for n in idx.name.values[m]])
Pnew = np.stack([l2(v) for v in P[m]]); inew = {n: i for i, n in enumerate(names)}
# old InsectSet459 prototypes (mean-pool per species)
E459 = np.load(S459_E); i459 = pd.read_parquet(S459_I)
sp459 = i459.species.map(norm).to_numpy()
Pold = {}
for sp in set(sp459):
    mk = sp459 == sp
    if mk.sum(): Pold[sp] = l2(E459[mk].mean(0))


def proto_agree(sp):
    if sp in Pold and sp in inew: return float(Pold[sp] @ Pnew[inew[sp]])
    return np.nan


def nn_cos(sp):
    i = inew.get(sp)
    if i is None: return np.nan
    s = Pnew @ Pnew[i]; s[i] = -1; return float(s.max())


df = pd.DataFrame([{"species": sp, "old_slope": old[sp], "new_slope": new[sp], "d": new[sp] - old[sp],
                    "proto_agree": proto_agree(sp), "nn_cos": nn_cos(sp)} for sp in common])
df["absd"] = df.d.abs(); df["proto_disagree"] = 1 - df.proto_agree
df = df.sort_values("absd", ascending=False)
print(df.round(4).to_string(index=False))
print("\n  Spearman |Δslope| vs prototype DISAGREEMENT (1-cos old,new):",
      [round(v, 3) for v in spearmanr(df.absd, df.proto_disagree, nan_policy="omit")])
print("  Spearman |Δslope| vs nearest-neighbour crowding         :",
      [round(v, 3) for v in spearmanr(df.absd, df.nn_cos, nan_policy="omit")])

fig, ax = plt.subplots(figsize=(7.5, 5.5))
sc = ax.scatter(df.proto_disagree, df.absd, s=45, c=df.nn_cos, cmap="viridis")
for _, r in df.iterrows():
    if pd.notna(r.proto_disagree): ax.annotate(r.species.replace("_", " ")[:16], (r.proto_disagree, r.absd), fontsize=6.5, alpha=.8)
ax.set_xlabel("prototype disagreement  1 - cos(InsectSet459-mean, library-mean)")
ax.set_ylabel("|Δ occupancy slope|  (old → new prototypes)")
ax.set_title("Trend instability is driven by prototype-vector change, not library size")
plt.colorbar(sc, label="nearest-neighbour cosine (crowding)"); fig.tight_layout(); fig.savefig(OUT, dpi=200)
print(f"\n  wrote {OUT}")
