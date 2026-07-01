#!/usr/bin/env python3
"""
102_crosssite_decompose.py — what drives the cross-site few-shot naming loss (same-site ~65% vs cross-site ~39%)?
Equipment, or biology (temperature)? Reuses the cached recording-disjoint embeddings + recording_metadata.

At a fixed K, build the local few-shot prototypes and, for the held-out test clips, ask:
  (1) RECORDER (equipment): same-recorder vs different-recorder accuracy, and the same split WITHIN cross-site
      clips (does matched equipment recover cross-site naming, i.e. is the loss equipment?);
  (2) TEMPERATURE (biology): among cross-site clips, accuracy vs |temperature(test) - nearest reference temp|.
No re-embedding. USAGE: python3 102_crosssite_decompose.py
"""
import numpy as np, pandas as pd

SEG = "./data/ecosoundset"
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)
E = l2(np.load(f"{SEG}/fewshot_scaling_emb.npy"))
idx = pd.read_parquet(f"{SEG}/fewshot_scaling_idx.parquet").reset_index(drop=True)
m = pd.read_csv(f"{SEG}/recording_metadata.csv", low_memory=False)
def site_of(r):
    for c in ("commune", "region"):
        v = r.get(c)
        if isinstance(v, str) and v.strip(): return f"{r.get('country_code','')}/{v.strip()}"
    return None
m["site"] = m.apply(site_of, axis=1)
rid = m.recording_id.astype(str)
rec2site = dict(zip(rid, m.site)); rec2rec = dict(zip(rid, m.recorder.astype(str))); rec2t = dict(zip(rid, m.air_temperature))
idx["site"] = idx.rec.map(rec2site); idx["recorder"] = idx.rec.map(rec2rec); idx["temp"] = idx.rec.map(rec2t)
idx = idx[idx.site.notna()].reset_index(drop=True); E = l2(np.load(f"{SEG}/fewshot_scaling_emb.npy"))
ok = pd.read_parquet(f"{SEG}/fewshot_scaling_idx.parquet").rec.map(rec2site).notna().to_numpy()
E = E[ok]
species = sorted(idx.sp.unique())

K, N_TEST, SEEDS = 10, 8, 5
res = {"same_rec": [], "diff_rec": [], "x_same_rec": [], "x_diff_rec": []}
temp_close, temp_far = [], []
for seed in range(SEEDS):
    rng = np.random.RandomState(300 + seed)
    protos, pn, refsite, refrec, reftemp, tests = [], [], {}, {}, {}, []
    for s in species:
        g = idx[idx.sp == s]; recs = list(g.rec.unique()); rng.shuffle(recs)
        if len(recs) < N_TEST + 1: continue
        test_recs = recs[:N_TEST]; ref_recs = recs[N_TEST:N_TEST + K]
        ridx = g[g.rec.isin(ref_recs)].index.to_numpy()
        protos.append(l2(E[ridx].mean(0))); pn.append(s)
        rr = g[g.rec.isin(ref_recs)]
        refsite[s] = set(rr.site); refrec[s] = set(rr.recorder); reftemp[s] = rr.temp.dropna().to_numpy()
        for r in test_recs:
            row = g[g.rec == r].iloc[0]; tests.append((row.name, s, row.site, row.recorder, row.temp))
    P = np.stack(protos); pn = np.array(pn)
    ti = np.array([t[0] for t in tests])
    pred = pn[(E[ti] @ P.T).argmax(1)]
    for j, (ix, s, st, rc, tp) in enumerate(tests):
        ok_ = (pred[j] == s)
        same_site = st in refsite[s]; same_rec = rc in refrec[s]
        (res["same_rec"] if same_rec else res["diff_rec"]).append(ok_)
        if not same_site:                                  # decompose the cross-site loss by equipment
            (res["x_same_rec"] if same_rec else res["x_diff_rec"]).append(ok_)
            if len(reftemp[s]) and not np.isnan(tp):       # ...and by temperature gap
                dmin = float(np.min(np.abs(reftemp[s] - tp)))
                (temp_close if dmin <= 5 else temp_far).append(ok_)
pct = lambda a: (100 * np.mean(a), len(a))
print(f"  K={K}", flush=True)
print(f"  RECORDER (all clips): same-recorder {pct(res['same_rec'])[0]:.1f}% (n={pct(res['same_rec'])[1]})  | "
      f"diff-recorder {pct(res['diff_rec'])[0]:.1f}% (n={pct(res['diff_rec'])[1]})", flush=True)
print(f"  WITHIN cross-site: same-recorder {pct(res['x_same_rec'])[0]:.1f}% (n={pct(res['x_same_rec'])[1]})  | "
      f"diff-recorder {pct(res['x_diff_rec'])[0]:.1f}% (n={pct(res['x_diff_rec'])[1]})", flush=True)
print(f"  TEMPERATURE (cross-site): |dT|<=5C {pct(temp_close)[0]:.1f}% (n={pct(temp_close)[1]})  | "
      f"|dT|>5C {pct(temp_far)[0]:.1f}% (n={pct(temp_far)[1]})", flush=True)
