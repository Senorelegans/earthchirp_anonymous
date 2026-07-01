#!/usr/bin/env python3
"""
101_fewshot_site.py — is the ~58% few-shot naming plateau a CROSS-SITE penalty? Does within-site reference data
recover naming above 58%?

ECOSoundSet's recording_metadata.csv carries location (commune/region/lat-long), so every clip gets a site label.
Reusing the cached recording-disjoint embeddings (100_fewshot_scaling.py: one clip per recording), at each K we
build the standard local few-shot prototypes (K reference recordings per species) and PARTITION the held-out test
clips by whether that species' reference set already contains a clip from the SAME site:
  * "same-site"  -> a reference recording exists from the test clip's site (matched conditions),
  * "cross-site" -> no reference from that site (the deployment between-site shift).
Both partitions are recording-disjoint (reference and test are always different recordings). Reporting the K-
recovery curve for each tells us whether naming within a site beats the 58% cross-recording plateau.

No re-embedding (reuses fewshot_scaling_emb.npy). USAGE: python3 101_fewshot_site.py
"""
import numpy as np, pandas as pd

SEG = "./data/ecosoundset"
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)
E = l2(np.load(f"{SEG}/fewshot_scaling_emb.npy"))
idx = pd.read_parquet(f"{SEG}/fewshot_scaling_idx.parquet").reset_index(drop=True)   # cols: fn, sp, rec

m = pd.read_csv(f"{SEG}/recording_metadata.csv", low_memory=False)
def site_of(r):
    for c in ("commune", "region"):
        v = r.get(c)
        if isinstance(v, str) and v.strip():
            return f"{r.get('country_code','')}/{v.strip()}"
    if pd.notna(r.get("latitude")) and pd.notna(r.get("longitude")):
        return f"{round(r['latitude'],2)},{round(r['longitude'],2)}"
    return None
m["site"] = m.apply(site_of, axis=1)
rec2site = dict(zip(m.recording_id.astype(str), m.site))
idx["site"] = idx.rec.map(rec2site)
ok = idx.site.notna().to_numpy()
E, idx = E[ok], idx[ok].reset_index(drop=True)
species = sorted(idx.sp.unique())
spsite = idx.groupby("sp").site.nunique()
print(f"  {len(idx)} clips with site labels, {len(species)} species, {idx.site.nunique()} sites | "
      f"species at >=2 sites: {(spsite>=2).sum()}", flush=True)

N_TEST, SEEDS, K_LIST = 8, 5, [1, 2, 5, 10, 15, 20, 30, 40]
rows = []
for K in K_LIST:
    sa, ca, sn, cn, oa = [], [], [], [], []
    for seed in range(SEEDS):
        rng = np.random.RandomState(200 + seed)
        protos, pn, refsites, tests = [], [], {}, []
        for s in species:
            g = idx[idx.sp == s]; recs = list(g.rec.unique()); rng.shuffle(recs)
            if len(recs) < N_TEST + 1:
                continue
            test_recs = recs[:N_TEST]; ref_recs = recs[N_TEST:N_TEST + K]
            ridx = g[g.rec.isin(ref_recs)].index.to_numpy()
            protos.append(l2(E[ridx].mean(0))); pn.append(s)
            refsites[s] = set(g.loc[g.rec.isin(ref_recs), "site"])
            for r in test_recs:
                rr = g[g.rec == r].iloc[0]; tests.append((rr.name, s, rr.site))
        P = np.stack(protos); pn = np.array(pn)
        ti = np.array([t[0] for t in tests]); ty = np.array([t[1] for t in tests]); ts = np.array([t[2] for t in tests])
        pred = pn[(E[ti] @ P.T).argmax(1)]; correct = pred == ty
        same = np.array([ts[i] in refsites[ty[i]] for i in range(len(ty))])
        oa.append(100 * correct.mean())
        if same.sum():
            sa.append(100 * correct[same].mean()); sn.append(int(same.sum()))
        if (~same).sum():
            ca.append(100 * correct[~same].mean()); cn.append(int((~same).sum()))
    rows.append((K, np.mean(sa), np.std(sa), int(np.mean(sn)), np.mean(ca), np.std(ca), int(np.mean(cn)),
                 np.mean(oa), np.std(oa)))
    print(f"  K={K:<3d} SAME-site {np.mean(sa):5.1f} +/- {np.std(sa):3.1f} (n~{int(np.mean(sn))})  | "
          f"CROSS-site {np.mean(ca):5.1f} +/- {np.std(ca):3.1f} (n~{int(np.mean(cn))})  | "
          f"ALL {np.mean(oa):5.1f}", flush=True)

pd.DataFrame(rows, columns=["K", "same_acc", "same_sd", "same_n", "cross_acc", "cross_sd", "cross_n",
                            "overall_acc", "overall_sd"]).to_csv(f"{SEG}/fewshot_site_results.csv", index=False)
print(f"\n  wrote {SEG}/fewshot_site_results.csv", flush=True)
