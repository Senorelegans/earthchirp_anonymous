#!/usr/bin/env python3
"""
91_fewshot_seeds.py — 5-seed few-shot adaptation (mean +/- s.d.) for Fig 4a error bars, reusing 60's cached
embeddings (no re-embed): for each seed we reshuffle the test/reference split over the same clips. Also reports a
uniform chance-corrected genus-placement score (Cohen's kappa) for insects vs bats (reviewer N5). USAGE: python3 91_fewshot_seeds.py
"""
import os, glob, csv, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
SEG = "./data/ecosoundset"; RL = "./data/insect_global/global"
BATS = "./data/datasets/bats"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; N_TEST = 8; MIN = 20; KS = [0, 1, 2, 3, 5, 10]
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)
gen = lambda s: s.split()[0]

# ---- reconstruct the cached selection (60 build_sel: single RandomState(0)) ----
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
ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), l2(E[ok])
first = sel.drop_duplicates(["rec", "sp"]).index.values   # recording-disjoint: one clip per (recording, species)
sel, E = sel.iloc[first].reset_index(drop=True), E[first]
species = sorted(sel.sp.unique())
P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
# lowercase library names so the species/genus crossover with the (already lowercased) eval names never breaks on case
lib_names = np.char.lower(pidx[pidx.level == "species"].name.values.astype(str)); Plib = l2(P[pidx.level.values == "species"])
here = [s for s in species if s in set(lib_names)]; idx_map = {s: np.where(lib_names == s)[0][0] for s in here}
print(f"  species crossover: {len(here)}/{len(species)} eval species matched to a library prototype", flush=True)
sp_idx = {s: np.where(sel.sp.values == s)[0] for s in species}

res_sp = {K: [] for K in KS}; res_ge = {K: [] for K in KS}
for seed in range(5):
    rs = np.random.RandomState(seed); test_idx, ref_by_sp = [], {}
    for s in species:
        ii = sp_idx[s].copy(); rs.shuffle(ii); test_idx += list(ii[:N_TEST]); ref_by_sp[s] = ii[N_TEST:]
    test_idx = np.array(test_idx); yt = sel.sp.values[test_idx]
    for K in KS:
        if K == 0:
            cand = np.array([idx_map[s] for s in here]); cn = np.array(here); sub = np.isin(yt, here)
            pred = cn[(E[test_idx[sub]] @ Plib[cand].T).argmax(1)]; truth = yt[sub]
        else:
            protos, names = [], []
            for s in species:
                r = ref_by_sp[s][:K]
                if len(r) == 0: continue
                protos.append(l2(E[r].mean(0))); names.append(s)
            Pl = np.array(protos); names = np.array(names)
            pred = names[(E[test_idx] @ Pl.T).argmax(1)]; truth = yt
        res_sp[K].append(100 * (pred == truth).mean())
        res_ge[K].append(100 * (np.array([gen(p) for p in pred]) == np.array([gen(t) for t in truth])).mean())

print("  ===== Few-shot, 5 test/ref-split seeds (mean +/- s.d.) =====", flush=True)
print(f"  {'K':>3} {'species top-1':>16} {'genus top-1':>16}", flush=True)
SP, SPE, GE, GEE = [], [], [], []
for K in KS:
    a, b = np.array(res_sp[K]), np.array(res_ge[K])
    SP.append(a.mean()); SPE.append(a.std()); GE.append(b.mean()); GEE.append(b.std())
    print(f"  {K:>3} {a.mean():9.1f} +/-{a.std():3.1f}% {b.mean():9.1f} +/-{b.std():3.1f}%", flush=True)
print(f"\n  FOR FIG 61: sp={[round(x,1) for x in SP]} spe={[round(x,1) for x in SPE]} ge={[round(x,1) for x in GE]} gee={[round(x,1) for x in GEE]}", flush=True)

# ---- N5: uniform genus-placement kappa (insect vs bat) ----
print("\n  ===== N5: genus-placement, chance-corrected (Cohen's kappa) =====", flush=True)
# insect: nearest genus prototype over the full library
gm = pidx.level.values == "genus"; Pg = l2(P[gm]); gn = np.char.lower(pidx[gm].name.values.astype(str))
ipred = gn[(E @ Pg.T).argmax(1)]; itruth = np.array([gen(s).lower() for s in sel.sp.values])
print(f"  insect genus crossover: {np.isin(itruth, gn).sum()}/{len(itruth)} clips have their true genus in the library", flush=True)
print(f"  insect genus (vs {len(gn)}-genus library): acc {100*(ipred==itruth).mean():.1f}%  kappa {cohen_kappa_score(itruth, ipred):.3f}", flush=True)
# restricted to the genera actually present in the corpus (candidate set comparable in size to the bat task) + top-5
pm = np.isin(itruth, gn); present = sorted(set(itruth[pm]))
gi = np.array([np.where(gn == g)[0][0] for g in present])
rpred = np.array(present)[(E[pm] @ Pg[gi].T).argmax(1)]
simf = E[pm] @ Pg.T; top5 = np.mean([itruth[pm][i] in gn[np.argsort(-simf[i])[:5]] for i in range(int(pm.sum()))])
print(f"  insect genus RESTRICTED to {len(present)} present genera: acc {100*(rpred==itruth[pm]).mean():.1f}%  "
      f"kappa {cohen_kappa_score(itruth[pm], rpred):.3f}  | full-library top-5 {100*top5:.1f}%", flush=True)
# bat: from 82 cache, novel clips vs the known-genus prototypes
zb = np.load(f"{BATS}/bat_openset_full_cache.npz", allow_pickle=True)
Eb, codeb, recb, corp = l2(zb["Ete"]), zb["code"], zb["rec"], zb["corpus"]
tx = {}
for r in csv.DictReader(open(f"{BATS}/NABat_Species_Codes.csv")): tx[r["4 Letter Code"].strip()] = r["Genus"].strip().lower()
spb = sorted(set(codeb[(corp == "nabat") & (codeb != "NOISE")])); novel = set(spb[::3]); known = sorted(set(spb) - novel)
genp = {}
for c in known:
    idx = np.where(codeb == c)[0]; genp.setdefault(tx.get(c, "?"), []).append(Eb[idx].mean(0))
gnames = list(genp); G = l2(np.stack([np.mean(genp[g], 0) for g in gnames]))
ni = np.where(np.isin(codeb, list(novel)))[0]
btruth = np.array([tx.get(c, "?") for c in codeb[ni]]); okm = np.isin(btruth, gnames)
bpred = np.array(gnames)[(Eb[ni] @ G.T).argmax(1)]
print(f"  bat genus    (vs {len(gnames)}-genus known set): acc {100*(bpred[okm]==btruth[okm]).mean():.1f}%  kappa {cohen_kappa_score(btruth[okm], bpred[okm]):.3f}", flush=True)
