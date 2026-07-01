#!/usr/bin/env python3
"""
90_rigor_v2.py — addresses reviewer notes N1 (balanced accuracy + majority baseline for order placement) and
N2 (RECORDING-level cluster bootstrap for AUROCs, with #distinct recordings). Reuses caches, no re-embedding.
USAGE: python3 90_rigor_v2.py
"""
import os, glob, csv, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score, cohen_kappa_score

BATS = "./data/datasets/bats"; ESC = "./data/esc50"
SEG = "./data/ecosoundset"; RL = "./data/insect_global/global"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def boot_rec(s_in, r_in, s_out, r_out, B=2000, seed=0):
    """cluster bootstrap: resample distinct RECORDINGS (not clips) with replacement."""
    base = roc_auc_score(np.r_[np.ones(len(s_in)), np.zeros(len(s_out))], np.r_[s_in, s_out])
    ui = {r: np.where(r_in == r)[0] for r in np.unique(r_in)}
    uo = {r: np.where(r_out == r)[0] for r in np.unique(r_out)}
    ki, ko = list(ui), list(uo); rng = np.random.RandomState(seed); a = []
    for _ in range(B):
        bi = np.concatenate([ui[ki[j]] for j in rng.randint(0, len(ki), len(ki))])
        bo = np.concatenate([uo[ko[j]] for j in rng.randint(0, len(ko), len(ko))])
        try: a.append(roc_auc_score(np.r_[np.ones(len(bi)), np.zeros(len(bo))], np.r_[s_in[bi], s_out[bo]]))
        except Exception: pass
    lo, hi = np.percentile(a, [2.5, 97.5])
    return base, lo, hi, len(ki), len(ko)


def tax():
    m = {}
    for r in csv.DictReader(open(f"{BATS}/NABat_Species_Codes.csv")): m[r["4 Letter Code"].strip()] = (r["Family"].strip(), r["Genus"].strip())
    return m


print("===== N2: RECORDING-level bootstrap (bat reject-AUROCs) =====", flush=True)
z = np.load(f"{BATS}/bat_openset_full_cache.npz", allow_pickle=True)
Ete, code, rec, corpus = l2(z["Ete"]), z["code"], z["rec"], z["corpus"]
species = sorted(set(code[(corpus == "nabat") & (code != "NOISE")])); novel = set(species[::3]); known = sorted(set(species) - novel)
protos, ktest = [], []
for c in known:
    idx = np.where(code == c)[0]; recs = rec[idx]; ur = sorted(set(recs))
    r2 = np.random.RandomState(1); r2.shuffle(ur); pr = set(ur[:max(1, len(ur)//2)])
    pm = np.array([r in pr for r in recs])
    if pm.sum() == 0 or (~pm).sum() == 0: pm = np.arange(len(idx)) % 2 == 0
    protos.append(Ete[idx[pm]].mean(0)); ktest += list(idx[~pm])
P = l2(np.stack(protos)); ktest = np.array(ktest); ms = lambda idx: (Ete[idx] @ P.T).max(1)
s_in, r_in = ms(ktest), rec[ktest]
print(f"  in-dist known-test: {len(s_in)} clips / {len(set(r_in))} recordings", flush=True)
for g, mask in (("NOISE", code == "NOISE"), ("cross-corpus MORCEGOTECA", corpus == "morceg"), ("in-fauna novel", np.isin(code, list(novel)))):
    gi = np.where(mask)[0]
    b, lo, hi, nri, nro = boot_rec(s_in, r_in, ms(gi), rec[gi])
    print(f"  {g:26s}: AUROC {b:.3f}  [rec-level 95% CI {lo:.3f}, {hi:.3f}]  {len(gi)} clips / {nro} recordings", flush=True)

print("\n===== N2: RECORDING-level bootstrap (ESC-50 AUROCs, by src_file) =====", flush=True)
TIER = {"crickets": "positive", "insects": "positive", "chirping_birds": "bio", "crow": "bio", "hen": "bio",
        "rooster": "bio", "frog": "bio", "cat": "bio", "dog": "bio", "cow": "bio", "pig": "bio", "sheep": "bio",
        "rain": "geophony", "wind": "geophony", "sea_waves": "geophony", "thunderstorm": "geophony", "crackling_fire": "geophony"}
E = l2(np.load(f"{ESC}/og_esc50_emb.npy")); keep = np.load(f"{ESC}/og_esc50_keep.npy")
meta = pd.read_csv(f"{ESC}/ESC-50-master/meta/esc50.csv"); meta["tier"] = meta.category.map(lambda c: TIER.get(c, "urban"))
m = meta.iloc[keep].reset_index(drop=True); srcf = m.src_file.values if "src_file" in m else np.arange(len(m))
P2 = np.load(f"{RL}_reflib_protos.npy"); pidx2 = pd.read_parquet(f"{RL}_reflib_index.parquet")
Pins = P2[pidx2.level.values == "species"]
rng = np.random.RandomState(0)
def split(t):
    idx = np.where(m.tier.values == t)[0]; rng.shuffle(idx); h = len(idx)//2; return idx[:h], idx[h:]
urb_tr, urb_te = split("urban"); geo_tr, geo_te = split("geophony")
p_u = E[urb_tr].mean(0); p_u /= np.linalg.norm(p_u); p_g = E[geo_tr].mean(0); p_g /= np.linalg.norm(p_g)
Pout = np.vstack([p_u, p_g]); mx = lambda idx: (E[idx] @ Pins.T).max(1); mg = lambda idx: (E[idx] @ Pins.T).max(1) - (E[idx] @ Pout.T).max(1)
pos = np.where(m.tier.values == "positive")[0]; bio = np.where(m.tier.values == "bio")[0]
for lab, si, ri, so, ro in (("insect vs biophony", mx(pos), srcf[pos], mx(bio), srcf[bio]),
                            ("insect vs mechanical BEFORE", mx(pos), srcf[pos], mx(urb_te), srcf[urb_te]),
                            ("insect vs mechanical AFTER", mg(pos), srcf[pos], mg(urb_te), srcf[urb_te])):
    b, lo, hi, nri, nro = boot_rec(si, ri, so, ro)
    print(f"  {lab:28s}: AUROC {b:.3f}  [rec-level CI {lo:.3f}, {hi:.3f}]  ({nri}+{nro} src recordings)", flush=True)

print("\n===== N1: ORDER placement balanced accuracy + majority baseline =====", flush=True)
have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False); d = d[d.label_category.isin(INSECT)].copy()
d["sp"] = d.label.map(norm); d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
spgrp = d.drop_duplicates("sp").set_index("sp").label_category.to_dict()
fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"sp": sp, "rec": fn2rec[fn]})
sel = pd.DataFrame(rows); Ee = np.load(f"{SEG}/fewshot_emb.npy")
ok = np.linalg.norm(Ee, axis=1) > 0; sel, Ee = sel[ok].reset_index(drop=True), l2(Ee[ok])
first = sel.drop_duplicates(["rec", "sp"]).index.values   # recording-disjoint: one clip per (recording, species)
sel, Ee = sel.iloc[first].reset_index(drop=True), Ee[first]
truth_grp = np.array(["cicadidae" if spgrp[s] == "Hemiptera" else "orthoptera" for s in sel.sp])
P3 = np.load(f"{RL}_reflib_protos.npy"); pidx3 = pd.read_parquet(f"{RL}_reflib_index.parquet")
grm = pidx3.level.values == "group"; Pgr = l2(P3[grm])
grn = np.char.lower(pidx3[grm].name.values.astype(str))   # lowercase BOTH sides so the group crossover never breaks on case
pred = grn[(Ee @ Pgr.T).argmax(1)]
print(f"  group crossover: truth groups {sorted(set(truth_grp))} all present in library groups {sorted(set(grn))}: "
      f"{set(truth_grp).issubset(set(grn))}", flush=True)
acc = (pred == truth_grp).mean(); bal = balanced_accuracy_score(truth_grp, pred)
maj = pd.Series(truth_grp).value_counts(normalize=True).iloc[0]
from collections import Counter
print(f"  composition: {dict(Counter(truth_grp))}", flush=True)
print(f"  raw acc {100*acc:.1f}%  |  balanced acc {100*bal:.1f}%  |  majority baseline {100*maj:.1f}%  |  kappa {cohen_kappa_score(truth_grp, pred):.3f}", flush=True)
for cls in ["orthoptera", "cicadidae"]:
    msk = truth_grp == cls; print(f"    {cls.capitalize()} recall: {100*(pred[msk]==cls).mean():.1f}%  (n={msk.sum()})", flush=True)
