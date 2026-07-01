#!/usr/bin/env python3
"""
95_fewshot_recdisjoint.py — RECORDING-DISJOINT few-shot adaptation (reviewer round-4 #2: the clip-level split in 91
can put a species' adaptation clips and test clips in the SAME ECOSoundSet recording, inflating the result via
within-recording similarity). Here, for each species we partition its clips by recording_id: whole recordings are
held out for the TEST set, and the K adaptation clips are drawn only from the remaining REFERENCE recordings, so no
recording is shared. Only species with >=2 recordings can be split this way; we report how many qualify. Reuses
60's cached embeddings (same reconstructed order, no re-embed). USAGE: python3 95_fewshot_recdisjoint.py
"""
import os, glob, numpy as np, pandas as pd
SEG = "./data/ecosoundset"; RL = "./data/insect_global/global"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; N_TEST = 8; MIN = 20; KS = [0, 1, 2, 3, 5, 10]
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)
gen = lambda s: s.split()[0]

# reconstruct 60's selection order (RandomState(0)) and carry recording_id per clip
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
species = sorted(sel.sp.unique())
P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
lib_names = pidx[pidx.level == "species"].name.values; Plib = l2(P[pidx.level.values == "species"])
here = set(s for s in species if s in set(lib_names)); idx_map = {s: np.where(lib_names == s)[0][0] for s in species if s in here}

# per-species recording -> clip indices
sp_recs = {s: {} for s in species}
for i, (s, r) in enumerate(zip(sel.sp.values, sel.rec.values)): sp_recs[s].setdefault(r, []).append(i)
nrec = {s: len(sp_recs[s]) for s in species}
usable = [s for s in species if nrec[s] >= 2]
print(f"  {len(species)} species | recordings/species: min {min(nrec.values())} median {int(np.median(list(nrec.values())))} max {max(nrec.values())}", flush=True)
print(f"  recording-disjoint few-shot is possible for {len(usable)}/{len(species)} species (>=2 recordings)\n", flush=True)

res_sp = {K: [] for K in KS}; res_ge = {K: [] for K in KS}; res_sup = {K: [] for K in KS}   # res_sup: supervised LR on the same K clips
from sklearn.linear_model import LogisticRegression
for seed in range(5):
    rs = np.random.RandomState(seed); test_idx, ref_by_sp = [], {}
    for s in usable:
        recs = list(sp_recs[s]); rs.shuffle(recs)
        test_recs, ref_recs, tcnt = [], [], 0
        for r in recs:                                  # fill test recordings until ~N_TEST clips, keep >=1 for reference
            if tcnt < N_TEST and len(test_recs) < len(recs) - 1:
                test_recs.append(r); tcnt += len(sp_recs[s][r])
            else:
                ref_recs.append(r)
        tclips = [sp_recs[s][r][0] for r in test_recs][:N_TEST]   # one clip per test recording (no within-recording pseudoreplication)
        rclips = [i for r in ref_recs for i in sp_recs[s][r]]
        if tclips and rclips:
            test_idx += [(i, s) for i in tclips]; ref_by_sp[s] = rclips
    ti = np.array([i for i, _ in test_idx]); yt = np.array([s for _, s in test_idx])
    for K in KS:
        if K == 0:
            cand_sp = [s for s in ref_by_sp if s in here]; cand = np.array([idx_map[s] for s in cand_sp]); cn = np.array(cand_sp)
            sub = np.isin(yt, cn); pred = cn[(E[ti[sub]] @ Plib[cand].T).argmax(1)]; truth = yt[sub]
        else:
            protos, names = [], []
            for s in ref_by_sp:
                r = ref_by_sp[s][:K]
                if r: protos.append(l2(E[r].mean(0))); names.append(s)
            Pl = np.array(protos); names = np.array(names)
            pred = names[(E[ti] @ Pl.T).argmax(1)]; truth = yt
            # supervised baseline: logistic regression trained on the SAME K reference clips per species
            Xtr, ytr = [], []
            for s in ref_by_sp:
                for i in ref_by_sp[s][:K]: Xtr.append(E[i]); ytr.append(s)
            if len(set(ytr)) > 1:
                clf = LogisticRegression(max_iter=300, C=1.0).fit(np.array(Xtr), np.array(ytr))
                res_sup[K].append(100 * (clf.predict(E[ti]) == yt).mean())
        res_sp[K].append(100 * (pred == truth).mean())
        res_ge[K].append(100 * (np.array([gen(p) for p in pred]) == np.array([gen(t) for t in truth])).mean())

print("  ===== RECORDING-DISJOINT few-shot, 5 seeds (mean +/- s.d.) =====", flush=True)
print(f"  {'K':>3} {'proto species':>16} {'proto genus':>16} {'supervised LR sp':>18}", flush=True)
SP, GE = [], []
for K in KS:
    a, b = np.array(res_sp[K]), np.array(res_ge[K]); c = np.array(res_sup[K]) if res_sup[K] else np.array([float('nan')])
    SP.append(a.mean()); GE.append(b.mean())
    print(f"  {K:>3} {a.mean():9.1f} +/-{a.std():3.1f}% {b.mean():9.1f} +/-{b.std():3.1f}% {c.mean():12.1f} +/-{c.std():3.1f}%", flush=True)
print(f"\n  FOR FIG: sp={[round(x,1) for x in SP]} ge={[round(x,1) for x in GE]}", flush=True)
