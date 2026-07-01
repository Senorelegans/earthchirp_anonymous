#!/usr/bin/env python3
"""
88_openset_fulllib.py — cross-dataset OPEN-SET naming on ECOSoundSet (104 sp): name each clip against the FULL
2,012-species library (not restricted to the local fauna) and report species/genus accuracy. This is the §3.4
"open-set ~12%" number, recomputed on the full re-downloaded set. Reuses fewshot_emb + reflib. USAGE: python3 88_openset_fulllib.py
"""
import os, glob, numpy as np, pandas as pd
SEG = "./data/ecosoundset"; RL = "./data/insect_global/global"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)

have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False)
d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"fn": fn, "sp": sp})
sel = pd.DataFrame(rows); E = np.load(f"{SEG}/fewshot_emb.npy")
ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), l2(E[ok])
P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
lib_names = pidx[pidx.level == "species"].name.values; Plib = l2(P[pidx.level.values == "species"])
sub = sel.sp.isin(set(lib_names)).values
truth = sel.sp.values[sub]
pred = lib_names[(E[sub] @ Plib.T).argmax(1)]                       # nearest among ALL library species
acc = (pred == truth).mean()
gacc = (np.array([p.split()[0] for p in pred]) == np.array([t.split()[0] for t in truth])).mean()
print(f"  OPEN-SET (name vs FULL {len(lib_names)}-species library): species {100*acc:.1f}%  genus {100*gacc:.1f}%  "
      f"(n={sub.sum()} clips, {len(set(truth))} truth species in library)", flush=True)
