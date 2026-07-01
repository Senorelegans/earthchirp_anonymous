#!/usr/bin/env python3
"""
96_katydid_ci.py — recording-disjoint CIs and sample sizes for the §3.6 focal-katydid ultrasonic result (Fig 6A,
84%->98%), for parity with the bat and insect sections (reviewer round-5). Reuses 78's cached embeddings (baseband
and time-expansion x3) for the ultrasonic-call subset (peak > 16 kHz). The point estimate is the mean nearest-
centroid accuracy over recording-disjoint GroupShuffleSplit folds (group = recording), exactly as 78 reports it;
the 95% interval is the 2.5/97.5 percentile over 300 such folds. Reports the number of species and recordings
behind the split. USAGE: python3 96_katydid_ci.py
"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

B = "./data/datasets/bci_katydid"
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)
z = np.load(f"{B}/te78_cache.npz", allow_pickle=True)
Ebb, Et3, sp, rec, pk = l2(z["Ebb"]), l2(z["Et3"]), z["sp"], z["rec"], z["pk"]

m = pk > 16000   # ultrasonic-call subset
y, g = sp[m], rec[m]
print(f"  ultrasonic-call subset: {m.sum()} calls | {len(set(y))} species | {len(set(g))} recordings", flush=True)


def ncc_folds(E, y, g, n=300):
    accs = []
    for tr, te in GroupShuffleSplit(n_splits=n, test_size=0.35, random_state=0).split(E, y, g):
        cls = sorted(set(y[tr]) & set(y[te]))
        if len(cls) < 2:
            continue
        cen = l2(np.stack([E[tr][y[tr] == c].mean(0) for c in cls]))
        mm = np.isin(y[te], cls)
        accs.append((np.array(cls)[(E[te][mm] @ cen.T).argmax(1)] == y[te][mm]).mean())
    return np.array(accs)


print("\n  FOCAL (bci_katydid, clean species labels):", flush=True)
for name, E in (("baseband", Ebb[m]), ("time-expansion x3", Et3[m])):
    a = ncc_folds(E, y, g)
    lo, hi = np.percentile(a, [2.5, 97.5])
    print(f"    {name:18s}: NCC {100*a.mean():.0f}%  95% CI [{100*lo:.0f}, {100*hi:.0f}]  (n={len(a)} recording-disjoint folds)", flush=True)

# soundscape dose-response: baseband -> TE x2 (0-32 kHz) -> TE x3 (0-48 kHz), folding progressively more band
zs = np.load("./data/datasets/neotropical_katydids/te_emb_cache.npz", allow_pickle=True)
Eb2, Et2s, Et3s, tags, recs, lf = l2(zs["Ebb"]), l2(zs["Et2"]), l2(zs["Et3"]), zs["tags"], zs["recs"], zs["lf"]
ms = lf > 16000   # genuinely ultrasonic calls (low freq above the baseband ceiling)
ys, gs = tags[ms], recs[ms]
print(f"\n  SOUNDSCAPE dose-response (neotropical_katydids): {ms.sum()} calls | {len(set(ys))} morphotypes | {len(set(gs))} recordings", flush=True)
for name, E in (("baseband (>16k lost)", Eb2[ms]), ("TE x2 (0-32 kHz)", Et2s[ms]), ("TE x3 (0-48 kHz)", Et3s[ms])):
    a = ncc_folds(E, ys, gs)
    lo, hi = np.percentile(a, [2.5, 97.5])
    print(f"    {name:22s}: NCC {100*a.mean():.0f}%  95% CI [{100*lo:.0f}, {100*hi:.0f}]", flush=True)
