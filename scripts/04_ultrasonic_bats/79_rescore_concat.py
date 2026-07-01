#!/usr/bin/env python3
"""
79_rescore_concat.py — free re-score from 78's cached embeddings (no Perch). 78 concatenated baseband+ADAPTIVE,
but TE x3 was the best single method, so the proper unified rep to test is CONCAT[baseband || TE x3]. This loads
te78_cache.npz and scores baseband / TE x3 / ADAPTIVE / CONCAT(bb+TE3) / CONCAT(bb+ADAPT) on the same
recording-disjoint splits, to answer definitively whether a fused rep beats TE x3 alone (i.e. is a single TE pass
enough, or does keeping baseband too add anything). USAGE: python3 79_rescore_concat.py
"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi

B = "./data/datasets/bci_katydid"
l2 = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def ncc(E, y, g, n=5):
    accs = []
    for tr, te in GroupShuffleSplit(n_splits=n, test_size=0.35, random_state=0).split(E, y, g):
        cls = sorted(set(y[tr]) & set(y[te]))
        if len(cls) < 2: continue
        cen = l2(np.stack([E[tr][y[tr] == c].mean(0) for c in cls]))
        m = np.isin(y[te], cls)
        accs.append((np.array(cls)[(E[te][m] @ cen.T).argmax(1)] == y[te][m]).mean())
    return float(np.mean(accs)) if accs else float("nan")


def cnmi(E, y):
    b = -1
    for thr in np.linspace(0.05, 1.5, 22):
        try: cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=thr).fit_predict(E)
        except Exception: continue
        if 1 < len(set(cl)) < len(E) * 0.9: b = max(b, nmi(y, cl))
    return b


def main():
    z = np.load(f"{B}/te78_cache.npz", allow_pickle=True)
    Ebb, Et3, Ead = l2(z["Ebb"]), l2(z["Et3"]), l2(z["Ead"])
    sp, rec, pk = z["sp"], z["rec"], z["pk"]
    Ecat_te = l2(np.hstack([Ebb, Et3]))      # the proper unified rep
    Ecat_ad = l2(np.hstack([Ebb, Ead]))
    reps = (("baseband", Ebb), ("TE x3", Et3), ("ADAPTIVE", Ead),
            ("CONCAT bb+TE3", Ecat_te), ("CONCAT bb+ADAPT", Ecat_ad))
    print("  ===== RE-SCORE incl. CONCAT(baseband+TE3) =====", flush=True)
    for band, mask in (("ULTRASONIC (peak>16kHz)", pk > 16000), ("AUDIBLE (peak<10kHz)", pk < 10000), ("ALL", np.ones(len(pk), bool))):
        if mask.sum() < 40:
            print(f"\n  {band}: only {int(mask.sum())} calls — skipped", flush=True); continue
        y, g = sp[mask], rec[mask]; k = len(set(y))
        print(f"\n  {band}: n={int(mask.sum())}, {k} species, chance ~{100/k:.1f}%", flush=True)
        for name, E in reps:
            print(f"    {name:18s}: NCC {100*ncc(E[mask], y, g):5.1f}% | NMI {cnmi(E[mask], y):.3f}", flush=True)


if __name__ == "__main__":
    main()
