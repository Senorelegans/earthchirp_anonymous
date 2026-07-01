#!/usr/bin/env python3
"""
83_fig_ultrasonic_bats.py — Figure 6 for the EarthChirp paper: time-expansion extends the frozen pipeline across
the ultrasonic spectrum. Recomputes panels from cached embeddings (reproducible), no hardcoded numbers.
  Panel A (insects): bci_katydid ultrasonic-call species discrimination, baseband vs TE x3 (cache from 78/79).
  Panel B (bats): NABat open-set, baseband vs TE x8 (cache from 82) -- reject-AUROC (in-corpus novel / cross-corpus
                  MORCEGOTECA / NOISE), novel-cluster NMI, novel genus-placement.
USAGE: python3 83_fig_ultrasonic_bats.py
"""
import os, csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi

BATS = "./data/datasets/bats"
SEG = "./data/datasets/bci_katydid"   # 78 cache lives where 78 wrote it
OUT = "figures"
l2 = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def ncc(E, y, g, n=5):
    accs = []
    for tr, te in GroupShuffleSplit(n_splits=n, test_size=0.35, random_state=0).split(E, y, g):
        cls = sorted(set(y[tr]) & set(y[te]))
        if len(cls) < 2: continue
        cen = l2(np.stack([E[tr][y[tr] == c].mean(0) for c in cls])); m = np.isin(y[te], cls)
        accs.append((np.array(cls)[(E[te][m] @ cen.T).argmax(1)] == y[te][m]).mean())
    return float(np.mean(accs)) if accs else float("nan")


def best_nmi(E, y):
    b = -1
    for t in np.linspace(0.05, 1.5, 24):
        try: cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(E)
        except Exception: continue
        if 1 < len(set(cl)) < len(E)*0.9: b = max(b, nmi(y, cl))
    return b


def panelA():
    z = np.load(f"{BATS.replace('/bats','')}/bci_katydid/te78_cache.npz", allow_pickle=True) if False else np.load(_find_te78(), allow_pickle=True)
    Ebb, Et3, sp, rec, pk = l2(z["Ebb"]), l2(z["Et3"]), z["sp"], z["rec"], z["pk"]
    m = pk > 16000
    return ncc(Ebb[m], sp[m], rec[m]) * 100, ncc(Et3[m], sp[m], rec[m]) * 100, int(m.sum()), int(len(set(sp[m])))


def _find_te78():
    for p in (f"./data/datasets/bci_katydid/te78_cache.npz",
              f"{BATS}/te78_cache.npz"):
        if os.path.exists(p): return p
    raise FileNotFoundError("te78_cache.npz not found")


def taxonomy():
    m = {}; p = f"{BATS}/NABat_Species_Codes.csv"
    for r in csv.DictReader(open(p)): m[r["4 Letter Code"].strip()] = (r["Family"].strip(), r["Genus"].strip())
    return m


def panelB():
    z = np.load(f"{BATS}/bat_openset_full_cache.npz", allow_pickle=True)
    Ebb, Ete, code, rec, corpus = l2(z["Ebb"]), l2(z["Ete"]), z["code"], z["rec"], z["corpus"]
    tax = taxonomy()
    species = sorted(set(code[(corpus == "nabat") & (code != "NOISE")]))
    novel = set(species[::3]); known = sorted(set(species) - novel)

    def metrics(E):
        protos, gen_proto, ktest = [], {}, []
        for c in known:
            idx = np.where(code == c)[0]; recs = rec[idx]; ur = sorted(set(recs))
            r2 = np.random.RandomState(1); r2.shuffle(ur); pr = set(ur[:max(1, len(ur)//2)])
            pm = np.array([r in pr for r in recs])
            if pm.sum() == 0 or (~pm).sum() == 0: pm = np.arange(len(idx)) % 2 == 0
            pv = E[idx[pm]].mean(0); protos.append(pv); ktest += list(idx[~pm])
            gen_proto.setdefault(tax.get(c, ("?", "?"))[1], []).append(pv)
        P = l2(np.stack(protos)); ktest = np.array(ktest)
        gn = list(gen_proto); G = l2(np.stack([np.mean(gen_proto[g], 0) for g in gn]))
        ms = lambda idx: (E[idx] @ P.T).max(1)
        s_in = ms(ktest)
        def auc(mask):
            gi = np.where(mask)[0]; so = ms(gi)
            return roc_auc_score(np.r_[np.ones(len(s_in)), np.zeros(len(so))], np.r_[s_in, so])
        ni = np.where(np.isin(code, list(novel)))[0]
        nm = best_nmi(E[ni], code[ni])
        truth = np.array([tax.get(c, ("?", "?"))[1] for c in code[ni]]); pred = np.array(gn)[(E[ni] @ G.T).argmax(1)]
        ok = np.isin(truth, gn); place = (pred[ok] == truth[ok]).mean()
        return {"reject_novel": auc(np.isin(code, list(novel))), "reject_xcorpus": auc(corpus == "morceg"),
                "reject_noise": auc(code == "NOISE"), "cluster_nmi": nm, "place_genus": place}
    return metrics(Ebb), metrics(Ete)


def main():
    a_bb, a_te, nA, kA = panelA()
    bb, te = panelB()
    print(f"  A insects ultrasonic NCC: bb {a_bb:.1f} -> te {a_te:.1f} (n={nA},{kA}sp)", flush=True)
    print(f"  B bats baseband {bb}\n  B bats TE {te}", flush=True)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 5.3), gridspec_kw={"width_ratios": [1, 2.1]})
    # Panel A
    axA.bar([0, 1], [a_bb, a_te], color=["#bdbdbd", "#264653"], width=.6)  # TE color matches Panel B
    for x, v in zip([0, 1], [a_bb, a_te]): axA.text(x, v + 1.5, f"{v:.0f}%", ha="center", fontweight="bold")
    axA.set_xticks([0, 1]); axA.set_xticklabels(["baseband\n(>16 kHz lost)", "time-\nexpansion"])
    axA.set_ylim(0, 105); axA.set_ylabel("ultrasonic-call species accuracy (%)")
    axA.text(-0.07, 1.04, "(a)", transform=axA.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    # Panel B
    keys = ["reject_noise", "reject_xcorpus", "reject_novel", "cluster_nmi", "place_genus"]
    labs = ["reject\nNOISE", "reject\ncross-corpus", "reject\nin-fauna novel", "discover\ncluster NMI", "place\ngenus"]
    x = np.arange(len(keys)); w = 0.38
    axB.bar(x - w/2, [100*bb[k] for k in keys], w, label="baseband", color="#bdbdbd")
    axB.bar(x + w/2, [100*te[k] for k in keys], w, label="time-expansion (×8)", color="#264653")
    for xi, k in zip(x, keys):
        axB.text(xi - w/2, 100*bb[k] + 1.5, f"{100*bb[k]:.0f}%", ha="center", fontsize=8)
        axB.text(xi + w/2, 100*te[k] + 1.5, f"{100*te[k]:.0f}%", ha="center", fontsize=8, fontweight="bold")
    axB.set_xticks(x); axB.set_xticklabels(labs); axB.set_ylim(0, 105); axB.set_ylabel("AUROC / NMI / accuracy (%)")
    axB.text(-0.07, 1.04, "(b)", transform=axB.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    axB.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    fig.tight_layout(); os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/fig6_ultrasonic_bats.png", dpi=600, bbox_inches="tight")
    print(f"  wrote {OUT}/fig6_ultrasonic_bats.png", flush=True)


if __name__ == "__main__":
    main()
