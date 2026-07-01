#!/usr/bin/env python3
"""
64_unified_gate_fig.py — Fig 4: capstone figure for the UNIFIED confidence-gated recognizer. One recognizer: gate on
match confidence -> confident NAME above the gate, MORPHOSPECIES below it. Shows the naming precision-coverage
curve sharpening as local reference clips are added (K=0 zero-shot library -> K=5 -> K=10), i.e. the gate slides
from morphospecies-dominant (zero-shot) to confident-names (few-shot). Reuses 60's cached embeddings. No Perch.
USAGE: python3 64_unified_gate_fig.py
"""
import os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEG = "./data/ecosoundset"; CSV = f"{SEG}/annotated_audio_segments.csv"
RL = "./data/insect_global/global"; EMB = f"{SEG}/fewshot_emb.npy"
OUTD = "figures"
INSECT = {"Orthoptera", "Hemiptera"}; N_TEST = 8; CAP = 22; MIN_CLIPS = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def build_sel():
    # RECORDING-DISJOINT roles: whole recordings are held out as test; the K reference clips come only from other
    # recordings. Row order matches 60's cached-embedding order (per species, the same rng-shuffled f[:CAP]); only the
    # role label changes, and excess clips from a test recording are marked "drop" (unused) to keep the split disjoint.
    have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
    d = pd.read_csv(CSV, low_memory=False); d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN_CLIPS].index)]
    fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]   # rng call order preserved -> E aligned
        recof = {fn: fn2rec[fn] for fn in f}
        uniq = list(dict.fromkeys(recof[fn] for fn in f))
        test_recs, tcnt = set(), 0
        for r in uniq:                                       # leading recordings -> test, leave >=1 recording for ref
            if tcnt < N_TEST and (len(uniq) - len(test_recs)) > 1:
                test_recs.add(r); tcnt += sum(1 for fn in f if recof[fn] == r)
        seen_test = set(); ref_i = 0
        for fn in f:
            r = recof[fn]
            if r in test_recs:
                if r not in seen_test and len(seen_test) < N_TEST:   # one test clip per test recording
                    rows.append({"fn": fn, "sp": sp, "role": "test", "ord": -1}); seen_test.add(r)
                else: rows.append({"fn": fn, "sp": sp, "role": "drop", "ord": -1})
            else:
                rows.append({"fn": fn, "sp": sp, "role": "ref", "ord": ref_i}); ref_i += 1
    return pd.DataFrame(rows)


def pc_curve(conf, correct):
    out = []
    for t in np.linspace(conf.min(), conf.max(), 40):
        m = conf >= t
        if m.sum() < 25: continue   # >=25 named clips: trims the low-coverage tail where precision is small-n noise
        out.append((100 * m.mean(), 100 * correct[m].mean()))
    return np.array(out)


def main():
    sel = build_sel(); E = np.load(EMB)
    ok = np.linalg.norm(E, axis=1) > 0; sel, E = sel[ok].reset_index(drop=True), l2(E[ok])
    species = sorted(sel.sp.unique())
    test = (sel.role == "test").values; Et = E[test]; yt = sel.sp.values[test]
    P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
    lib_names = np.char.lower(pidx[pidx.level == "species"].name.values.astype(str)); Plib = l2(P[pidx.level.values == "species"])
    here = [s for s in species if s in set(lib_names)]
    cand = np.array([np.where(lib_names == s)[0][0] for s in here]); cn = np.array(here)

    curves = {}
    # K=0 zero-shot library
    sub = np.isin(yt, here); S = Et[sub] @ Plib[cand].T
    curves["K=0 (zero-shot library)"] = pc_curve(S.max(1), (cn[S.argmax(1)] == yt[sub]))
    # K=5, K=10 local prototypes
    for K in [5, 10]:
        protos, names = [], []
        for s in species:
            r = sel.index[(sel.sp == s) & (sel.role == "ref") & (sel.ord < K)].to_numpy()
            if len(r): protos.append(l2(E[r].mean(0))); names.append(s)
        Pl = np.array(protos); names = np.array(names); S = Et @ Pl.T
        curves[f"K={K} (local clips)"] = pc_curve(S.max(1), (names[S.argmax(1)] == yt))

    # ---- combined Figure 4: (A) few-shot adaptation, (B) the unified gate ----
    # panel A: few-shot species naming by recording site (101_fewshot_site.py), recording-disjoint, 5 seeds.
    # Saturates by ~10 clips (so the limit is the embedding, not data quantity). Governed by recording-condition
    # match: ~65% same-site, ~39% novel-site, ~58% pooled over all sites.
    Kf = [1, 2, 5, 10, 15, 20, 30, 40]
    same = [57.8, 63.1, 65.7, 66.9, 65.7, 65.4, 64.5, 64.1]
    allc = [32.1, 42.1, 53.1, 57.2, 57.6, 58.3, 58.3, 58.5]
    cross = [25.1, 31.7, 39.3, 39.2, 38.7, 39.0, 38.5, 38.9]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 5.3))
    axA.plot(Kf, same, "-o", c="#2a9d8f", lw=2, label="same-site reference")
    axA.plot(Kf, allc, "-s", c="#264653", lw=2, label="all sites (pooled)")
    axA.plot(Kf, cross, "-^", c="#bbbbbb", lw=2, label="novel-site reference")
    axA.set_xlabel("K = local reference clips per species", fontsize=10)
    axA.set_ylabel("species top-1 accuracy (%)", fontsize=10)
    axA.text(-0.07, 1.04, "(a)", transform=axA.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    axA.set_ylim(0, 85); axA.legend(fontsize=9); axA.grid(alpha=.25)

    col = {"K=0 (zero-shot library)": "#bbb", "K=5 (local clips)": "#5fa8d3", "K=10 (local clips)": "#2a9d8f"}
    for lab, c in curves.items():
        if len(c): axB.plot(c[:, 0], c[:, 1], "-", lw=2.2, color=col[lab], label=lab)
    axB.set_xlabel("clips confidently named (%; rest → morphospecies)", fontsize=10)
    axB.set_ylabel("precision of the names (%)", fontsize=10)
    axB.text(-0.07, 1.04, "(b)", transform=axB.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    axB.set_xlim(0, 100); axB.set_ylim(0, 100); axB.legend(fontsize=9, loc="upper right"); axB.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(f"{OUTD}/fig4_fewshot_gate.png", dpi=600, bbox_inches="tight")
    # report precision at fixed coverage points (robust); peak precision is low-coverage small-n noise, so not quoted
    for lab, c in curves.items():
        if len(c):
            p20 = c[c[:, 0] >= 20]; p50 = c[c[:, 0] >= 50]
            print(f"  {lab}: precision @20%cov = {p20[-1,1]:.0f}%  @50%cov = {p50[-1,1]:.0f}%  (base {c[0,1]:.0f}% at full coverage)", flush=True)
    print(f"  species evaluated: {len(species)} total, {len(here)} library-matched (K=0 subset)")
    print(f"  wrote {OUTD}/fig4_fewshot_gate.png")


if __name__ == "__main__":
    main()
