#!/usr/bin/env python3
"""
75_fusion_test.py — does FUSING Guerrero-style hand-features onto the frozen-Perch embedding help? Two variants:
  (a) hand-features on the AUDIBLE <=16 kHz band (what Perch already sees) — expected redundant;
  (b) hand-features on the FULL native band (incl. ultrasonic >16 kHz) — could add the ultrasonic sensitivity
      Perch's 16 kHz ceiling lacks.
Fuse = concat(L2(Perch), w * zscore(handfeats)); cluster (agglomerative) and compare NMI to Perch alone (0.741)
and Guerrero alone (0.720) on the same ECOSoundSet clips. USAGE: python3 75_fusion_test.py
"""
import os, glob, numpy as np, pandas as pd, librosa
from scipy.fft import dct
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.preprocessing import StandardScaler

SEG = "./data/ecosoundset"; INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def feats(y, sr):
    S = np.abs(librosa.stft(y, n_fft=1024)) ** 2; fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
    psd = S.mean(1) + 1e-12; peak = fr[psd.argmax()]; cum = np.cumsum(psd) / psd.sum()
    fmin = fr[np.searchsorted(cum, 0.1)]; fmax = fr[np.searchsorted(cum, 0.9)]
    cent = (fr * psd).sum() / psd.sum(); bw = np.sqrt(((fr - cent) ** 2 * psd).sum() / psd.sum())
    lfcc = dct(np.log(S + 1e-9), axis=0, norm="ortho")[:24].mean(1)
    return np.concatenate([[peak, fmin, fmax, cent, bw], lfcc]).astype(np.float32)


def best_nmi(X, y, mets=("cosine", "euclidean")):
    b = -1
    for m in mets:
        for t in np.linspace(0.05, 2.0, 25):
            try: cl = AgglomerativeClustering(n_clusters=None, metric=m, linkage="average", distance_threshold=t).fit_predict(X)
            except Exception: continue
            if 1 < len(set(cl)) < len(X) * 0.9: b = max(b, nmi(y, cl))
    return b


def main():
    have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
    d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False)
    d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
        for fn in f: rows.append({"fn": fn, "sp": sp})
    sel = pd.DataFrame(rows); Efm = np.load(f"{SEG}/fewshot_emb.npy")
    ok = np.linalg.norm(Efm, axis=1) > 0; sel, Efm = sel[ok].reset_index(drop=True), l2(Efm[ok])
    y = pd.Categorical(sel.sp).codes

    print(f"  computing hand-features (audible 32k + full native) for {len(sel)} clips...", flush=True)
    Ga, Gf = [], []
    for i, fn in enumerate(sel.fn):
        ya, _ = librosa.load(f"{SEG}/{fn}", sr=32000, mono=True); Ga.append(feats(np.pad(ya[:160000], (0, max(0, 160000 - len(ya[:160000])))), 32000))
        yn, sr = librosa.load(f"{SEG}/{fn}", sr=None, mono=True); Gf.append(feats(yn[:int(2 * sr)] if len(yn) > 2 * sr else yn, sr))
        if (i + 1) % 250 == 0: print(f"   {i+1}/{len(sel)}", flush=True)
    Ga = StandardScaler().fit_transform(np.array(Ga)); Gf = StandardScaler().fit_transform(np.array(Gf))

    print("\n  ===== FUSION TEST (NMI on same clips) =====", flush=True)
    print(f"  Perch alone                 : {best_nmi(Efm, y, ('cosine',)):.3f}", flush=True)
    print(f"  Guerrero audible alone      : {best_nmi(Ga, y):.3f}", flush=True)
    print(f"  Guerrero full-band alone    : {best_nmi(Gf, y):.3f}", flush=True)
    for w in [0.25, 0.5, 1.0, 2.0]:
        fa = best_nmi(np.hstack([Efm, w * Ga]), y, ("cosine",))
        ff = best_nmi(np.hstack([Efm, w * Gf]), y, ("cosine",))
        print(f"  fuse w={w:>4}: Perch+audible {fa:.3f} | Perch+FULL(ultrasonic) {ff:.3f}", flush=True)


if __name__ == "__main__":
    main()
