#!/usr/bin/env python3
"""
76_fusion_ultrasonic_subset.py — the decisive integration check: does fusing FULL-BAND hand-features (which see
>16 kHz) help clustering specifically for ULTRASONIC species, where Perch's 16 kHz ceiling is weakest? If yes,
hand-feature integration earns a targeted role; if no, fusion is redundant everywhere and EarthChirp uses the
embedding alone. Splits the ECOSoundSet eval species into ultrasonic (median call >16 kHz) vs audible (<10 kHz).
USAGE: python3 76_fusion_ultrasonic_subset.py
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


def best_nmi(X, y, mets=("cosine",)):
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
    spf = d.groupby("sp").annotation_max_freq.median()
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
        band = "ultra" if spf[sp] > 16000 else ("audible" if spf[sp] < 10000 else "mid")
        for fn in f: rows.append({"fn": fn, "sp": sp, "band": band})
    sel = pd.DataFrame(rows); Efm = np.load(f"{SEG}/fewshot_emb.npy")
    ok = np.linalg.norm(Efm, axis=1) > 0; sel, Efm = sel[ok].reset_index(drop=True), l2(Efm[ok])

    if os.path.exists(f"{SEG}/gfull_cache.npy"):
        Gf = np.load(f"{SEG}/gfull_cache.npy")
    else:
        print("  computing full-band hand-features...", flush=True); Gf = []
        for i, fn in enumerate(sel.fn):
            yn, sr = librosa.load(f"{SEG}/{fn}", sr=None, mono=True)
            Gf.append(feats(yn[:int(2 * sr)] if len(yn) > 2 * sr else yn, sr))
            if (i + 1) % 250 == 0: print(f"   {i+1}/{len(sel)}", flush=True)
        Gf = np.array(Gf); np.save(f"{SEG}/gfull_cache.npy", Gf)
    Gf = StandardScaler().fit_transform(Gf)

    print("\n  ===== FUSION on ULTRASONIC vs AUDIBLE subsets (NMI) =====", flush=True)
    for band in ["ultra", "audible"]:
        m = (sel.band == band).values
        if m.sum() < 40: continue
        y = pd.Categorical(sel.sp[m]).codes
        perch = best_nmi(Efm[m], y)
        fused = max(best_nmi(np.hstack([Efm[m], w * Gf[m]]), y) for w in [0.25, 0.5, 1.0])
        nsp = sel.sp[m].nunique()
        print(f"  {band:8s} ({nsp} sp, n={m.sum()}): Perch {perch:.3f} -> Perch+fullband {fused:.3f}  ({fused-perch:+.3f})", flush=True)


if __name__ == "__main__":
    main()
