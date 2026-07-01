#!/usr/bin/env python3
"""
74_guerrero_comparison.py — representation ablation against the closest competitor (Guerrero et al. 2023, MEE,
unsupervised acoustic identification). Their pipeline uses HAND-CRAFTED features — frequency descriptors
(peak/min/max) + linear-scale cepstral coefficients — then clusters. We can't run their Matlab/Windows binary,
but we can isolate the REPRESENTATION: compute Guerrero-style features on the SAME ECOSoundSet clips, cluster
with the SAME algorithm (agglomerative) we use for morphospecies, and compare cluster quality (NMI/purity)
against our frozen-Perch FM embeddings. Holding clustering fixed, only the features differ.

Fairness: both computed on the shared <=16 kHz band (what Perch sees); Guerrero's separate ultrasonic advantage
is acknowledged in the paper, not erased here. USAGE: python3 74_guerrero_comparison.py
"""
import os, glob, numpy as np, pandas as pd, librosa
from scipy.fft import dct
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi
from sklearn.preprocessing import StandardScaler

SEG = "./data/ecosoundset"; SR = 32000; WIN = 5 * SR
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def guerrero_feats(y):
    """Guerrero-style: peak/min/max freq + bandwidth + linear-frequency cepstral coefficients (LFCC, 24)."""
    S = np.abs(librosa.stft(y, n_fft=1024)) ** 2; fr = librosa.fft_frequencies(sr=SR, n_fft=1024)
    psd = S.mean(1) + 1e-12
    peak = fr[psd.argmax()]
    cum = np.cumsum(psd) / psd.sum()
    fmin = fr[np.searchsorted(cum, 0.1)]; fmax = fr[np.searchsorted(cum, 0.9)]
    cent = (fr * psd).sum() / psd.sum(); bw = np.sqrt(((fr - cent) ** 2 * psd).sum() / psd.sum())
    logS = np.log(S + 1e-9)                                  # linear-frequency cepstrum
    lfcc = dct(logS, axis=0, norm="ortho")[:24].mean(1)
    return np.concatenate([[peak, fmin, fmax, cent, bw], lfcc]).astype(np.float32)


def best_cluster(X, y, metrics=("cosine", "euclidean")):
    best = (-1, None)
    for met in metrics:
        for thr in np.linspace(0.05, 2.0, 30):
            try:
                cl = AgglomerativeClustering(n_clusters=None, metric=met, linkage="average", distance_threshold=thr).fit_predict(X)
            except Exception:
                continue
            if len(set(cl)) < 2 or len(set(cl)) > len(X) * 0.9: continue
            sc = nmi(y, cl)
            if sc > best[0]:
                df = pd.DataFrame({"c": cl, "y": y}); pur = df.groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(df)
                best = (sc, (met, thr, len(set(cl)), pur))
    return best


def main():
    have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
    d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False)
    d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
    fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
        for fn in f: rows.append({"fn": fn, "sp": sp, "rec": fn2rec[fn]})
    sel = pd.DataFrame(rows)
    Efm = np.load(f"{SEG}/fewshot_emb.npy")
    ok = np.linalg.norm(Efm, axis=1) > 0; sel, Efm = sel[ok].reset_index(drop=True), Efm[ok]
    first = sel.drop_duplicates(["rec", "sp"]).index.values   # recording-disjoint: one clip per (recording, species)
    sel, Efm = sel.iloc[first].reset_index(drop=True), Efm[first]
    y = pd.Categorical(sel.sp).codes

    print(f"  computing Guerrero-style features for {len(sel)} clips...", flush=True)
    G = []
    for i, fn in enumerate(sel.fn):
        ya, _ = librosa.load(f"{SEG}/{fn}", sr=SR, mono=True)
        ya = np.pad(ya[:WIN], (0, max(0, WIN - len(ya[:WIN]))))[:WIN]
        G.append(guerrero_feats(ya))
        if (i + 1) % 200 == 0: print(f"   {i+1}/{len(sel)}", flush=True)
    G = StandardScaler().fit_transform(np.array(G))           # z-score hand features

    gb = best_cluster(G, y); fb = best_cluster(l2(Efm), y, metrics=("cosine",))
    print("\n  ===== REPRESENTATION ABLATION vs Guerrero (same clips, same clustering) =====", flush=True)
    print(f"  Guerrero-style features (freq + LFCC, {G.shape[1]}-d): NMI {gb[0]:.3f}  (purity {gb[1][3]:.2f}, {gb[1][2]} clusters, {gb[1][0]})", flush=True)
    print(f"  EarthChirp frozen-Perch embeddings (1536-d)         : NMI {fb[0]:.3f}  (purity {fb[1][3]:.2f}, {fb[1][2]} clusters)", flush=True)
    print(f"  --> FM embeddings {'WIN' if fb[0] > gb[0] else 'LOSE'} by {fb[0]-gb[0]:+.3f} NMI", flush=True)


if __name__ == "__main__":
    main()
