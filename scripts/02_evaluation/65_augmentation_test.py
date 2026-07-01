#!/usr/bin/env python3
"""
65_augmentation_test.py — does AUGMENTATION-AVERAGING make prototypes/embeddings more robust to recording
conditions (and so lift cross-dataset ID) WITHOUT training? Augments are recording-condition only — added noise,
random gain, circular time-shift, mild spectral-tilt EQ — which simulate mic/site differences but DON'T touch the
insect's frequency or pulse-rate (so no pitch-shift / time-stretch).

Two tests on independent ECOSoundSet (43 species, library audio is gone so we augment the clips we have):
  (A) K=0 zero-shot, TEST-TIME AUGMENTATION: embed each incoming test clip clean vs clean+N_AUG averaged, match
      to the (frozen) library prototypes. Does TTA improve the cross-dataset name match?
  (B) K=1 few-shot, REFERENCE AUGMENTATION: local prototype from ONE ref clip, clean vs clean+N_AUG averaged.
      Does augmenting a single reference clip fix the K=1 dip?
USAGE: python3 65_augmentation_test.py
"""
import os, glob, time, numpy as np, pandas as pd, librosa

SEG = "./data/ecosoundset"; CSV = f"{SEG}/annotated_audio_segments.csv"
RL = "./data/insect_global/global"
INSECT = {"Orthoptera", "Hemiptera"}; N_TEST = 8; CAP = 22; MIN_CLIPS = 20; N_AUG = 4; SR = 32000; WIN = 5 * SR
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def augment(w, rs):
    w = w.copy()
    if rs.rand() < 0.9:                                   # additive noise at random SNR 8-25 dB
        snr = rs.uniform(8, 25); p = (w ** 2).mean() + 1e-9; npw = p / (10 ** (snr / 10))
        w = w + rs.normal(0, np.sqrt(npw), len(w)).astype(np.float32)
    w = w * rs.uniform(0.5, 1.6)                          # random gain
    w = np.roll(w, rs.randint(-SR, SR))                   # circular time-shift up to +/-1s
    if rs.rand() < 0.8:                                   # mild spectral tilt (mic EQ), no freq shift
        F = np.fft.rfft(w); tilt = np.linspace(rs.uniform(0.6, 1.0), rs.uniform(1.0, 1.5), len(F))
        w = np.fft.irfft(F * tilt, len(w)).astype(np.float32)
    m = np.abs(w).max()
    return (w / m * 0.95).astype(np.float32) if m > 0 else w


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        return np.pad(w[:WIN], (0, max(0, WIN - len(w[:WIN]))))[:WIN].astype(np.float32)
    except Exception: return None


def build_sel():
    have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
    d = pd.read_csv(CSV, low_memory=False); d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN_CLIPS].index)]
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
        for i, fn in enumerate(f): rows.append({"fn": fn, "sp": sp, "role": "test" if i < N_TEST else "ref", "ord": i - N_TEST})
    return pd.DataFrame(rows)


def main():
    sel = build_sel(); species = sorted(sel.sp.unique())
    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2_cpu")
    def emb(ws):
        X = model.batch_embed(np.stack(ws)); return np.asarray(X.embeddings if hasattr(X, "embeddings") else X).reshape(len(ws), -1)[:, :1536]

    # embed test clips: clean + N_AUG views (averaged = TTA); and one ref/species clean + N_AUG (for K=1)
    test = sel[sel.role == "test"].reset_index(drop=True)
    ref1 = sel[(sel.role == "ref") & (sel.ord == 0)].reset_index(drop=True)
    rs = np.random.RandomState(7); t0 = time.time()
    def embed_clean_and_tta(df, tag):
        clean, tta = [], []
        for i, r in enumerate(df.itertuples()):
            w = load5s(f"{SEG}/{r.fn}")
            if w is None: clean.append(None); tta.append(None); continue
            views = [w] + [augment(w, rs) for _ in range(N_AUG)]
            V = emb(views)
            clean.append(V[0]); tta.append(V.mean(0))
            if (i + 1) % 80 == 0: print(f"   {tag} {i+1}/{len(df)} {(i+1)/(time.time()-t0):.1f}/s", flush=True)
        return clean, tta
    tc, tt = embed_clean_and_tta(test, "test")
    rc, rt = embed_clean_and_tta(ref1, "ref")

    keep = [i for i, e in enumerate(tc) if e is not None]
    Ec = l2(np.array([tc[i] for i in keep])); Et = l2(np.array([tt[i] for i in keep])); yt = test.sp.values[keep]
    P = np.load(f"{RL}_reflib_protos.npy"); pidx = pd.read_parquet(f"{RL}_reflib_index.parquet")
    lib_names = pidx[pidx.level == "species"].name.values; Plib = l2(P[pidx.level.values == "species"])
    here = set(lib_names); sub = np.array([s in here for s in yt])
    cand = np.array([np.where(lib_names == s)[0][0] for s in species if s in here]); cn = np.array([s for s in species if s in here])

    def acc(E):
        S = E[sub] @ Plib[cand].T; pred = cn[S.argmax(1)]; tr = yt[sub]
        return 100 * (pred == tr).mean(), 100 * (np.array([p.split()[0] for p in pred]) == np.array([t.split()[0] for t in tr])).mean()
    print("\n  ===== (A) K=0 zero-shot: clean vs TEST-TIME-AUG =====", flush=True)
    sc, gc = acc(Ec); sa, ga = acc(Et)
    print(f"  clean : species {sc:.1f}%  genus {gc:.1f}%", flush=True)
    print(f"  +TTA  : species {sa:.1f}%  genus {ga:.1f}%   (delta {sa-sc:+.1f} / {ga-gc:+.1f})", flush=True)

    # (B) K=1: build local proto per species from its 1 ref clip, clean vs aug-averaged
    rk = [i for i, e in enumerate(rc) if e is not None]
    refsp = ref1.sp.values
    def k1_acc(refemb):
        names, protos = [], []
        for i in rk: names.append(refsp[i]); protos.append(refemb[i])
        names = np.array(names); Pl = l2(np.array(protos))
        S = Ec @ Pl.T; pred = names[S.argmax(1)]
        return 100 * (pred == yt).mean(), 100 * (np.array([p.split()[0] for p in pred]) == np.array([t.split()[0] for t in yt])).mean()
    print("\n  ===== (B) K=1 few-shot: clean ref vs AUG-AVERAGED ref =====", flush=True)
    sc1, gc1 = k1_acc(rc); sa1, ga1 = k1_acc(rt)
    print(f"  1 clean ref : species {sc1:.1f}%  genus {gc1:.1f}%", flush=True)
    print(f"  1 aug ref   : species {sa1:.1f}%  genus {ga1:.1f}%   (delta {sa1-sc1:+.1f} / {ga1-gc1:+.1f})", flush=True)


if __name__ == "__main__":
    main()
