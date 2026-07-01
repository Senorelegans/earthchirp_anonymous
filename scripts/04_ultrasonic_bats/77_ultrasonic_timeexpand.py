#!/usr/bin/env python3
"""
77_ultrasonic_timeexpand.py — does TIME-EXPANSION (fold ultrasonic into Perch's 0-16 kHz band) unlock
ultrasonic insects for the frozen-Perch pipeline? This is the CORRECTED successor to 47_ultrasonic_test.py.

Motivation: Sarkar et al. (ESP, "Beyond the Baseband", arXiv:2604.27936, 2026) show that for purely-ULTRASONIC
callers (bats), TIME-EXPANSION beats both the raw baseband AND their fancier multi-band fusion (TE produces
near-orthogonal features carrying the genuinely new >baseband information). They motivate with insects (calls
to 100 kHz) but never test an insect dataset and never test Perch. We do exactly that here.

Why 47 was inconclusive (re-read of its source): 47's "downshift" IS time-expansion (factor 3), but it used a
RANDOM train/test split -> calls from the same recording landed in both train and test, so recording-identity
(background hum) leaked into the morphotag label and BASEBAND already scored high by cheating on background.
The fix here: (1) select GENUINELY ultrasonic calls (Low Freq > 16 kHz, so baseband-Perch is blind to the call
fundamental); (2) RECORDING-DISJOINT split (GroupShuffleSplit by Begin File) so background can't leak; (3) an
AUDIBLE-band control subset (High Freq < 14 kHz) where TE should give NO benefit (sanity that TE isn't just
generically better). Headline we expect: on recording-disjoint ULTRASONIC calls, baseband -> ~chance, TE recovers.

TE implementation: to time-expand by factor F (divide all frequencies by F, mapping 0..16F kHz into 0..16 kHz),
resample native 96 kHz audio to 32000*F Hz (anti-aliased low-pass keeps 0..16F kHz), then FEED that array to
Perch AS IF 32 kHz (no further resample). F=3 -> resample 96k->96k (no-op) then feed-as-32k == 47's downshift,
keeps 0..48 kHz. F=2 -> resample 96k->64k then feed-as-32k, keeps 0..32 kHz.

Data: neotropical_katydids (27 BCI clips @ 96 kHz + Raven FINAL_v5 selection tables with Analyst Tag morphotags,
Low/High Freq per call). Source: BCI Panama katydid soundscape (ter Hofstede / Symes et al.).
USAGE: python3 77_ultrasonic_timeexpand.py [--dir <neotropical_katydids>] [--min_n 30] [--cap 70] [--min_recs 2]
"""
import argparse, os, glob, numpy as np, pandas as pd, soundfile as sf, librosa
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi

NAT = 96000          # native sample rate of the BCI clips
SR = 32000           # Perch input sample rate (baseband 0-16 kHz)
WIN = 5 * SR         # Perch wants 5 s @ 32 kHz = 160000 samples
DEF_DIR = "./data/datasets/neotropical_katydids"
l2 = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def parse_tables(d):
    rows = []
    for t in glob.glob(f"{d}/*FINAL_v5.txt"):
        df = pd.read_csv(t, sep="\t", dtype=str, on_bad_lines="skip")
        df = df[df["View"].str.contains("Spectrogram", na=False)]
        for _, r in df.iterrows():
            tag = str(r.get("Analyst Tag", "")).strip()
            try:
                bt, et = float(r["Begin Time (s)"]), float(r["End Time (s)"])
                lf, hf = float(r["Low Freq (Hz)"]), float(r["High Freq (Hz)"])
            except Exception:
                continue
            if not tag or tag == "nan" or tag.startswith("?"):   # drop uncertain morphotags
                continue
            rows.append({"tag": tag, "t": (bt + et) / 2, "lf": lf, "hf": hf,
                         "rec": str(r.get("Begin File", "")).strip()})
    return pd.DataFrame(rows)


def windows(seg, d):
    """Return per-call (baseband, TE2, TE3) 5s@32k waveforms, plus tags/recs aligned."""
    cache = {}
    def load(fn):
        if fn not in cache:
            p = os.path.join(d, fn)
            w = sf.read(p)[0] if os.path.exists(p) else None
            if w is not None and w.ndim > 1: w = w.mean(1)
            cache[fn] = None if w is None else w.astype(np.float32)
        return cache[fn]

    def te(seg_native, F):
        """time-expand by F: resample native->32k*F (anti-alias keeps 0..16F kHz), then feed AS 32k."""
        tsr = SR * F
        a = librosa.resample(seg_native, orig_sr=NAT, target_sr=tsr) if tsr != NAT else seg_native
        return np.pad(a, (0, max(0, WIN - len(a))))[:WIN]

    bb, t2, t3, tags, recs, lf = [], [], [], [], [], []
    for _, r in seg.iterrows():
        w = load(r.rec)
        if w is None: continue
        c = int(r.t * NAT)
        # BASEBAND: real-time 5 s window, resample 96k->32k (low-pass drops >16 kHz)
        a = w[max(0, c - 5 * NAT // 2): c + 5 * NAT // 2]
        a = librosa.resample(a, orig_sr=NAT, target_sr=SR) if len(a) else np.zeros(WIN, np.float32)
        bb.append(np.pad(a, (0, max(0, WIN - len(a))))[:WIN])
        # TE: take native window long enough to fill WIN after expansion (WIN samples @ 32k*F native)
        for F, out in ((2, t2), (3, t3)):
            half = (WIN * NAT // (SR * F)) // 2
            sN = w[max(0, c - half): c + half]
            out.append(te(sN if len(sN) else np.zeros(2 * half, np.float32), F))
        tags.append(r.tag); recs.append(r.rec); lf.append(r.lf)
    return (np.stack(bb), np.stack(t2), np.stack(t3),
            np.array(tags), np.array(recs), np.array(lf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEF_DIR); ap.add_argument("--min_n", type=int, default=30)
    ap.add_argument("--cap", type=int, default=70); ap.add_argument("--min_recs", type=int, default=2)
    args = ap.parse_args()
    d = os.path.expanduser(args.dir)
    seg = parse_tables(d)
    # keep tags with enough calls AND present in >=min_recs recordings (so a recording-disjoint split exists)
    nrec = seg.groupby("tag").rec.nunique()
    cnt = seg.tag.value_counts()
    good = set(cnt[cnt >= args.min_n].index) & set(nrec[nrec >= args.min_recs].index)
    seg = seg[seg.tag.isin(good)].copy()
    seg = seg.groupby("tag", group_keys=False).apply(lambda g: g.sample(min(len(g), args.cap), random_state=0))
    seg = seg.reset_index(drop=True)
    print(f"  {len(seg)} calls | {seg.tag.nunique()} morphotags (>= {args.min_n} calls & >= {args.min_recs} recs)"
          f" | {seg.rec.nunique()} recordings", flush=True)
    print(f"  ultrasonic calls (LowFreq>16kHz): {(seg.lf > 16000).sum()} | audible (LowFreq<10kHz): {(seg.lf < 10000).sum()}", flush=True)

    bb, t2, t3, tags, recs, lf = windows(seg, d)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2_cpu")
    def embed(wavs):
        out = []
        for i in range(0, len(wavs), 16):
            E = model.batch_embed(np.stack(wavs[i:i + 16]))
            E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(wavs[i:i + 16]), -1)[:, :1536]
            out.append(E)
            if (i + 16) % 160 == 0: print(f"    embedded {i+16}/{len(wavs)}", flush=True)
        return l2(np.vstack(out))
    print("  embedding BASEBAND ...", flush=True); Ebb = embed(bb)
    print("  embedding TE x2 (0-32kHz) ...", flush=True); Et2 = embed(t2)
    print("  embedding TE x3 (0-48kHz) ...", flush=True); Et3 = embed(t3)
    np.savez(f"{d}/te_emb_cache.npz", Ebb=Ebb, Et2=Et2, Et3=Et3, tags=tags, recs=recs, lf=lf)

    def disjoint_ncc(E, y, groups, n_splits=5):
        """recording-disjoint nearest-centroid accuracy, averaged over grouped splits."""
        gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.35, random_state=0); accs = []
        for tr, te in gss.split(E, y, groups):
            cls = sorted(set(y[tr]) & set(y[te]))
            if len(cls) < 2: continue
            cen = l2(np.stack([E[tr][y[tr] == c].mean(0) for c in cls]))
            m = np.isin(y[te], cls)
            pred = np.array(cls)[(E[te][m] @ cen.T).argmax(1)]
            accs.append((pred == y[te][m]).mean())
        return float(np.mean(accs)) if accs else float("nan"), len(accs)

    def clust_nmi(E, y):
        b = -1
        for thr in np.linspace(0.05, 1.5, 22):
            try:
                cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                             distance_threshold=thr).fit_predict(E)
            except Exception:
                continue
            if 1 < len(set(cl)) < len(E) * 0.9: b = max(b, nmi(y, cl))
        return b

    print("\n  ===== TIME-EXPANSION on RECORDING-DISJOINT splits =====", flush=True)
    for band, mask in (("ULTRASONIC (LowFreq>16kHz)", lf > 16000),
                       ("AUDIBLE control (LowFreq<10kHz)", lf < 10000),
                       ("ALL calls", np.ones(len(lf), bool))):
        if mask.sum() < 40:
            print(f"\n  {band}: only {mask.sum()} calls — skipped", flush=True); continue
        y, g = tags[mask], recs[mask]
        k = len(set(y))
        print(f"\n  {band}: n={mask.sum()}, {k} tags, {len(set(g))} recs, chance ~{100/k:.1f}%", flush=True)
        for name, E in (("baseband (>16kHz lost)", Ebb), ("TE x2 (0-32kHz)", Et2), ("TE x3 (0-48kHz)", Et3)):
            acc, ns = disjoint_ncc(E[mask], y, g)
            nm = clust_nmi(E[mask], y)
            print(f"    {name:24s}: NCC {100*acc:5.1f}%  ({ns} splits) | cluster NMI {nm:.3f}", flush=True)


if __name__ == "__main__":
    main()
