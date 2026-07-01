#!/usr/bin/env python3
"""
78_ultrasonic_fusion_species.py — can ONE unified representation handle both normal AND ultrasonic insect callers,
and is an ADAPTIVE band-shift (we know where each call's energy is) better than a blind time-expansion?

Strengthens 77 on bci_katydid (Madhusudhana, Klinck & Symes 2024: focal recordings under species sub-dirs, 31
species, ~4.5k calls, 96 kHz) — real species labels + a properly powered audible control. Recording-disjoint
split. Per call we MEASURE peak frequency, then compare four representations, separately for ULTRASONIC
(peak>16 kHz, Perch-blind) and AUDIBLE (peak<10 kHz) calls:
  - baseband   : real-time window resampled 96k->32k (drops >16 kHz)
  - TE x3      : blind fold of 0-48 kHz into band (resample 96k->96k, feed AS 32k). COMPRESSES freqs (/3).
  - ADAPTIVE   : we bandpass each call around its measured peak and HETERODYNE that band down into Perch's
                 sweet spot (s' = LP[s . cos(2*pi*(peak-target)*t)]). TRANSLATES, so bandwidth is preserved
                 (a 30-40 kHz call -> ~2-12 kHz, not squished). Audible calls (peak<=16 kHz) route to baseband
                 unchanged, so the shift can never hurt normal callers.
  - CONCAT     : [L2(baseband) || L2(ADAPTIVE)] -> the unified EarthChirp rep.
Win conditions: ADAPTIVE >= TE x3 on ULTRASONIC (targeted heterodyne beats blind compression); CONCAT ~= baseband
on AUDIBLE and ~= ADAPTIVE on ULTRASONIC (one rep, no frequency routing needed downstream).

Source: bci_katydid (Madhusudhana et al. 2024). USAGE: python3 78_ultrasonic_fusion_species.py [--cap 55] [--min_n 25]
"""
import argparse, os, glob, numpy as np, pandas as pd, soundfile as sf, librosa
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi

NAT, SR, WIN = 96000, 32000, 5 * 32000
TARGET = 6000                                   # heterodyne lands each call's peak near 6 kHz (Perch sweet spot)
B = "./data/datasets/bci_katydid"
l2 = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def parse_focal():
    rows = []
    for t in glob.glob(f"{B}/seltabs/focal/*/*.txt"):
        sp = os.path.basename(os.path.dirname(t))
        try: d = pd.read_csv(t, sep="\t", dtype=str, on_bad_lines="skip")
        except Exception: continue
        if "View" in d.columns and d["View"].notna().any():
            d = d[d["View"].astype(str).str.contains("Spectrogram", na=False)]
        for _, r in d.iterrows():
            bf = str(r.get("Begin File", "")).strip()
            try:
                v = str(r.get("File Offset (s)", "")).strip()
                off = float(v) if v not in ("", "nan") else (float(r["Begin Time (s)"]) + float(r["End Time (s)"])) / 2
            except Exception:
                continue
            if bf and bf != "nan":
                rows.append({"sp": sp, "off": off, "bf": bf})
    return pd.DataFrame(rows)


def peakfreq(seg):
    if len(seg) < 256: return 0.0
    S = np.abs(librosa.stft(seg.astype(np.float32), n_fft=1024)) ** 2
    fr = librosa.fft_frequencies(sr=NAT, n_fft=1024)
    return float(fr[(S.mean(1) + 1e-12).argmax()])


def bandpass(y, lo, hi):
    lo = max(50.0, lo); hi = min(hi, NAT / 2 - 200)
    if hi <= lo: return y
    sos = butter(4, [lo, hi], btype="band", fs=NAT, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def adaptive(seg_native, peak):
    """Heterodyne the call's band down to Perch's sweet spot; audible calls pass through as baseband."""
    if peak <= 16000:
        a = librosa.resample(seg_native, orig_sr=NAT, target_sr=SR) if len(seg_native) else np.zeros(WIN, np.float32)
    else:
        yb = bandpass(seg_native, peak - 10000, peak + 10000)
        t = np.arange(len(yb), dtype=np.float32) / NAT
        ys = yb * np.cos(2 * np.pi * (peak - TARGET) * t)          # translate band down (bandwidth preserved)
        a = librosa.resample(ys, orig_sr=NAT, target_sr=SR)        # resample's AA low-pass at 16 kHz keeps shifted band
    return np.pad(a, (0, max(0, WIN - len(a))))[:WIN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=55); ap.add_argument("--min_n", type=int, default=25)
    args = ap.parse_args()
    seg = parse_focal()
    audio = {os.path.basename(p): p for p in glob.glob(f"{B}/audio/focal/*/*.wav")}
    seg = seg[seg.bf.isin(audio)].copy()
    cnt = seg.sp.value_counts(); nrec = seg.groupby("sp").bf.nunique()
    good = set(cnt[cnt >= args.min_n].index) & set(nrec[nrec >= 2].index)
    seg = seg[seg.sp.isin(good)]
    seg = seg.groupby("sp", group_keys=False).apply(lambda g: g.sample(min(len(g), args.cap), random_state=0)).reset_index(drop=True)
    print(f"  {len(seg)} calls | {seg.sp.nunique()} species (>= {args.min_n} & >= 2 recs) | {seg.bf.nunique()} recordings", flush=True)

    cache = {}
    def load(fn):
        if fn not in cache:
            w = sf.read(audio[fn])[0]
            cache[fn] = (w.mean(1) if w.ndim > 1 else w).astype(np.float32)
        return cache[fn]

    bb, te3, adp, sp, rec, pk = [], [], [], [], [], []
    for i, r in enumerate(seg.itertuples()):
        w = load(r.bf); c = int(r.off * NAT)
        a = w[max(0, c - 5 * NAT // 2): c + 5 * NAT // 2]
        p = peakfreq(a); pk.append(p)
        ab = librosa.resample(a, orig_sr=NAT, target_sr=SR) if len(a) else np.zeros(WIN, np.float32)
        bb.append(np.pad(ab, (0, max(0, WIN - len(ab))))[:WIN])
        sN = w[max(0, c - WIN // 2): c + WIN // 2]
        te3.append(np.pad(sN, (0, max(0, WIN - len(sN))))[:WIN])               # blind TE x3
        adp.append(adaptive(w[max(0, c - 5 * NAT // 2): c + 5 * NAT // 2], p))  # adaptive band-shift
        sp.append(r.sp); rec.append(r.bf)
        if (i + 1) % 300 == 0: print(f"    prepped {i+1}/{len(seg)}", flush=True)
    sp, rec, pk = np.array(sp), np.array(rec), np.array(pk)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2_cpu")
    def embed(wavs, tag):
        out = []
        for i in range(0, len(wavs), 16):
            E = model.batch_embed(np.stack(wavs[i:i + 16]))
            out.append(np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(wavs[i:i + 16]), -1)[:, :1536])
            if (i + 16) % 320 == 0: print(f"    {tag} {i+16}/{len(wavs)}", flush=True)
        return l2(np.vstack(out))
    print("  embedding baseband ...", flush=True); Ebb = embed(bb, "bb")
    print("  embedding TE x3 ...", flush=True); Et3 = embed(te3, "te3")
    print("  embedding ADAPTIVE ...", flush=True); Ead = embed(adp, "adp")
    Ecat = l2(np.hstack([Ebb, Ead]))
    np.savez(f"{B}/te78_cache.npz", Ebb=Ebb, Et3=Et3, Ead=Ead, sp=sp, rec=rec, pk=pk)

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

    print(f"\n  peak split: ultrasonic(>16k)={int((pk>16000).sum())} audible(<10k)={int((pk<10000).sum())} mid={int(((pk>=10000)&(pk<=16000)).sum())}", flush=True)
    print("\n  ===== ADAPTIVE band-shift vs TE vs unified, RECORDING-DISJOINT =====", flush=True)
    for band, mask in (("ULTRASONIC (peak>16kHz)", pk > 16000), ("AUDIBLE (peak<10kHz)", pk < 10000), ("ALL", np.ones(len(pk), bool))):
        if mask.sum() < 40:
            print(f"\n  {band}: only {int(mask.sum())} calls — skipped", flush=True); continue
        y, g = sp[mask], rec[mask]; k = len(set(y))
        print(f"\n  {band}: n={int(mask.sum())}, {k} species, {len(set(g))} recs, chance ~{100/k:.1f}%", flush=True)
        for name, E in (("baseband", Ebb), ("TE x3 (blind fold)", Et3), ("ADAPTIVE (heterodyne)", Ead), ("CONCAT baseband+ADAPT", Ecat)):
            print(f"    {name:24s}: NCC {100*ncc(E[mask], y, g):5.1f}% | cluster NMI {cnmi(E[mask], y):.3f}", flush=True)


if __name__ == "__main__":
    main()
