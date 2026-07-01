#!/usr/bin/env python3
"""
08_spotcheck.py — build a human spot-check sheet to estimate the A2O detector's FALSE-POSITIVE RATE.

For a chosen cicada species, pulls the top-activity A2O detections (from 26's output, by rec_id), downloads
each flagged segment, and renders a side-by-side spectrogram [InsectSet459 REFERENCE | A2O DETECTION] PNG +
saves the A2O audio. The reviewer plays/looks and marks match (1) / no-match (0) in review.csv -> precision.
Makes validation a "match-to-reference" task, not blind cicada ID. Reviewer-required false-positive estimate.

USAGE: python3 08_spotcheck.py --activity <stem>_a2o_activity.parquet --insect_stem <perch stem> \
         --species Aleeta_curvicosta --topk 20 --out <review_dir>
"""
import argparse, io, os, numpy as np, pandas as pd, requests, soundfile as sf, librosa
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

API = "https://api.acousticobservatory.org"
SR, WIN_S = 32000, 5.0; WIN = int(SR * WIN_S)


def mel_db(w, sr=SR):
    m = librosa.feature.melspectrogram(y=w, sr=sr, n_mels=128, fmin=200, fmax=sr / 2, n_fft=1024,
                                       hop_length=max(1, len(w) // 256))
    return librosa.power_to_db(m + 1e-10)


def ref_mel(insect_stem, species):
    """A reference mel for the species from the InsectSet459 spectrogram table (already on disk)."""
    specs = np.load(f"{insect_stem}_spec.npy", mmap_mode="r")
    idx = pd.read_parquet(f"{insect_stem}_spec_index.parquet")
    rows = np.where(idx.species.to_numpy() == species)[0]
    return np.asarray(specs[rows[0]]) if len(rows) else None


def a2o_clip(rec_id, offset=30.0):
    url = f"{API}/audio_recordings/{rec_id}/media.flac?start_offset={offset:.1f}&end_offset={offset + WIN_S:.1f}"
    w, sr = sf.read(io.BytesIO(requests.get(url, timeout=40).content))
    if w.ndim > 1: w = w.mean(1)
    if sr != SR: w = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=SR)
    return (np.pad(w, (0, WIN - len(w)))[:WIN] if len(w) < WIN else w[:WIN]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--insect_stem", required=True)
    ap.add_argument("--species", required=True); ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = os.path.expanduser(args.out); os.makedirs(out, exist_ok=True)
    df = pd.read_parquet(os.path.expanduser(args.activity))
    sub = df[df.species == args.species].sort_values("activity", ascending=False)
    # top-K high-confidence + a few mid/low to find the threshold
    n = args.topk
    pick = pd.concat([sub.head(n), sub.iloc[len(sub) // 2: len(sub) // 2 + n // 4],
                      sub.tail(n // 4)]).drop_duplicates("rec_id")
    ref = ref_mel(os.path.expanduser(args.insect_stem), args.species)
    print(f"{args.species}: {len(sub)} detections | reviewing {len(pick)} (top {n} + mid + low)", flush=True)

    rev = []
    for r, (_, row) in enumerate(pick.iterrows()):
        rid = int(row.rec_id)
        try:
            dur = float(requests.get(f"{API}/audio_recordings/{rid}", timeout=20).json()["data"]["duration_seconds"])
            w = a2o_clip(rid, offset=max(5.0, dur / 2 - WIN_S / 2))   # middle of the recording
        except Exception as e:
            print(f"  rec {rid} dl fail: {e}"); continue
        sf.write(f"{out}/{r:02d}_rec{rid}_act{row.activity:.2f}.flac", w, SR)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        if ref is not None:
            ax[0].imshow(ref, aspect="auto", origin="lower", cmap="magma"); ax[0].set_title(f"REFERENCE\n{args.species}", fontsize=8)
        ax[1].imshow(mel_db(w), aspect="auto", origin="lower", cmap="magma")
        ax[1].set_title(f"A2O detection rec {rid}\nact={row.activity:.3f}  {row.year_month} site {row.site}", fontsize=8)
        for a in ax: a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(f"{out}/{r:02d}_rec{rid}.png", dpi=110); plt.close(fig)
        rev.append({"idx": r, "rec_id": rid, "species": args.species, "year_month": row.year_month,
                    "site": int(row.site), "activity": round(float(row.activity), 3), "match_1_or_0": ""})
    pd.DataFrame(rev).to_csv(f"{out}/review.csv", index=False)
    print(f"\n  wrote {len(rev)} review pairs -> {out}/ (PNGs + .flac + review.csv)", flush=True)
    print(f"  REVIEW: open each *.png (reference vs A2O), play the .flac, fill match_1_or_0 in review.csv.", flush=True)
    print(f"  Then precision = mean(match) over the top-{n}; the activity where matches stop = your threshold.", flush=True)


if __name__ == "__main__":
    main()
