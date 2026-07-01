#!/usr/bin/env python3
"""
56_esc50_specificity.py — EarthChirp specificity / false-positive test on ESC-50 (Piczak 2015), the standard
environmental-sound benchmark. Does EarthChirp wrongly fire "insect" on non-insect audio? Tiered by label
certainty (ESC-50 clips are curated single-category, so labels are trustworthy):

  POSITIVE CONTROL  crickets, insects                 -> EarthChirp MUST fire (validates the test works)
  BIOPHONY (hard)   birds (chirping_birds/crow/hen/rooster), frog, mammals -> the meaningful FP test; Perch is
                    bird-trained so bird->insect confusion probes the embedding's biophony separation
  MECHANICAL (calib) engine/vacuum/keyboard/siren/... -> certainly insect-free -> calibrate tau (5% here)
  GEOPHONY          rain/wind/sea_waves/thunderstorm   -> low insect risk

Detection score = max cosine to EarthChirp species+genus insect prototypes. tau calibrated on MECHANICAL.
Outputs per-clip scores so fired biophony clips can be spot-checked. This is the BEFORE (insect-only design);
adding a non-insect outgroup is the AFTER.  USAGE: python3 56_esc50_specificity.py --esc50 <dir> --reflib <global> --out <stem>
"""
import argparse, os, time, numpy as np, pandas as pd, librosa, glob
from concurrent.futures import ThreadPoolExecutor, as_completed

SR = 32000; WIN = 5 * SR
TIER = {
    "crickets": "positive", "insects": "positive",
    "chirping_birds": "bird", "crow": "bird", "hen": "bird", "rooster": "bird",
    "frog": "frog", "cat": "mammal", "dog": "mammal", "cow": "mammal", "pig": "mammal", "sheep": "mammal",
    "rain": "geophony", "wind": "geophony", "sea_waves": "geophony", "thunderstorm": "geophony",
    "crackling_fire": "geophony",
}
# everything else = mechanical/human (certainly insect-free) -> calibration tier
def tier_of(cat): return TIER.get(cat, "mechanical")


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        if len(w) > WIN:
            hop = WIN // 2; st = range(0, len(w) - WIN + 1, hop)
            s = max(st, key=lambda a: float(np.abs(w[a:a + WIN]).mean())); w = w[s:s + WIN]
        return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50", required=True); ap.add_argument("--reflib", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="perch_v2_cpu")
    args = ap.parse_args()
    esc = os.path.expanduser(args.esc50); out = os.path.expanduser(args.out)
    meta = pd.read_csv(glob.glob(f"{esc}/**/esc50.csv", recursive=True)[0])
    audiodir = os.path.dirname(glob.glob(f"{esc}/**/*.wav", recursive=True)[0])
    meta["tier"] = meta.category.map(tier_of)
    meta["path"] = meta.filename.map(lambda f: f"{audiodir}/{f}")

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name(args.model)
    paths = meta.path.tolist(); embs, keep = [], []
    bw, bk = [], []
    def flush():
        if not bw: return
        E = model.batch_embed(np.stack(bw))
        E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(bw), -1)[:, :1536]
        for e, k in zip(E, bk): embs.append(e); keep.append(k)
        bw.clear(); bk.clear()
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(load5s, p): i for i, p in enumerate(paths)}
        for fut in as_completed(futs):
            i = futs[fut]; w = fut.result(); n += 1
            if w is not None:
                bw.append(w); bk.append(i)
                if len(bw) >= 16: flush()
            if n % 300 == 0: print(f"   {n}/{len(paths)} {n/(time.time()-t0):.1f}/s", flush=True)
    flush()
    E = np.array(embs, np.float32); E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)
    m = meta.iloc[keep].reset_index(drop=True)

    rl = os.path.expanduser(args.reflib)
    P = np.load(f"{rl}_reflib_protos.npy"); pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    fine = pidx.level.isin(["species", "genus"]).to_numpy()
    Pf = P[fine]
    m["score"] = (E @ Pf.T).max(1)

    mech = m[m.tier == "mechanical"].score
    tau = float(np.percentile(mech, 95))                                  # 5% FP on certainly-insect-free
    print(f"\n  ===== EarthChirp specificity on ESC-50 (BEFORE: insect-only design) =====", flush=True)
    print(f"  clips scored: {len(m)} | tau (95th pct of MECHANICAL) = {tau:.3f}", flush=True)
    print(f"  {'tier':12s} {'n':>4s} {'fire-rate(>tau)':>16s}  median-cos", flush=True)
    for t in ["positive", "bird", "frog", "mammal", "geophony", "mechanical"]:
        d = m[m.tier == t]
        if len(d): print(f"  {t:12s} {len(d):4d} {100*(d.score>tau).mean():15.1f}%  {d.score.median():.3f}", flush=True)
    # by category for biophony (where do FPs concentrate?)
    print("\n  biophony fire-rate by category:", flush=True)
    for cat in ["chirping_birds", "crow", "hen", "rooster", "frog"]:
        d = m[m.category == cat]
        if len(d): print(f"    {cat:16s} {100*(d.score>tau).mean():5.1f}% fired  ({(d.score>tau).sum()}/{len(d)})", flush=True)
    m[["filename", "category", "tier", "score"]].assign(fired=m.score > tau).to_parquet(f"{out}_esc50_scored.parquet", index=False)
    print(f"\n  wrote {out}_esc50_scored.parquet  (inspect fired biophony clips for spot-check)", flush=True)


if __name__ == "__main__":
    main()
