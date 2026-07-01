#!/usr/bin/env python3
"""
54_birdweather_benchmark_score.py — score the EarthChirp recognizer on the BirdWeather/BirdNET benchmark and
compare to the incumbent (BirdNET). Embeds each benchmark soundscape clip with frozen Perch, scores it against
the EarthChirp insect prototype library (cosine to species+genus prototypes), and reports the 3-set metrics:

  positive_insect        (BirdNET insect dets)     -> EarthChirp RECALL + genus agreement  (insects present)
  negative_bird_offseason(off-season bird clips)   -> EarthChirp FALSE-POSITIVE rate       (insects silent)
  breadth_bird_inseason  (in-season bird clips)    -> insects EarthChirp finds that BirdNET binned as "bird"

Detection score per clip = max cosine to the SPECIES+GENUS insect prototypes. Threshold tau calibrated on the
negative set (95th pct -> ~5% FPR), exactly as the A2O off-season calibration. Also AUROC(positive vs negative).
Checkpointed embed (resumable). Source clips: 43_birdweather_benchmark_pull.py; protos: 52_build_global_reflib.py.
USAGE: python3 54_birdweather_benchmark_score.py --clips <bw_benchmark_clips.parquet> --reflib <global> --out <stem>
"""
import argparse, os, tempfile, time, numpy as np, pandas as pd, requests, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import roc_auc_score

SR = 32000; WIN = 5 * SR; H = {"User-Agent": "EarthChirp/1.0 (research; anonymous@example.org)"}


def load5s(url):
    try:
        b = requests.get(url, timeout=(8, 30), headers=H).content
        with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as f: f.write(b); p = f.name
        try: w, _ = librosa.load(p, sr=SR, mono=True)
        finally: os.unlink(p)
        if len(w) < SR: return None
        if len(w) > WIN:
            hop = WIN // 2; starts = range(0, len(w) - WIN + 1, hop)
            s = max(starts, key=lambda a: float(np.abs(w[a:a + WIN]).mean())); w = w[s:s + WIN]
        return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)
    except Exception:
        return None


def norm_sp(s): return str(s).strip().lower().replace("_", " ").split("(")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--reflib", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="perch_v2_cpu")
    ap.add_argument("--dl_workers", type=int, default=16); ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    clips = pd.read_parquet(os.path.expanduser(args.clips)).dropna(subset=["audio_url"]).reset_index(drop=True)

    # resume
    embp, idxp = f"{out}_clip_emb.npy", f"{out}_clip_index.parquet"
    done, embs, meta = set(), [], []
    if os.path.exists(idxp):
        prev = pd.read_parquet(idxp); done = set(prev.audio_url); meta = prev.to_dict("records")
        embs = list(np.load(embp)); print(f"  resuming: {len(done)} embedded", flush=True)
    todo = clips[~clips.audio_url.isin(done)]
    print(f"  {len(todo)} clips to embed (of {len(clips)})", flush=True)

    if len(todo):
        from perch_hoplite.zoo import model_configs
        model = model_configs.load_model_by_name(args.model)
        t0 = time.time(); n = 0; bw, bm = [], []
        def flush():
            nonlocal embs, meta
            if not bw: return
            E = model.batch_embed(np.stack(bw))
            E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(bw), -1)[:, :1536]
            for e, m in zip(E, bm): embs.append(e.astype(np.float32)); meta.append(m)
            bw.clear(); bm.clear()
        with ThreadPoolExecutor(args.dl_workers) as ex:
            futs = {ex.submit(load5s, r.audio_url): r for r in todo.itertuples()}
            for fut in as_completed(futs):
                r = futs[fut]; w = fut.result(); n += 1
                if w is not None:
                    bw.append(w); bm.append({"audio_url": r.audio_url, "set": r.set,
                                             "bn_species": r.species, "bn_conf": r.confidence})
                    if len(bw) >= args.batch: flush()
                if n % 200 == 0:
                    flush(); np.save(embp, np.stack(embs)); pd.DataFrame(meta).to_parquet(idxp, index=False)
                    print(f"   {n}/{len(todo)}  {n/(time.time()-t0):.1f} clip/s  ({len(embs)} embedded)", flush=True)
        flush(); np.save(embp, np.stack(embs)); pd.DataFrame(meta).to_parquet(idxp, index=False)

    E = np.array(embs, np.float32); meta = pd.DataFrame(meta)
    E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)

    # insect prototypes = species + genus (the fine, identifiable ones)
    rl = os.path.expanduser(args.reflib)
    P = np.load(f"{rl}_reflib_protos.npy"); pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    fine = pidx.level.isin(["species", "genus"]).to_numpy()
    Pf = P[fine]; names = pidx[fine].name.to_numpy(); levels = pidx[fine].level.to_numpy()
    S = E @ Pf.T                                            # cosine (both L2-normed)
    meta["score"] = S.max(1)
    top = S.argmax(1); meta["pred"] = names[top]; meta["pred_level"] = levels[top]

    neg = meta[meta.set == "negative_bird_offseason"].score
    pos = meta[meta.set == "positive_insect"].score
    bre = meta[meta.set == "breadth_bird_inseason"].score
    tau = float(np.percentile(neg, 95)) if len(neg) else 0.0    # 5% FPR calibration (A2O-style)

    print("\n  ===== EarthChirp vs BirdNET on BirdWeather =====", flush=True)
    print(f"  clips embedded: {len(meta)}  | tau(5%FPR on off-season)={tau:.3f}", flush=True)
    for s in ["positive_insect", "breadth_bird_inseason", "negative_bird_offseason"]:
        d = meta[meta.set == s]
        if len(d): print(f"  {s:24s} n={len(d):4d}  detect-rate(>tau)={100*(d.score>tau).mean():4.1f}%  "
                         f"median cos={d.score.median():.3f}", flush=True)
    if len(pos) and len(neg):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; sc = np.r_[pos.values, neg.values]
        print(f"\n  AUROC(insect-present vs off-season-silent) = {roc_auc_score(y, sc):.3f}", flush=True)
    # genus agreement on positive set (BirdNET genus vs our predicted genus)
    p = meta[(meta.set == "positive_insect") & (meta.score > tau)].copy()
    if len(p):
        p["bn_g"] = p.bn_species.map(lambda x: norm_sp(x).split(" ")[0])
        p["our_g"] = p.pred.map(lambda x: norm_sp(x).split(" ")[0])
        print(f"  positive-set genus agreement (detected clips): {100*(p.bn_g==p.our_g).mean():.1f}%  (n={len(p)})", flush=True)
    print(f"\n  breadth: {100*(bre>tau).mean():.1f}% of in-season BirdNET 'bird' clips contain an EarthChirp-detected insect "
          f"BirdNET cannot name (n={len(bre)})", flush=True)
    meta.to_parquet(f"{out}_scored.parquet", index=False)
    print(f"  wrote {out}_scored.parquet", flush=True)


if __name__ == "__main__":
    main()
