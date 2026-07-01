#!/usr/bin/env python3
"""
55_ecosoundset_benchmark.py — the RIGOROUS EarthChirp evaluation on ECOSoundSet (Funosas et al. 2026, Zenodo
15043892): an independent, finely-annotated European Orthoptera+Cicadidae corpus with NO leakage into our
library (their own focal recordings, not the xeno-canto subset). Two clean tests on the held-out TEST split:

  ID ACCURACY  : insect-present segments (Orthoptera/Cicadidae) -> does EarthChirp name the right species/genus?
  FALSE-POSITIVE: segments with ZERO insect annotation (wind/bat/bird/frog/anthropophony, SAME recordings) ->
                  does EarthChirp wrongly fire an insect detection? tau from these = honest FPR / specificity.

Same-recording negatives (insect-present vs insect-absent share recorder/site/session) remove the geographic
confound that inflated the BirdWeather AUROC. Segments are pre-cut 4 s WAVs in Split recordings*.tar.gz.
USAGE: python3 55_ecosoundset_benchmark.py --segdir <ecosoundset> --csv <annotated_audio_segments.csv>
       --reflib <global> --out <stem> [--n_present 1500 --n_absent 1500]
"""
import argparse, os, glob, time, numpy as np, pandas as pd, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import roc_auc_score

SR = 32000; WIN = 5 * SR
INSECT = {"Orthoptera", "Hemiptera"}                       # Hemiptera here = Cicadidae (cicadas)
NEG = {"Chiroptera", "Geophony", "Anthropophony", "Passeriformes", "Anura", "Mammalia",
       "Strigiformes", "Coraciiformes", "Caprimulgiformes", "Piciformes", "Accipitriformes"}


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        if len(w) > WIN: w = w[:WIN]
        return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)
    except Exception:
        return None


def norm(s): return str(s).strip().lower().replace("_", " ").split("(")[0].strip()


def embed(paths, model, dl=12, batch=16):
    embs, keep = [], []
    bw, bk = [], []
    def flush():
        if not bw: return
        E = model.batch_embed(np.stack(bw))
        E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(bw), -1)[:, :1536]
        for e, k in zip(E, bk): embs.append(e); keep.append(k)
        bw.clear(); bk.clear()
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(dl) as ex:
        futs = {ex.submit(load5s, p): i for i, p in enumerate(paths)}
        for fut in as_completed(futs):
            i = futs[fut]; w = fut.result(); n += 1
            if w is not None:
                bw.append(w); bk.append(i)
                if len(bw) >= batch: flush()
            if n % 300 == 0: print(f"   {n}/{len(paths)} {n/(time.time()-t0):.1f}/s", flush=True)
    flush()
    return np.array(embs, np.float32), np.array(keep, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segdir", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--reflib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_present", type=int, default=1500); ap.add_argument("--n_absent", type=int, default=1500)
    ap.add_argument("--model", default="perch_v2_cpu")
    args = ap.parse_args()
    segdir = os.path.expanduser(args.segdir); out = os.path.expanduser(args.out)
    have = {os.path.basename(p) for p in glob.glob(f"{segdir}/*.wav")}     # only segments in THIS archive
    print(f"  {len(have)} segment wavs extracted", flush=True)

    d = pd.read_csv(os.path.expanduser(args.csv), low_memory=False)
    d = d[d.subset == "test"]                                              # held-out test split
    # per segment file: the set of categories + insect species label (if any)
    g = d.groupby("audio_segment_file_name")
    cats = g.label_category.apply(lambda x: set(x.dropna()))
    # insect-present = has any insect category; species = first insect label
    present, absent = [], []
    for fn, cs in cats.items():
        if fn not in have: continue
        if cs & INSECT:
            sub = d[(d.audio_segment_file_name == fn) & (d.label_category.isin(INSECT))]
            present.append((fn, norm(sub.iloc[0].label)))
        elif cs and not (cs & INSECT) and cs <= NEG:                      # ONLY non-insect sounds
            absent.append(fn)
    rng = np.random.RandomState(0)
    if len(present) > args.n_present: present = [present[i] for i in rng.choice(len(present), args.n_present, False)]
    if len(absent) > args.n_absent: absent = [absent[i] for i in rng.choice(len(absent), args.n_absent, False)]
    print(f"  insect-present test segs: {len(present)} | clean-absent test segs: {len(absent)}", flush=True)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name(args.model)

    pres_paths = [f"{segdir}/{fn}" for fn, _ in present]; pres_sp = [sp for _, sp in present]
    abs_paths = [f"{segdir}/{fn}" for fn in absent]
    print("  embedding insect-present...", flush=True); Ep, kp = embed(pres_paths, model)
    Ep = Ep / np.clip(np.linalg.norm(Ep, axis=1, keepdims=True), 1e-9, None)
    pres_sp = [pres_sp[i] for i in kp]
    if abs_paths:
        print("  embedding clean-absent...", flush=True); Ea, ka = embed(abs_paths, model)
        Ea = Ea / np.clip(np.linalg.norm(Ea, axis=1, keepdims=True), 1e-9, None)
    else:
        Ea = np.zeros((0, Ep.shape[1]), np.float32)

    rl = os.path.expanduser(args.reflib)
    P = np.load(f"{rl}_reflib_protos.npy"); pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    fine = pidx.level.isin(["species", "genus"]).to_numpy()
    Pf = P[fine]; names = pidx[fine].name.to_numpy(); lvl = pidx[fine].level.to_numpy()
    sp_only = pidx[fine].level.eq("species").to_numpy()

    # ID accuracy (ungated) — top-1 species/genus vs ECOSoundSet truth. ECOSoundSet is insect-only so no FPR here.
    Ps = Pf[sp_only]; Pn = names[sp_only]
    score_p = (Ep @ Pf.T).max(1)
    pred_sp = Pn[(Ep @ Ps.T).argmax(1)]
    pres_sp = np.array(pres_sp)
    truth_g = np.array([s.split(" ")[0] for s in pres_sp])
    pred_g = np.array([s.split(" ")[0] for s in pred_sp])
    in_lib = np.array([s in set(Pn) for s in pres_sp])                    # is the truth species in our library at all?

    print("\n  ===== EarthChirp ID accuracy on ECOSoundSet (independent European, no leakage) =====", flush=True)
    print(f"  n insect-present segments scored: {len(pres_sp)}", flush=True)
    print(f"  truth species present in EarthChirp library: {100*in_lib.mean():.1f}%  "
          f"(ceiling on species top-1)", flush=True)
    print(f"  species top-1 (all)        : {100*(pred_sp==pres_sp).mean():.1f}%", flush=True)
    print(f"  species top-1 (truth in-lib): {100*(pred_sp[in_lib]==pres_sp[in_lib]).mean():.1f}%  (n={in_lib.sum()})", flush=True)
    print(f"  genus   top-1 (all)        : {100*(pred_g==truth_g).mean():.1f}%", flush=True)
    print(f"  genus   top-1 (truth in-lib): {100*(pred_g[in_lib]==truth_g[in_lib]).mean():.1f}%", flush=True)

    if len(Ea):                                                           # only if clean negatives exist
        score_a = (Ea @ Pf.T).max(1)
        tau = float(np.percentile(score_a, 95)); fpr = float((score_a > tau).mean())
        y = np.r_[np.ones(len(score_p)), np.zeros(len(score_a))]; sc = np.r_[score_p, score_a]
        print(f"\n  FPR on clean non-insect: {100*fpr:.1f}% (tau={tau:.3f}) | "
              f"AUROC(insect vs non-insect) = {roc_auc_score(y, sc):.3f}", flush=True)

    pd.DataFrame({"file": [present[i][0] for i in kp], "truth": pres_sp, "pred": pred_sp,
                  "score": score_p, "in_lib": in_lib}).to_parquet(f"{out}_present_scored.parquet", index=False)
    print(f"\n  wrote {out}_present_scored.parquet", flush=True)


if __name__ == "__main__":
    main()
