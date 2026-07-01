#!/usr/bin/env python3
"""
100_fewshot_scaling.py — how far does few-shot species naming climb with MORE local reference data?

The earlier few-shot curve (95_fewshot_recdisjoint.py) capped at 22 clips/species and stopped at K=10. But
ECOSoundSet has a median of ~221 clips and ~30 recordings per species, so 10 was a budget we chose, not the data
limit. This re-runs the RECORDING-DISJOINT few-shot at K = 1..40 reference clips per species to find where naming
plateaus.

Design (recording-disjoint throughout):
  * one clip per recording (loudest 5-s window), up to CAP_REC recordings per species;
  * per seed, hold out N_TEST recordings as the test set (one test clip each);
  * for each K, the species prototype is the mean of min(K, available) reference clips, each from a DISTINCT
    non-test recording; the candidate set is held constant (all qualifying species), so the only thing changing
    across K is how much local data each prototype gets;
  * closed-set nearest-centroid top-1, species and genus, mean +/- s.d. over SEEDS.

Phase 1 embeds the selected clips with frozen Perch 2.0 (cached to fewshot_scaling_emb.npy); Phase 2 is the sweep.
USAGE: python3 100_fewshot_scaling.py
"""
import os, glob, numpy as np, pandas as pd

SEG = "./data/ecosoundset"
CSV = f"{SEG}/annotated_audio_segments.csv"
EMB_CACHE = f"{SEG}/fewshot_scaling_emb.npy"
IDX_CACHE = f"{SEG}/fewshot_scaling_idx.parquet"
INSECT = {"Orthoptera", "Hemiptera"}
MIN_CLIPS = 20            # species inclusion, same as the original few-shot
CAP_REC = 80             # max recordings (=clips) embedded per species, to bound compute
N_TEST = 8               # held-out test recordings per species (one clip each)
SEEDS = 5
K_LIST = [1, 2, 5, 10, 15, 20, 30, 40]
SR, WIN = 32000, 5 * 32000
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def load5s(path):
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(1)
    if sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    if len(w) > WIN:
        hop = WIN // 2
        starts = range(0, len(w) - WIN + 1, hop)
        s = max(starts, key=lambda a: float(np.abs(w[a:a + WIN]).mean()))
        w = w[s:s + WIN]
    return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)


def select_clips():
    have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
    d = pd.read_csv(CSV, low_memory=False)
    d = d[d.label_category.isin(INSECT)].copy()
    d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN_CLIPS].index)]
    d["rec"] = d.recording_id.astype(str)
    rng = np.random.RandomState(0); rows = []
    for sp, g in d.groupby("sp"):
        recs = list(g.rec.unique()); rng.shuffle(recs); recs = recs[:CAP_REC]   # one clip per recording
        for r in recs:
            fn = g[g.rec == r].audio_segment_file_name.iloc[0]
            rows.append({"fn": fn, "sp": sp, "rec": r})
    return pd.DataFrame(rows)


def embed(sel):
    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2_cpu")
    fns = sel.fn.tolist(); out = []; t = 0
    import time; t0 = time.time()
    for i in range(0, len(fns), 64):
        chunk = fns[i:i + 64]
        W = np.stack([load5s(f"{SEG}/{fn}") for fn in chunk])
        E = model.batch_embed(W); E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E)
        out.append(E.reshape(len(chunk), -1)[:, :1536].astype(np.float32))
        t = i + len(chunk)
        print(f"  embedded {t}/{len(fns)}  ({t/(time.time()-t0):.1f} clips/s)", flush=True)
    return np.vstack(out)


def main():
    if os.path.exists(EMB_CACHE) and os.path.exists(IDX_CACHE):
        E = np.load(EMB_CACHE); sel = pd.read_parquet(IDX_CACHE)
        print(f"  loaded cache: {len(E)} clips, {sel.sp.nunique()} species", flush=True)
    else:
        sel = select_clips()
        print(f"  selected {len(sel)} clips (one per recording), {sel.sp.nunique()} species; embedding...", flush=True)
        E = embed(sel)
        np.save(EMB_CACHE, E); sel.to_parquet(IDX_CACHE, index=False)
        print(f"  cached -> {EMB_CACHE}", flush=True)
    E = l2(E)
    sel = sel.reset_index(drop=True)
    species = sorted(sel.sp.unique())
    sp2idx = {s: i for i, s in enumerate(species)}
    genus = np.array([s.split(" ")[0] for s in species])
    nrec = sel.groupby("sp").rec.nunique()
    print(f"  recordings/species: median {int(nrec.median())}, min {int(nrec.min())}, max {int(nrec.max())}", flush=True)

    rows = []
    for K in K_LIST:
        sp_acc, ge_acc, ncov = [], [], []
        for seed in range(SEEDS):
            rng = np.random.RandomState(100 + seed)
            protos, ptest_e, ptest_y = [], [], []
            present = []
            for s in species:
                g = sel[sel.sp == s]
                recs = list(g.rec.unique()); rng.shuffle(recs)
                if len(recs) < N_TEST + 1:        # need at least one ref recording beyond the test holdout
                    continue
                test_recs = recs[:N_TEST]; ref_recs = recs[N_TEST:N_TEST + K]   # up to K ref recordings
                ridx = g[g.rec.isin(ref_recs)].index.to_numpy()
                tidx = [g[g.rec == r].index[0] for r in test_recs]              # one test clip per test recording
                protos.append(l2(E[ridx].mean(0))); present.append(s)
                ptest_e.append(E[tidx]); ptest_y += [s] * len(tidx)
            P = np.stack(protos); pn = np.array(present)
            Et = np.vstack(ptest_e); yt = np.array(ptest_y)
            S = Et @ P.T; pred = pn[S.argmax(1)]
            sp_acc.append(100 * (pred == yt).mean())
            pg = np.array([p.split(" ")[0] for p in pred]); yg = np.array([y.split(" ")[0] for y in yt])
            ge_acc.append(100 * (pg == yg).mean()); ncov.append(len(present))
        rows.append((K, np.mean(ncov), np.mean(sp_acc), np.std(sp_acc), np.mean(ge_acc), np.std(ge_acc)))
        print(f"  K={K:<3d} species {np.mean(sp_acc):5.1f} +/- {np.std(sp_acc):3.1f}  | "
              f"genus {np.mean(ge_acc):5.1f} +/- {np.std(ge_acc):3.1f}  ({np.mean(ncov):.0f} species)", flush=True)

    out = pd.DataFrame(rows, columns=["K", "n_species", "species_acc", "species_sd", "genus_acc", "genus_sd"])
    out.to_csv(f"{SEG}/fewshot_scaling_results.csv", index=False)
    print(f"\n  wrote {SEG}/fewshot_scaling_results.csv", flush=True)


if __name__ == "__main__":
    main()
