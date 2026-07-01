#!/usr/bin/env python3
"""
60_fewshot_adaptation.py — EXPERIMENT 2: does few-shot LOCAL adaptation fix the cross-dataset ID gap?
EarthChirp's species ID collapses cross-dataset (ECOSoundSet ~12-15%) because the library prototypes were built
from other recording conditions (domain shift). The training-free fix: give it K labeled clips FROM the target
soundscape, rebuild LOCAL prototypes, re-classify. This measures the recovery curve vs K.

Setup (realistic deployment = closed-set over the LOCAL fauna): species with >=20 ECOSoundSet clips. Per species
reserve a FIXED held-out test set; vary K reference clips to build the local prototype. K=0 = the cross-dataset
library prototype (restricted to these species) = the baseline. Report top-1 species/genus vs K.
USAGE: python3 60_fewshot_adaptation.py --segdir <ecosoundset> --csv <...> --reflib <global> --out <stem>
"""
import argparse, os, glob, time, numpy as np, pandas as pd, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed

SR = 32000; WIN = 5 * SR; INSECT = {"Orthoptera", "Hemiptera"}
N_TEST = 8; CAP = 22; MIN_CLIPS = 20; KS = [0, 1, 2, 3, 5, 10]


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        return np.pad(w[:WIN], (0, max(0, WIN - len(w[:WIN]))))[:WIN].astype(np.float32)
    except Exception: return None
def norm(s): return " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])
def l2(M): return M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segdir", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--reflib", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="perch_v2_cpu")
    args = ap.parse_args()
    segdir = os.path.expanduser(args.segdir); out = os.path.expanduser(args.out)
    have = {os.path.basename(p) for p in glob.glob(f"{segdir}/*.wav")}
    d = pd.read_csv(os.path.expanduser(args.csv), low_memory=False)
    d = d[d.label_category.isin(INSECT)].copy(); d["sp"] = d.label.map(norm)
    d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
    vc = d.sp.value_counts(); keep_sp = vc[vc >= MIN_CLIPS].index
    d = d[d.sp.isin(keep_sp)]
    rng = np.random.RandomState(0)
    rows = []
    for sp, g in d.groupby("sp"):
        f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
        for i, fn in enumerate(f): rows.append({"fn": fn, "sp": sp, "role": "test" if i < N_TEST else "ref", "ord": i - N_TEST})
    sel = pd.DataFrame(rows)
    print(f"  {sel.sp.nunique()} species | {len(sel)} clips ({(sel.role=='test').sum()} test, {(sel.role=='ref').sum()} ref)", flush=True)

    # embed (cache)
    embp = f"{out}_emb.npy"
    if os.path.exists(embp):
        E = np.load(embp); print("  loaded cached emb", flush=True)
    else:
        from perch_hoplite.zoo import model_configs
        model = model_configs.load_model_by_name(args.model)
        paths = [f"{segdir}/{fn}" for fn in sel.fn]; embs = [None] * len(paths); bw, bk = [], []
        def flush():
            if not bw: return
            X = model.batch_embed(np.stack(bw)); X = np.asarray(X.embeddings if hasattr(X,"embeddings") else X).reshape(len(bw),-1)[:,:1536]
            for e, k in zip(X, bk): embs[k] = e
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
        E = np.array([e if e is not None else np.zeros(1536, np.float32) for e in embs], np.float32)
        np.save(embp, E)
    sel = sel.reset_index(drop=True); ok = np.linalg.norm(E, axis=1) > 0
    sel, E = sel[ok].reset_index(drop=True), l2(E[ok])

    species = sorted(sel.sp.unique())
    test = sel.role == "test"; Et = E[test.values]; yt = sel[test].sp.values
    # K=0 baseline: cross-dataset LIBRARY prototypes restricted to these species
    rl = os.path.expanduser(args.reflib)
    P = np.load(f"{rl}_reflib_protos.npy"); pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    lib_sp = pidx[pidx.level == "species"]; lib_names = lib_sp.name.values; Plib = l2(P[pidx.level.values == "species"])
    here = [s for s in species if s in set(lib_names)]
    idx_map = {s: np.where(lib_names == s)[0][0] for s in here}

    print(f"\n  ===== Few-shot local adaptation (closed-set over {len(species)} local species, chance {100/len(species):.1f}%) =====", flush=True)
    print(f"  {'K':>3s}  {'species top-1':>13s}  {'genus top-1':>11s}", flush=True)
    for K in KS:
        if K == 0:
            cand = np.array([idx_map[s] for s in here]); cn = np.array(here)
            sub = np.isin(yt, here)
            pred = cn[(Et[sub] @ Plib[cand].T).argmax(1)]; truth = yt[sub]
        else:
            protos, names = [], []
            for s in species:
                refs = sel[(sel.sp == s) & (sel.role == "ref") & (sel.ord < K)]
                if len(refs) == 0: continue
                protos.append(l2(E[refs.index.values].mean(0))); names.append(s)
            Pl = np.array(protos); names = np.array(names)
            pred = names[(Et @ Pl.T).argmax(1)]; truth = yt
        sp1 = 100 * (pred == truth).mean()
        g1 = 100 * (np.array([p.split()[0] for p in pred]) == np.array([t.split()[0] for t in truth])).mean()
        tag = " (library/cross-dataset)" if K == 0 else ""
        print(f"  {K:>3d}  {sp1:12.1f}%  {g1:10.1f}%{tag}", flush=True)


if __name__ == "__main__":
    main()
