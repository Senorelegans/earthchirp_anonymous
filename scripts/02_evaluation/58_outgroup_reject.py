#!/usr/bin/env python3
"""
58_outgroup_reject.py — training-free NON-INSECT OUTGROUP for EarthChirp, the prototype way (no MLP). Embed
drone/urban + geophony sounds with frozen Perch, average into 'urban' and 'geophony' PROTOTYPES, add them to
the reference set. Detection flips from "cosine-to-insect > tau" to "is the NEAREST prototype an insect class?"
— so a drone routes to the urban prototype and is rejected instead of being forced onto an insect.

Clean train/test split: urban/geophony prototypes built from a TRAIN half of ESC-50, evaluated on the HELD-OUT
half (+ insect positive controls + biophony). Reports insect-vs-mechanical separation BEFORE (insect-only) vs
AFTER (with outgroup) and confirms it doesn't reject the insect positive controls.
USAGE: python3 58_outgroup_reject.py --esc50 <dir> --reflib <global> --out <stem>
"""
import argparse, os, glob, time, numpy as np, pandas as pd, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import roc_auc_score

SR = 32000; WIN = 5 * SR
TIER = {"crickets": "positive", "insects": "positive",
        "chirping_birds": "bio", "crow": "bio", "hen": "bio", "rooster": "bio", "frog": "bio",
        "cat": "bio", "dog": "bio", "cow": "bio", "pig": "bio", "sheep": "bio",
        "rain": "geophony", "wind": "geophony", "sea_waves": "geophony", "thunderstorm": "geophony", "crackling_fire": "geophony"}
def tier_of(c): return TIER.get(c, "urban")   # default = mechanical/human = urban


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        if len(w) > WIN:
            hop = WIN // 2; st = range(0, len(w) - WIN + 1, hop)
            s = max(st, key=lambda a: float(np.abs(w[a:a + WIN]).mean())); w = w[s:s + WIN]
        return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esc50", required=True); ap.add_argument("--reflib", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="perch_v2_cpu")
    args = ap.parse_args()
    esc = os.path.expanduser(args.esc50); out = os.path.expanduser(args.out)
    meta = pd.read_csv(glob.glob(f"{esc}/**/esc50.csv", recursive=True)[0])
    audiodir = os.path.dirname(glob.glob(f"{esc}/**/*.wav", recursive=True)[0])
    meta["tier"] = meta.category.map(tier_of); meta["path"] = meta.filename.map(lambda f: f"{audiodir}/{f}")

    embp = f"{out}_esc50_emb.npy"
    if os.path.exists(embp):
        E = np.load(embp); keep = np.load(f"{out}_esc50_keep.npy"); print(f"  loaded cached emb {E.shape}", flush=True)
    else:
        from perch_hoplite.zoo import model_configs
        model = model_configs.load_model_by_name(args.model)
        paths = meta.path.tolist(); embs, keep, bw, bk = [], [], [], []
        def flush():
            if not bw: return
            X = model.batch_embed(np.stack(bw)); X = np.asarray(X.embeddings if hasattr(X,"embeddings") else X).reshape(len(bw),-1)[:,:1536]
            for e,k in zip(X,bk): embs.append(e); keep.append(k)
            bw.clear(); bk.clear()
        t0=time.time(); n=0
        with ThreadPoolExecutor(8) as ex:
            futs={ex.submit(load5s,p):i for i,p in enumerate(paths)}
            for fut in as_completed(futs):
                i=futs[fut]; w=fut.result(); n+=1
                if w is not None:
                    bw.append(w); bk.append(i)
                    if len(bw)>=16: flush()
                if n%400==0: print(f"   {n}/{len(paths)} {n/(time.time()-t0):.1f}/s", flush=True)
        flush(); E=np.array(embs,np.float32); keep=np.array(keep)
        np.save(embp, E); np.save(f"{out}_esc50_keep.npy", keep)
    E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)
    m = meta.iloc[keep].reset_index(drop=True)

    # insect prototypes from EarthChirp library
    rl = os.path.expanduser(args.reflib)
    P = np.load(f"{rl}_reflib_protos.npy"); pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    Pins = P[pidx.level.isin(["species", "genus"]).to_numpy()]

    # TRAIN/TEST split of urban + geophony (build prototype on train, evaluate on test)
    rng = np.random.RandomState(0)
    def split(tier):
        idx = np.where(m.tier.values == tier)[0]; rng.shuffle(idx)
        h = len(idx) // 2; return idx[:h], idx[h:]
    urb_tr, urb_te = split("urban"); geo_tr, geo_te = split("geophony")
    p_urban = E[urb_tr].mean(0); p_urban /= np.linalg.norm(p_urban)
    p_geo = E[geo_tr].mean(0); p_geo /= np.linalg.norm(p_geo)
    Pout = np.vstack([p_urban, p_geo])                          # non-insect outgroup prototypes

    def maxins(idx): return (E[idx] @ Pins.T).max(1)            # BEFORE score = max cosine to insect
    def is_insect_nearest(idx):                                  # AFTER = nearest prototype is an insect (not urban/geo)
        si = (E[idx] @ Pins.T).max(1); so = (E[idx] @ Pout.T).max(1); return si > so
    pos = np.where(m.tier.values == "positive")[0]
    bio = np.where(m.tier.values == "bio")[0]

    print("\n  ===== Outgroup reject (prototype, training-free) =====", flush=True)
    # BEFORE: insect-only, AUROC insect vs held-out mechanical(urban)
    y = np.r_[np.ones(len(pos)), np.zeros(len(urb_te))]; sc = np.r_[maxins(pos), maxins(urb_te)]
    print(f"  BEFORE (insect-only)  AUROC(insect vs urban)   = {roc_auc_score(y, sc):.3f}", flush=True)
    # AFTER: with urban+geo prototypes -> fraction kept/rejected via nearest-prototype
    print(f"  AFTER (with urban+geophony outgroup):", flush=True)
    print(f"    insect positive controls KEPT as insect : {100*is_insect_nearest(pos).mean():.1f}%  (want high)", flush=True)
    print(f"    held-out URBAN rejected (not insect)    : {100*(~is_insect_nearest(urb_te)).mean():.1f}%  (want high)", flush=True)
    print(f"    held-out GEOPHONY rejected              : {100*(~is_insect_nearest(geo_te)).mean():.1f}%", flush=True)
    print(f"    biophony (bird/frog/mammal) rejected    : {100*(~is_insect_nearest(bio)).mean():.1f}%", flush=True)
    # AFTER AUROC: score = max-insect-cos minus max-outgroup-cos (margin)
    def margin(idx): return (E[idx] @ Pins.T).max(1) - (E[idx] @ Pout.T).max(1)
    y2 = np.r_[np.ones(len(pos)), np.zeros(len(urb_te))]; sc2 = np.r_[margin(pos), margin(urb_te)]
    print(f"  AFTER  AUROC(insect vs urban, margin)    = {roc_auc_score(y2, sc2):.3f}", flush=True)


if __name__ == "__main__":
    main()
