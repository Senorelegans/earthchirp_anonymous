#!/usr/bin/env python3
"""
57_ecoss_clfhead_test.py — cross-dataset ID accuracy of the EarthChirp MLP CLASSIFIER HEAD (not prototype-cosine)
on independent ECOSoundSet insect segments. The held-out IN-DOMAIN head scores 0.727 top-1; this measures how
much of that survives on independent European field recordings (the honest generalization number).
USAGE: python3 57_ecoss_clfhead_test.py --segdir <ecosoundset> --csv <annotated_audio_segments.csv> --head <global_clf joblib> --n 1500
"""
import argparse, os, glob, time, numpy as np, pandas as pd, librosa, joblib
from concurrent.futures import ThreadPoolExecutor, as_completed

SR = 32000; WIN = 5 * SR
INSECT = {"Orthoptera", "Hemiptera"}


def load5s(p):
    try:
        w, _ = librosa.load(p, sr=SR, mono=True)
        if len(w) < SR // 2: return None
        return np.pad(w[:WIN], (0, max(0, WIN - len(w[:WIN]))))[:WIN].astype(np.float32)
    except Exception:
        return None


def norm(s): return str(s).strip().lower().replace("_", " ").split("(")[0].strip()
def binom(s): return " ".join(norm(s).split()[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segdir", required=True); ap.add_argument("--csv", required=True)
    ap.add_argument("--head", required=True); ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--model", default="perch_v2_cpu")
    args = ap.parse_args()
    segdir = os.path.expanduser(args.segdir)
    have = {os.path.basename(p) for p in glob.glob(f"{segdir}/*.wav")}
    d = pd.read_csv(os.path.expanduser(args.csv), low_memory=False)
    d = d[(d.subset == "test") & (d.label_category.isin(INSECT))]
    g = d.groupby("audio_segment_file_name").label.first()
    items = [(fn, norm(lab)) for fn, lab in g.items() if fn in have]
    rng = np.random.RandomState(0)
    if len(items) > args.n: items = [items[i] for i in rng.choice(len(items), args.n, False)]
    print(f"  {len(items)} test insect segments", flush=True)

    head = joblib.load(os.path.expanduser(args.head)); clf = head["model"]; classes = np.array(head["classes"])
    head_sp = set(classes); head_bi = set(binom(c) for c in classes)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name(args.model)
    paths = [f"{segdir}/{fn}" for fn, _ in items]; truth = [sp for _, sp in items]
    embs, keep, bw, bk = [], [], [], []
    def flush():
        if not bw: return
        E = model.batch_embed(np.stack(bw)); E = np.asarray(E.embeddings if hasattr(E,"embeddings") else E).reshape(len(bw),-1)[:,:1536]
        for e,k in zip(E,bk): embs.append(e); keep.append(k)
        bw.clear(); bk.clear()
    t0=time.time(); n=0
    with ThreadPoolExecutor(8) as ex:
        futs={ex.submit(load5s,p):i for i,p in enumerate(paths)}
        for fut in as_completed(futs):
            i=futs[fut]; w=fut.result(); n+=1
            if w is not None:
                bw.append(w); bk.append(i)
                if len(bw)>=16: flush()
            if n%300==0: print(f"   {n}/{len(paths)} {n/(time.time()-t0):.1f}/s", flush=True)
    flush()
    E=np.array(embs,np.float32); truth=[truth[i] for i in keep]
    prob=clf.predict_proba(E); order=np.argsort(-prob,axis=1)
    top1=classes[order[:,0]]; top5=classes[order[:,:5]]
    truth=np.array(truth); truth_bi=np.array([binom(t) for t in truth]); truth_g=np.array([t.split()[0] for t in truth])
    in_head=np.array([binom(t) in head_bi for t in truth])

    sp1=np.array([binom(p)==tb for p,tb in zip(top1,truth_bi)])
    sp5=np.array([tb in [binom(c) for c in row] for row,tb in zip(top5,truth_bi)])
    g1=np.array([p.split()[0]==tg for p,tg in zip(top1,truth_g)])
    print("\n  ===== EarthChirp MLP HEAD on ECOSoundSet (cross-dataset) =====", flush=True)
    print(f"  n={len(truth)} | truth species IN head's 785 classes: {100*in_head.mean():.1f}% (top-1 ceiling)", flush=True)
    print(f"  species top-1 (all): {100*sp1.mean():.1f}%  | (truth in-head): {100*sp1[in_head].mean():.1f}%", flush=True)
    print(f"  species top-5 (all): {100*sp5.mean():.1f}%  | (truth in-head): {100*sp5[in_head].mean():.1f}%", flush=True)
    print(f"  genus   top-1 (all): {100*g1.mean():.1f}%  | (truth in-head): {100*g1[in_head].mean():.1f}%", flush=True)


if __name__ == "__main__":
    main()
