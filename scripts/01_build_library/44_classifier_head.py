#!/usr/bin/env python3
"""
44_classifier_head.py — the RELEASABLE classifier: a small MLP head on frozen-Perch embeddings that names a
species (+ a reject option -> "unknown" -> hand off to the open-set/morphospecies path, 40).

Distillation: Perch (frozen) -> 1536-d embedding -> MLP -> softmax over species. Ships as a few-MB model;
inference = embed + one forward pass. NOT a CNN (the embedding is already CNN features). Works per 5 s
window; for longer clips, window + aggregate. Trains in ~1 min on precomputed embeddings.

Eval on a stratified held-out split: top-1 / top-5 accuracy, and a REJECT curve (accuracy vs coverage as we
threshold max-softmax) so deployment can trade "name it" vs "send to morphospecies". Only species with
>= --min_clips are trainable classes; rarer ones stay in the prototype/open-set path (long tail).
USAGE: python3 44_classifier_head.py --stem <perch stem> --out <model stem> [--min_clips 5]
"""
import argparse, os, numpy as np, pandas as pd, joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def l2(X): return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="<stem>_perch_emb.npy + _spec_index.parquet (or _index for global)")
    ap.add_argument("--out", required=True); ap.add_argument("--min_clips", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--test_frac", type=float, default=0.2)
    args = ap.parse_args()
    stem = os.path.expanduser(args.stem)
    E = np.load(f"{stem}_perch_emb.npy")
    idxp = f"{stem}_spec_index.parquet" if os.path.exists(f"{stem}_spec_index.parquet") else f"{stem}_index.parquet"
    idx = pd.read_parquet(idxp)
    sp = idx.species.to_numpy()[:len(E)]
    nz = np.linalg.norm(E, axis=1) > 0; E, sp = l2(E[nz]), sp[nz]      # drop unembedded rows, L2-norm

    # keep species with enough clips to learn a class; the rest fall to the open-set/prototype path
    vc = pd.Series(sp).value_counts(); keep = set(vc[vc >= args.min_clips].index)
    m = np.array([s in keep for s in sp]); E, sp = E[m], sp[m]
    print(f"  {len(E)} clips | {len(keep)} trainable species (>= {args.min_clips} clips) | "
          f"{len(vc) - len(keep)} rarer species -> open-set path", flush=True)

    le = LabelEncoder(); y = le.fit_transform(sp)                    # int labels (sklearn early-stopping needs them)
    Xtr, Xte, ytr, yte = train_test_split(E, y, test_size=args.test_frac, stratify=y, random_state=0)
    clf = MLPClassifier(hidden_layer_sizes=(args.hidden,), activation="relu", alpha=1e-4,
                        max_iter=120, early_stopping=True, n_iter_no_change=6, random_state=0)
    print("  training MLP head...", flush=True); clf.fit(Xtr, ytr)

    P = clf.predict_proba(Xte); classes = le.inverse_transform(clf.classes_); yte = le.inverse_transform(yte)
    order = np.argsort(-P, axis=1)
    top1 = (classes[order[:, 0]] == yte).mean()
    top5 = np.mean([yte[i] in classes[order[i, :5]] for i in range(len(yte))])
    conf = P.max(1)                                                   # max-softmax = confidence (reject score)
    print(f"\n  top-1 accuracy: {top1:.3f}", flush=True)
    print(f"  top-5 accuracy: {top5:.3f}", flush=True)
    print("\n  REJECT curve (threshold -> coverage, accuracy-on-accepted):", flush=True)
    for t in (0.0, 0.3, 0.5, 0.7, 0.9):
        acc = conf >= t
        cov = acc.mean()
        a = (classes[order[acc, 0]] == yte[acc]).mean() if acc.sum() else float("nan")
        print(f"    conf>={t:.1f}: coverage {cov:.2f}, accuracy {a:.3f}", flush=True)

    out = os.path.expanduser(args.out)
    joblib.dump({"model": clf, "classes": classes.tolist()}, f"{out}_classifier_head.joblib")
    print(f"\n  saved {out}_classifier_head.joblib ({len(classes)} species, ~{os.path.getsize(f'{out}_classifier_head.joblib')/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
