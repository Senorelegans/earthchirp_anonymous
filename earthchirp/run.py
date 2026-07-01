#!/usr/bin/env python3
"""
run.py — THE single end-to-end EarthChirp entry point. Give it embeddings or recordings, get back the recogniser's
decisions as tables and plots. This is the deployable unit behind the paper's claims: frozen Perch 2.0 embedding ->
confidence-gated recognise (named species / morphospecies / non-insect rejection) -> tables + figures.

It reuses the rest of the package: earthchirp.perch (the frozen embedder, same recipe as
01_build_library/41_pull_insect_library.py), earthchirp.recognise (the gate + outgroup decision, mirroring
02_evaluation/58 and 95), and earthchirp.report (tables + plots). The reference library is the one built by
01_build_library/52_build_global_reflib.py (<stem>_reflib_protos.npy + _index.parquet).

INPUTS (one of):
    --recordings DIR     a folder of .wav files (embedded with frozen Perch; needs tensorflow + perch_hoplite)
    --emb FILE.npy       precomputed (N, 1536) Perch embeddings (no tensorflow needed)
    --demo               run on the bundled synthetic example data (no downloads, no model)

LIBRARY:
    --library STEM       reference-library stem; defaults to the bundled example library when omitted or with --demo
    --outgroup FILE.npy  optional non-insect outgroup prototypes (02_evaluation/58_outgroup_reject.py)
    --gate FLOAT         cosine gate on naming confidence (default calibrated to name the most confident ~20%)
    --calibrate FLOAT    instead of a fixed gate, set it to name this fraction of the input clips (e.g. 0.20)

FEW-SHOT (optional, training-free local adaptation, matching the paper's 58% recovery):
    --reference DIR      folder of subfolders named by species, each holding a few local .wav clips, averaged into
                         a local prototype and appended before recognising

OUTPUT:
    --out DIR            where recognitions.csv, summary.csv and the PNGs are written

EXAMPLES:
    python -m earthchirp.run --demo --out results_demo/
    python -m earthchirp.run --library data/global --recordings my_wavs/ --outgroup data/global_outgroup.npy --out results/
    python -m earthchirp.run --library data/global --emb clips.npy --calibrate 0.20 --out results/
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd

from earthchirp.recognise import EarthChirp
from earthchirp import report as _report

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXAMPLE = os.path.join(_HERE, "examples")
_EXAMPLE_LIB = os.path.join(_EXAMPLE, "example_library")


def _ensure_example_data():
    """Generate the synthetic example data on first use (it is gitignored, recreated by make_example_data.py)."""
    if not os.path.exists(os.path.join(_EXAMPLE, "example_queries.npy")):
        import runpy
        print("  generating synthetic example data (first run)...", flush=True)
        runpy.run_path(os.path.join(_EXAMPLE, "make_example_data.py"), run_name="__main__")


def _load_inputs(args):
    """Return (embeddings (N,1536), clip_ids, labels_df-or-None)."""
    if args.demo or (args.emb is None and args.recordings is None):
        _ensure_example_data()
        embs = np.load(os.path.join(_EXAMPLE, "example_queries.npy"))
        ids = [f"demo_{i}" for i in range(len(embs))]
        labels = pd.read_csv(os.path.join(_EXAMPLE, "example_labels.csv"))
        return embs, ids, labels
    if args.emb is not None:
        embs = np.load(args.emb)
        if embs.ndim == 1:
            embs = embs[None, :]
        return embs, [f"clip_{i}" for i in range(len(embs))], None
    # recordings -> embed with frozen Perch
    paths = sorted(glob.glob(os.path.join(args.recordings, "*.wav")))
    if not paths:
        raise SystemExit(f"no .wav files found in {args.recordings}")
    from earthchirp.perch import PerchEmbedder
    embs = PerchEmbedder(args.model).embed_files(paths, te_factor=args.te_factor)
    return embs, [os.path.basename(p) for p in paths], None


def _apply_fewshot(ec, ref_dir, model):
    """Average a few local clips per species into prototypes and append them (training-free adaptation)."""
    from earthchirp.perch import PerchEmbedder
    emb = PerchEmbedder(model)
    for sp_dir in sorted(glob.glob(os.path.join(ref_dir, "*"))):
        if not os.path.isdir(sp_dir):
            continue
        wavs = sorted(glob.glob(os.path.join(sp_dir, "*.wav")))
        if not wavs:
            continue
        species = os.path.basename(sp_dir).replace("_", " ").lower()
        ec.add_reference(species, emb.embed_files(wavs, verbose=False))
        print(f"  few-shot: +{len(wavs)} clips for '{species}'", flush=True)


def main():
    ap = argparse.ArgumentParser(description="EarthChirp end-to-end recogniser (embeddings/recordings -> tables + plots)")
    ap.add_argument("--recordings", default=None, help="folder of .wav files to recognise")
    ap.add_argument("--emb", default=None, help="precomputed (N,1536) embeddings .npy")
    ap.add_argument("--demo", action="store_true", help="run on the bundled synthetic example data")
    ap.add_argument("--library", default=None, help="reference-library stem (default: bundled example)")
    ap.add_argument("--outgroup", default=None, help="non-insect outgroup prototypes .npy")
    ap.add_argument("--clf-head", dest="clf_head", default=None,
                    help="optional MLP classifier head .joblib (44_classifier_head.py); names species with the head")
    ap.add_argument("--namer", choices=["prototype", "head"], default=None,
                    help="which back-end names species (default: head if --clf-head given, else prototype)")
    ap.add_argument("--gate", type=float, default=None, help="gate on naming confidence (cosine for prototype, softmax for head)")
    ap.add_argument("--calibrate", type=float, default=None, help="set the gate to name this fraction of clips (e.g. 0.20)")
    ap.add_argument("--reference", default=None, help="folder of per-species subfolders for few-shot adaptation")
    ap.add_argument("--model", default="perch_v2_cpu", help="Perch model name for embedding audio")
    ap.add_argument("--te_factor", type=int, default=1, help="time-expansion factor for ultrasonic audio (e.g. 8 for bats)")
    ap.add_argument("--out", default="earthchirp_results", help="output directory")
    args = ap.parse_args()

    use_example_lib = args.library is None or args.demo
    if use_example_lib:
        _ensure_example_data()
    stem = _EXAMPLE_LIB if use_example_lib else args.library
    outgroup = args.outgroup
    if use_example_lib and outgroup is None:
        og = os.path.join(_EXAMPLE, "example_outgroup.npy")
        outgroup = og if os.path.exists(og) else None

    gate = args.gate if args.gate is not None else 0.55
    ec = EarthChirp.load(stem, outgroup=outgroup, gate=gate, clf_head=args.clf_head, namer=args.namer)
    print(f"  library: {stem}  ({len(ec._sp_names)} species, {len(ec._gr_names)} groups)"
          f"{'  + outgroup' if outgroup else ''}  | namer: {ec.namer}", flush=True)

    if args.reference:
        _apply_fewshot(ec, args.reference, args.model)

    embs, clip_ids, labels = _load_inputs(args)

    # a bare --demo self-calibrates so all three outcomes show up out of the box
    if args.demo and args.gate is None and args.calibrate is None:
        args.calibrate = 0.20
    if args.calibrate is not None:
        thr = ec.calibrate_gate(embs, target_coverage=args.calibrate)
        print(f"  calibrated gate to {thr:.3f} (names ~{100*args.calibrate:.0f}% of clips)", flush=True)

    decisions = ec.recognise_batch(embs)
    true_sp = labels["species"].tolist() if labels is not None and "species" in labels else None
    true_gr = labels["group"].tolist() if labels is not None and "group" in labels else None
    df = _report.write_report(decisions, args.out, clip_ids=clip_ids, gate=ec.gate,
                              true_species=true_sp, true_group=true_gr)

    vc = df["decision"].value_counts()
    print(f"\n  wrote {len(df)} recognitions to {args.out}/", flush=True)
    print(f"    named species : {int(vc.get('species', 0))}", flush=True)
    print(f"    morphospecies : {int(vc.get('morphospecies', 0))}", flush=True)
    print(f"    non-insect    : {int(vc.get('non-insect', 0))}", flush=True)
    print(f"    tables: recognitions.csv, summary.csv"
          f"{', accuracy.csv' if true_sp else ''}  |  plots: decision_breakdown.png, confidence_hist.png", flush=True)


if __name__ == "__main__":
    main()
