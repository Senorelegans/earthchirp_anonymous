#!/usr/bin/env python3
"""
report.py — turn a list of EarthChirp decisions into the deliverables a user wants: tables (CSV/parquet) and
plots (PNG). Pure post-processing, no model and no tensorflow.

Writes into an output directory:
    recognitions.csv      one row per clip: decision, species, genus, group, confidence
    summary.csv           counts + naming coverage (the "confident named %" the paper reports)
    decision_breakdown.png    bar chart of species / morphospecies / non-insect counts
    confidence_hist.png       species-match confidence histogram with the gate line
    accuracy.csv          (only if true labels are supplied) species top-1 + group balanced accuracy

Colours match the manuscript: slate for the confident/named class, teal/amber for the taxonomic split.
"""
import os
import numpy as np
import pandas as pd

SLATE, TEAL, AMBER, GREY = "#264653", "#2a9d8f", "#e9c46a", "#9aa0a6"


def decisions_to_frame(decisions, clip_ids=None):
    df = pd.DataFrame(decisions)
    df.insert(0, "clip", clip_ids if clip_ids is not None else np.arange(len(df)))
    return df


def write_report(decisions, outdir, clip_ids=None, gate=None, true_species=None, true_group=None, make_plots=True):
    """Write tables and plots for a batch of decisions. Returns the recognitions DataFrame."""
    os.makedirs(outdir, exist_ok=True)
    df = decisions_to_frame(decisions, clip_ids)
    df.to_csv(os.path.join(outdir, "recognitions.csv"), index=False)

    n = len(df)
    counts = df["decision"].value_counts().to_dict()
    n_named = int(counts.get("species", 0))
    summary = pd.DataFrame([{
        "clips": n,
        "named_species": n_named,
        "morphospecies": int(counts.get("morphospecies", 0)),
        "non_insect": int(counts.get("non-insect", 0)),
        "named_coverage_pct": round(100 * n_named / n, 1) if n else 0.0,
        "gate": gate,
    }])
    summary.to_csv(os.path.join(outdir, "summary.csv"), index=False)

    # optional accuracy table when ground truth is provided
    if true_species is not None:
        named = df["decision"] == "species"
        ts = np.asarray(true_species, dtype=object)
        sp_correct = (df.loc[named, "species"].str.lower().values ==
                      pd.Series(ts[named.values]).str.lower().values)
        rows = [{"metric": "named clips", "value": int(named.sum())},
                {"metric": "species precision (named subset)",
                 "value": round(float(sp_correct.mean()), 3) if named.sum() else None}]
        if true_group is not None:
            from sklearn.metrics import balanced_accuracy_score
            tg = np.asarray(true_group, dtype=object)
            placed = df["group"].notna().values
            if placed.sum():
                rows.append({"metric": "group balanced accuracy (all clips)",
                             "value": round(float(balanced_accuracy_score(tg[placed], df.loc[placed, "group"])), 3)})
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "accuracy.csv"), index=False)

    if make_plots:
        _plots(df, outdir, gate)
    return df


def _plots(df, outdir, gate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["species", "morphospecies", "non-insect"]
    colours = {"species": SLATE, "morphospecies": TEAL, "non-insect": GREY}
    counts = [int((df["decision"] == k).sum()) for k in order]
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    bars = ax.bar([k.replace("-", "-\n") for k in order], counts, color=[colours[k] for k in order])
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c, str(c), ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("clips")
    ax.set_title("EarthChirp decisions")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "decision_breakdown.png"), dpi=200)
    plt.close(fig)

    conf = df["confidence"].to_numpy(dtype=float)
    conf = conf[np.isfinite(conf)]
    if len(conf):
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.hist(conf, bins=24, color=TEAL, edgecolor="white")
        if gate is not None:
            ax.axvline(gate, ls="--", c=SLATE, lw=1.8, label=f"gate {gate:.3f}")
            ax.legend(fontsize=9)
        ax.set_xlabel("species-match confidence (max cosine)")
        ax.set_ylabel("clips")
        ax.set_title("Confidence vs the naming gate")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "confidence_hist.png"), dpi=200)
        plt.close(fig)
