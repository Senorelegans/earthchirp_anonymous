#!/usr/bin/env python3
"""
fig01_phenology.py — Panel A (validation): the detector recovers known cicada PHENOLOGY.

Plots monthly mean activity for distinctive Australian cicadas from the A2O pilot output, showing the
summer/early-autumn calling peak (Aleeta curvicosta = Floury Baker peaks Feb-Mar). Annotation-free
biological validation. Reads <stem>_a2o_activity.parquet (from 02_a2o_pilot.py).
USAGE: python3 fig01_phenology.py --activity <stem>_a2o_activity.parquet --out <png>
"""
import argparse, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--species", default="Aleeta_curvicosta,Yoyetta_cumberlandi,Psaltoda_plaga,Galanga_labeculata")
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["month"] = pd.to_datetime(df.year_month + "-01")
    species = [s for s in args.species.split(",") if s in set(df.species)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # shade austral summer (Dec-Feb) lightly across the x-range
    for m in sorted(df.month.unique()):
        if pd.Timestamp(m).month in (12, 1, 2):
            ax.axvspan(m, m + pd.offsets.MonthEnd(1), color="#ffe9b0", alpha=0.5, lw=0)
    full_idx = pd.date_range(df.month.min(), df.month.max(), freq="MS")   # complete monthly axis
    for s in species:
        g = df[df.species == s].groupby("month").activity.mean().reindex(full_idx)   # missing months -> NaN -> line breaks
        ax.plot(g.index, g.values, marker="o", ms=4, lw=1.8, label=s.replace("_", " "))
    ax.set_ylabel("mean Perch-match activity (cosine)")
    ax.set_xlabel("month")
    ax.set_title("A2O cicada phenology recovered by frozen-Perch detector (site 209, Cumberland Plain)")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25)
    ax.text(0.01, 0.97, "austral summer shaded; Floury Baker (Aleeta) peaks Feb–Mar = its known season",
            transform=ax.transAxes, fontsize=7.5, va="top", color="#555")
    fig.autofmt_xdate(); fig.tight_layout()
    out = os.path.expanduser(args.out); fig.savefig(out, dpi=600)
    print(f"wrote {out}  ({len(species)} species, {df.month.nunique()} months)", flush=True)


if __name__ == "__main__":
    main()
