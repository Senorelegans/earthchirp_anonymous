#!/usr/bin/env python3
"""
05_trend.py — population-level multi-year occupancy TREND across all A2O sites (the payoff of the full run).

Pooling occupancy across years is confounded by which sites are sampled each year. The fix with many sites:
compute EACH site's own occupancy-vs-year slope, then test whether the DISTRIBUTION of per-site slopes is
centered below zero (a consistent decline) or at zero (stable). Each site is its own control, so site
composition can't drive the result. Two estimators reported per species:
  (1) PER-SITE SLOPE meta-analysis: OLS occupancy~year per site (>=MINYEARS yrs), then one-sample t-test +
      Wilcoxon signed-rank of the slopes vs 0; mean slope, 95% CI, n_sites, % declining.
  (2) BALANCED PANEL: sites present in EVERY year of a fixed window -> mean occupancy/year -> slope+CI
      (no composition change by construction).
Detection threshold = species off-season (austral winter) 95th pct, per the calibration in 03_metrics.py.
Reports occupancy/occurrence, never abundance. Reads 26's full activity parquet (needs rec_id).
USAGE: python3 05_trend.py --activity <stem>_a2o_activity.parquet --out <stem> [--minyears 5]
"""
import argparse, os, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

WINTER = (6, 7, 8)   # austral winter = cicada off-season negative control


def per_site_slopes(d, thr, minyears):
    """OLS occupancy-vs-year slope for each site with >= minyears years of data."""
    det = d.assign(detected=d.activity > thr)
    occ = det.groupby(["site", "yr"]).detected.mean().reset_index()
    slopes = []
    for sid, g in occ.groupby("site"):
        if g.yr.nunique() >= minyears:
            b = np.polyfit(g.yr.to_numpy(float), g.detected.to_numpy(float), 1)[0]
            slopes.append((sid, b, g.yr.nunique()))
    return pd.DataFrame(slopes, columns=["site", "slope", "nyears"])


def balanced_panel(d, thr, y0, y1):
    """Mean occupancy/year over sites present in EVERY year of [y0,y1] (composition fixed)."""
    det = d.assign(detected=d.activity > thr)
    occ = det.groupby(["site", "yr"]).detected.mean().reset_index()
    win = occ[(occ.yr >= y0) & (occ.yr <= y1)]
    keep = [s for s, g in win.groupby("site") if set(range(y0, y1 + 1)) <= set(g.yr)]
    panel = win[win.site.isin(keep)]
    if not keep:
        return None, 0, np.nan, (np.nan, np.nan)
    yr_occ = panel.groupby("yr").detected.mean()
    n = len(keep)
    if yr_occ.index.nunique() >= 3:
        res = stats.linregress(yr_occ.index.astype(float), yr_occ.values)
        ci = (res.slope - 1.96 * res.stderr, res.slope + 1.96 * res.stderr)
        return yr_occ, n, res.slope, ci
    return yr_occ, n, np.nan, (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--minyears", type=int, default=5)
    ap.add_argument("--panel", default="2020-2025", help="balanced-panel year window")
    ap.add_argument("--species", default="Arunta_interclusa,Cicadetta_cantilatrix,Psaltoda_moerens,"
                    "Galanga_labeculata,Yoyetta_humphreyae,Yoyetta_regalis,Arunta_perulata,Aleeta_curvicosta")
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["mon"] = df.year_month.str[5:7].astype(int); df["yr"] = df.year_month.str[:4].astype(int)
    p0, p1 = (int(x) for x in args.panel.split("-"))
    species = [s for s in args.species.split(",") if s in set(df.species)]

    rows, panels = [], {}
    for s in species:
        d = df[df.species == s]
        thr = np.nanpercentile(d[d.mon.isin(WINTER)].activity, 95)
        ps = per_site_slopes(d, thr, args.minyears)
        if len(ps) >= 3:
            t, p_t = stats.ttest_1samp(ps.slope, 0.0)
            w, p_w = stats.wilcoxon(ps.slope) if (ps.slope != 0).any() else (np.nan, np.nan)
            mean_sl = ps.slope.mean(); ci = stats.t.interval(0.95, len(ps) - 1, mean_sl, stats.sem(ps.slope))
            pct_dec = (ps.slope < 0).mean()
        else:
            t = p_t = p_w = mean_sl = pct_dec = np.nan; ci = (np.nan, np.nan)
        yr_occ, npanel, panel_sl, panel_ci = balanced_panel(d, thr, p0, p1)
        panels[s] = yr_occ
        rows.append({"species": s, "n_sites": len(ps), "mean_site_slope": round(mean_sl, 4),
                     "ci_lo": round(ci[0], 4), "ci_hi": round(ci[1], 4), "pct_sites_declining": round(pct_dec, 2),
                     "ttest_p": round(p_t, 4), "wilcoxon_p": round(p_w, 4),
                     "panel_n_sites": npanel, "panel_slope": round(panel_sl, 4),
                     "panel_ci_lo": round(panel_ci[0], 4), "panel_ci_hi": round(panel_ci[1], 4)})
        sig = "DECLINE" if (p_t < 0.05 and mean_sl < 0) else ("INCREASE" if (p_t < 0.05 and mean_sl > 0) else "stable")
        print(f"  {s}: {len(ps)} sites | mean slope {mean_sl:+.4f}/yr "
              f"[{ci[0]:+.4f},{ci[1]:+.4f}] | {pct_dec:.0%} declining | t-p={p_t:.3f} -> {sig} "
              f"| panel({npanel} sites) {panel_sl:+.4f}", flush=True)

    out = os.path.expanduser(args.out)
    res = pd.DataFrame(rows); res.to_csv(f"{out}_trend.csv", index=False)

    # figure: balanced-panel occupancy time series per species
    fig, ax = plt.subplots(figsize=(9, 5))
    for s in species:
        g = panels.get(s)
        if g is not None and len(g): ax.plot(g.index, g.values, marker="o", lw=1.8, label=s.replace("_", " "))
    ax.set_xlabel("year"); ax.set_ylabel(f"balanced-panel occupancy ({args.panel})")
    ax.set_title(f"A2O cicada occupancy trend, fixed-site balanced panel ({args.panel})")
    ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(f"{out}_trend_panel.png", dpi=150)
    print(f"\n  wrote {out}_trend.csv, _trend_panel.png", flush=True)


if __name__ == "__main__":
    main()
