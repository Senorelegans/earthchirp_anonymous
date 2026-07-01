#!/usr/bin/env python3
"""
04_occupancy_model.py — detection-corrected occupancy (MacKenzie single-season) with a STABLE estimator.

The earlier version fit (psi, p) INDEPENDENTLY per species-year. With sparse summer visits and low detection,
psi and p trade off and the per-year MLE is non-identifiable -> psi-hat (and its trend) flips on tiny changes
(e.g. swapping prototype source). Fix here:
  (1) POOLED DETECTION: one detection probability p per species, SHARED across years, fit jointly with a
      separate psi_year for each year. Pooling p over all site-years identifies it well and stabilises psi_year.
      Model: psi(year), p(.). Closure window = austral summer (Dec-Mar) replicate recordings per site-year.
  (2) HONEST TREND TEST: OLS slope of psi_year on year, with a SITE-BOOTSTRAP null (resample sites with
      replacement, refit the whole model, recompute slope) -> empirical 95% CI + two-sided bootstrap p. This
      replaces the over-liberal weighted-t test (which the positive control showed had ~20% false positives).
      A trend is called only if the bootstrap CI excludes 0.
Reports occupancy, never abundance. Threshold = species off-season (winter) 95th pct.
USAGE: python3 04_occupancy_model.py --activity <stem>_a2o_activity.parquet --out <stem> [--minvisits 2] [--nboot 400]
"""
import argparse, os, numpy as np, pandas as pd
from scipy.optimize import minimize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

WINTER = (6, 7, 8)
SUMMER = (12, 1, 2, 3)
sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def fit_joint(recs, nY):
    """Joint MLE of psi_year (nY of them) + a single shared p. recs = array rows [yr_idx, n_visits, n_det]."""
    Y = recs[:, 0].astype(int); N = recs[:, 1].astype(float); D = recs[:, 2].astype(float)
    det = D > 0
    def nll(theta):
        psi = np.clip(sig(theta[:nY]), 1e-9, 1 - 1e-9); p = np.clip(sig(theta[nY]), 1e-9, 1 - 1e-9)
        pr = psi[Y]
        ll = np.sum(np.log(pr[det]) + D[det] * np.log(p) + (N[det] - D[det]) * np.log(1 - p))
        ll += np.sum(np.log(pr[~det] * (1 - p) ** N[~det] + (1 - pr[~det])))
        return -ll
    naive = np.array([(D[(Y == i) & det].size / max((Y == i).sum(), 1)) for i in range(nY)])
    naive = np.clip(naive, 0.05, 0.95)
    x0 = np.r_[np.log(naive / (1 - naive)), 0.0]
    res = minimize(nll, x0, method="L-BFGS-B")
    return sig(res.x[:nY]), float(sig(res.x[nY]))


def slope_of(psi, years):
    x = years - years.mean()
    return float(np.polyfit(x, psi, 1)[0])


def species_fit(summer, years, minvisits, nboot, rng, panel_minyears=0):
    """Returns (psi_year, p, slope, ci_lo, ci_hi, boot_p, psi_se_year) for one species.
    panel_minyears>0 -> BALANCED PANEL: keep only sites visited in >= that many distinct years (constant site
    composition across time, controls the A2O coverage-expansion confound)."""
    yidx = {y: i for i, y in enumerate(years)}
    # per (site, year): (n_visits, n_det)
    by_site = {}
    for (site, yr), g in summer.groupby(["site", "yr"]):
        if len(g) >= minvisits:
            by_site.setdefault(site, []).append((yidx[yr], len(g), int(g.detected.sum())))
    if panel_minyears > 0:
        by_site = {s: r for s, r in by_site.items() if len({x[0] for x in r}) >= panel_minyears}
    sites = [s for s in by_site if by_site[s]]
    if len(sites) < 5:
        return None
    full = np.array([r for s in sites for r in by_site[s]], float)
    if (full[:, 2] > 0).sum() < 3:
        return None
    psi, p = fit_joint(full, len(years))
    yobs = np.array([y for y in years if (full[:, 0] == yidx[y]).any()])
    sl = slope_of(psi[[yidx[y] for y in yobs]], yobs.astype(float))
    # site bootstrap
    boot_sl, boot_psi = [], []
    for _ in range(nboot):
        samp = rng.choice(sites, size=len(sites), replace=True)
        rb = np.array([r for s in samp for r in by_site[s]], float)
        if (rb[:, 2] > 0).sum() < 3:
            continue
        try:
            pb, _ = fit_joint(rb, len(years))
        except Exception:
            continue
        boot_psi.append(pb)
        boot_sl.append(slope_of(pb[[yidx[y] for y in yobs]], yobs.astype(float)))
    boot_sl = np.array(boot_sl)
    lo, hi = (np.percentile(boot_sl, [2.5, 97.5]) if len(boot_sl) else (np.nan, np.nan))
    bp = (2 * min((boot_sl > 0).mean(), (boot_sl < 0).mean()) if len(boot_sl) else np.nan)
    psi_se = (np.std(np.array(boot_psi), axis=0) if boot_psi else np.full(len(years), np.nan))
    return dict(psi=psi, p=p, slope=sl, lo=lo, hi=hi, bp=bp, psi_se=psi_se, yobs=yobs, nsites=len(sites))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--minvisits", type=int, default=2)
    ap.add_argument("--nboot", type=int, default=400)
    ap.add_argument("--panel_minyears", type=int, default=0,
                    help=">0 = balanced panel: only sites visited in at least this many distinct years")
    ap.add_argument("--species", default="Arunta_interclusa,Arunta_perulata,Aleeta_curvicosta,"
                    "Galanga_labeculata,Psaltoda_moerens,Cicadetta_cantilatrix,Yoyetta_regalis,Yoyetta_humphreyae")
    args = ap.parse_args()
    rng = np.random.RandomState(0)
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["mon"] = df.year_month.str[5:7].astype(int); df["yr"] = df.year_month.str[:4].astype(int)
    species = [s for s in args.species.split(",") if s in set(df.species)]

    rows, trends, curves = [], [], {}
    for s in species:
        d = df[df.species == s]
        thr = np.nanpercentile(d[d.mon.isin(WINTER)].activity, 95)
        summer = d[d.mon.isin(SUMMER)].assign(detected=d.activity > thr)
        years = np.array(sorted(summer.yr.unique()))
        if len(years) < 4:
            continue
        r = species_fit(summer, years, args.minvisits, args.nboot, rng, args.panel_minyears)
        if r is None:
            print(f"  {s}: insufficient data", flush=True); continue
        yidx = {y: i for i, y in enumerate(years)}
        for y in r["yobs"]:
            i = yidx[y]
            rows.append({"species": s, "year": int(y), "psi": round(float(r["psi"][i]), 3),
                         "psi_se": round(float(r["psi_se"][i]), 3), "p_detect": round(r["p"], 3)})
        curves[s] = (r["yobs"], r["psi"][[yidx[y] for y in r["yobs"]]], r["psi_se"][[yidx[y] for y in r["yobs"]]])
        tag = "DECLINE" if r["hi"] < 0 else ("INCREASE" if r["lo"] > 0 else "stable")
        trends.append({"species": s, "psi_mean": round(float(np.mean(r["psi"])), 3), "p_detect": round(r["p"], 3),
                       "psi_slope": round(r["slope"], 4), "ci_lo": round(float(r["lo"]), 4), "ci_hi": round(float(r["hi"]), 4),
                       "boot_p": round(float(r["bp"]), 3), "trend": tag, "n_sites": r["nsites"], "n_years": len(r["yobs"])})
        print(f"  {s}: psi mean={np.mean(r['psi']):.2f} p={r['p']:.2f} | slope {r['slope']:+.4f}/yr "
              f"95%CI[{r['lo']:+.4f},{r['hi']:+.4f}] boot-p={r['bp']:.3f} -> {tag}", flush=True)

    out = os.path.expanduser(args.out)
    pd.DataFrame(rows).to_csv(f"{out}_occupancy_psi.csv", index=False)
    pd.DataFrame(trends).to_csv(f"{out}_occupancy_psi_trend.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for s in species:
        if s in curves:
            ys, pv, se = curves[s]
            ax.errorbar(ys, pv, yerr=se, marker="o", lw=1.8, capsize=3, label=s.replace("_", " "))
    ax.set_xlabel("year"); ax.set_ylabel("detection-corrected occupancy ψ (summer)")
    ax.set_title("A2O cicada occupancy (psi(year), p(.) pooled; ±site-bootstrap SE)")
    ax.legend(fontsize=8); ax.grid(alpha=0.25); ax.set_ylim(0, 1); fig.tight_layout()
    fig.savefig(f"{out}_occupancy_psi.png", dpi=600)
    print(f"\n  wrote {out}_occupancy_psi.csv, _occupancy_psi_trend.csv, _occupancy_psi.png", flush=True)


if __name__ == "__main__":
    main()
