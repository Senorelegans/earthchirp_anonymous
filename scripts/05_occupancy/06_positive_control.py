#!/usr/bin/env python3
"""
06_positive_control.py — sensitivity / positive control for the occupancy-trend pipeline.

The stability result (04_occupancy_model.py) only means something if the method COULD detect a decline that
was really there. This injects KNOWN occupancy trends onto the REAL A2O sampling design (actual sites,
years, and per-site-year visit counts for a species) and checks the MacKenzie occupancy model recovers them:

  - take the real (site, year) -> n_summer_visits structure for a species,
  - impose psi_year = clip(psi0 + slope*(year-y0)), a fixed detection p,
  - simulate detection histories, fit psi per year, weighted-regress the slope,
  - repeat N_SIM times per scenario -> recovered-slope bias + POWER (P(detect correct-sign at p<0.05)).

If an imposed -0.05/yr decline is recovered with high power under the real design, then our observed
near-zero slopes are a true null, not insufficient power. Reports occupancy, never abundance.
USAGE: python3 06_positive_control.py --activity <stem>_a2o_activity.parquet --species Arunta_interclusa --out <stem>
"""
import argparse, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy import stats

WINTER = (6, 7, 8); SUMMER = (12, 1, 2, 3)
RNG = np.random.default_rng(0)


def sig(x): return 1.0 / (1.0 + np.exp(-x))


def fit_psi(hist):
    n = np.array([h[0] for h in hist], float); d = np.array([h[1] for h in hist], float)
    if len(n) < 3 or d.sum() == 0: return np.nan, np.nan
    def nll(th):
        psi, p = np.clip(sig(th[0]), 1e-9, 1 - 1e-9), np.clip(sig(th[1]), 1e-9, 1 - 1e-9)
        det = d > 0
        ll = np.sum(np.log(psi) + d[det] * np.log(p) + (n[det] - d[det]) * np.log(1 - p))
        ll += np.sum(np.log(psi * (1 - p) ** n[~det] + (1 - psi)))
        return -ll
    naive = (d > 0).mean()
    r = minimize(nll, [np.log((naive + .05) / (1 - naive + .05)), 0.0], method="BFGS")
    se = np.nan
    try:
        se = np.sqrt(max(r.hess_inv[0, 0], 0)) * sig(r.x[0]) * (1 - sig(r.x[0]))
    except Exception: pass
    return sig(r.x[0]), se


def trend_slope(psi_by_yr):
    ys = np.array(sorted(psi_by_yr)); pv = np.array([psi_by_yr[y][0] for y in ys])
    se = np.array([psi_by_yr[y][1] for y in ys]); w = np.where(np.isfinite(se) & (se > 0), 1 / se ** 2, 1.0)
    X = np.vstack([ys - ys.mean(), np.ones_like(ys)]).T; W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ pv); resid = pv - X @ beta
    dof = max(len(ys) - 2, 1); covb = np.linalg.inv(X.T @ W @ X) * (resid @ (w * resid) / dof)
    sl, se_sl = beta[0], np.sqrt(covb[0, 0])
    p = 2 * (1 - stats.t.cdf(abs(sl / se_sl), dof)) if se_sl > 0 else np.nan
    return sl, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--species", default="Arunta_interclusa")
    ap.add_argument("--out", required=True); ap.add_argument("--nsim", type=int, default=200)
    ap.add_argument("--minvisits", type=int, default=2); ap.add_argument("--psi0", type=float, default=0.7)
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["mon"] = df.year_month.str[5:7].astype(int); df["yr"] = df.year_month.str[:4].astype(int)
    d = df[df.species == args.species]
    thr = np.nanpercentile(d[d.mon.isin(WINTER)].activity, 95)
    summer = d[d.mon.isin(SUMMER)]

    # REAL design: per (year) -> list of site visit-counts; and the fitted detection p for this species
    design = {}
    for yr, gy in summer.groupby("yr"):
        vc = [len(g) for _, g in gy.groupby("site") if len(g) >= args.minvisits]
        if vc: design[int(yr)] = vc
    # estimate true p from the real data (one pooled fit)
    hist_all = [(len(g), int((g.activity > thr).sum())) for _, g in summer.groupby(["yr", "site"]) if len(g) >= args.minvisits]
    n = np.array([h[0] for h in hist_all], float); dd = np.array([h[1] for h in hist_all], float)
    def nllp(th):
        psi, p = np.clip(sig(th[0]), 1e-9, 1 - 1e-9), np.clip(sig(th[1]), 1e-9, 1 - 1e-9)
        det = dd > 0
        return -(np.sum(np.log(psi) + dd[det] * np.log(p) + (n[det] - dd[det]) * np.log(1 - p))
                 + np.sum(np.log(psi * (1 - p) ** n[~det] + (1 - psi))))
    p_true = float(sig(minimize(nllp, [0., 0.], method="BFGS").x[1]))
    years = sorted(design); y0 = years[0]
    print(f"  {args.species}: real design {len(years)} yrs, {sum(len(v) for v in design.values())} site-years, "
          f"p_true={p_true:.2f}, psi0={args.psi0}", flush=True)

    rows = []
    for slope in (-0.05, -0.02, 0.0, 0.02, 0.05):
        recovered, powered = [], 0
        for _ in range(args.nsim):
            psi_by_yr = {}
            for yr in years:
                psi_t = np.clip(args.psi0 + slope * (yr - y0), 0.02, 0.98)
                hist = []
                for nv in design[yr]:
                    occ = RNG.random() < psi_t                       # site occupied this year?
                    dets = int(RNG.binomial(nv, p_true)) if occ else 0   # detections | occupied
                    hist.append((nv, dets))
                psi_hat, se = fit_psi(hist)
                if np.isfinite(psi_hat): psi_by_yr[yr] = (psi_hat, se)
            if len(psi_by_yr) >= 3:
                sl, pv = trend_slope(psi_by_yr)
                recovered.append(sl)
                if pv < 0.05 and np.sign(sl) == np.sign(slope) and slope != 0: powered += 1
                if slope == 0 and pv < 0.05: powered += 1     # false-positive rate for the null
        rec = np.array(recovered)
        rows.append({"imposed_slope": slope, "recovered_mean": round(rec.mean(), 4),
                     "recovered_sd": round(rec.std(), 4),
                     "power_or_FPR": round(powered / max(len(recovered), 1), 3), "nsim": len(recovered)})
        kind = "FALSE-POS rate" if slope == 0 else "power"
        print(f"  imposed {slope:+.2f}/yr -> recovered {rec.mean():+.4f}±{rec.std():.4f} | {kind} {powered/max(len(recovered),1):.0%}", flush=True)

    out = os.path.expanduser(args.out)
    pd.DataFrame(rows).to_csv(f"{out}_poscontrol_{args.species}.csv", index=False)
    print(f"\n  wrote {out}_poscontrol_{args.species}.csv", flush=True)


if __name__ == "__main__":
    main()
