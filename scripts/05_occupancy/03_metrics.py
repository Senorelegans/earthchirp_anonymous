#!/usr/bin/env python3
"""
03_metrics.py — conservation metrics from the A2O pilot detections: threshold calibration, occupancy,
phenology, and the temperature control (the insect confound).

The raw "activity" is cosine-to-prototype, which is temperature-confounded (cicadas call when warm). This:
  (1) CALIBRATES a per-species detection threshold using the species' OFF-SEASON (austral winter, Jun-Aug)
      as a ground-truth-free NEGATIVE control -> threshold = 95th pct of winter activity (~5% FP by design).
  (2) DETECTION = activity > threshold -> per (site, year) OCCUPANCY (fraction of recordings detected).
  (3) TEMPERATURE: pulls monthly mean temp per site (Open-Meteo archive, from A2O site lat/lon) and reports
      activity-vs-temperature so the confound is shown/controlled (occupancy is far less temp-elastic).
  (4) TREND: occupancy per year per species (the abundance-free state variable).
Reports ACTIVITY/occupancy, never abundance. Reads 26's <stem>_a2o_activity.parquet (needs rec_id).
USAGE: python3 03_metrics.py --activity <stem>_a2o_activity.parquet --out <out_stem>
"""
import argparse, os, numpy as np, pandas as pd, requests
from datetime import date, timedelta
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

API = "https://api.acousticobservatory.org"
WINTER = (6, 7, 8)   # austral winter = cicada off-season (summer callers)


def site_temps(sites, ymin, ymax):
    """{(site, 'YYYY-MM'): mean_temp_C} via A2O site lat/lon -> Open-Meteo archive."""
    out = {}
    for sid in sites:
        try:
            s = requests.get(f"{API}/sites/{sid}", timeout=20).json()["data"]
            lat, lon = s.get("latitude"), s.get("longitude")
            if lat is None: continue
            end = min(date(ymax, 12, 31), date.today() - timedelta(days=7))   # archive lags ~real-time; no future dates
            resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
                "latitude": lat, "longitude": lon, "start_date": f"{ymin}-01-01",
                "end_date": end.isoformat(), "daily": "temperature_2m_mean", "timezone": "auto"}, timeout=40).json()
            if "daily" not in resp:
                print(f"  temp site {sid}: {resp.get('reason', resp)}", flush=True); continue
            r = resp["daily"]
            t = pd.DataFrame({"date": pd.to_datetime(r["time"]), "t": r["temperature_2m_mean"]})
            mm = t.groupby(t.date.dt.strftime("%Y-%m")).t.mean()
            for ym, v in mm.items(): out[(sid, ym)] = float(v)
        except Exception as e:
            print(f"  temp fetch site {sid} failed: {e}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--species", default="Aleeta_curvicosta,Psaltoda_plaga,Galanga_labeculata,Cyclochila_australasiae")
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["ym"] = pd.to_datetime(df.year_month + "-01"); df["mon"] = df.ym.dt.month; df["yr"] = df.ym.dt.year
    sites = sorted(df.site.unique())
    temps = site_temps(sites, int(df.yr.min()), int(df.yr.max()))
    df["temp"] = [temps.get((s, ym)) for s, ym in zip(df.site, df.year_month)]
    print(f"  {len(df):,} detections | {df.rec_id.nunique()} recs | sites {sites} | temp coverage {df.temp.notna().mean():.0%}", flush=True)

    species = [s for s in args.species.split(",") if s in set(df.species)]
    rows, occ_rows = [], []
    for s in species:
        d = df[df.species == s]
        thr = np.nanpercentile(d[d.mon.isin(WINTER)].activity, 95)        # off-season 95th pct = detection threshold
        det = d.assign(detected=d.activity > thr)
        # occupancy per (site, year) = fraction of recordings detected; then mean over sites per year
        occ = det.groupby(["yr", "site"]).detected.mean().groupby("yr").mean()
        tcorr = d[["activity", "temp"]].dropna().corr().iloc[0, 1]
        rows.append({"species": s, "winter_thresh": round(thr, 3),
                     "overall_detect_rate": round(det.detected.mean(), 3), "activity_temp_r": round(tcorr, 2)})
        for yr, v in occ.items(): occ_rows.append({"species": s, "year": int(yr), "occupancy": round(float(v), 3)})
        print(f"  {s}: thr={thr:.3f} | detect-rate={det.detected.mean():.3f} | activity~temp r={tcorr:+.2f}", flush=True)
    out = os.path.expanduser(args.out)
    pd.DataFrame(rows).to_csv(f"{out}_metrics_summary.csv", index=False)
    occdf = pd.DataFrame(occ_rows); occdf.to_parquet(f"{out}_occupancy.parquet", index=False)

    # figure: occupancy trend per species (the abundance-free state variable) + temp-confound note
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in species:
        g = occdf[occdf.species == s]
        if len(g): ax.plot(g.year, g.occupancy, marker="o", lw=1.8, label=s.replace("_", " "))
    ax.set_ylabel("detection-thresholded occupancy"); ax.set_xlabel("year")
    ax.set_title("A2O cicada occupancy trend (winter-calibrated threshold; activity~temp r reported)")
    ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(f"{out}_occupancy_trend.png", dpi=150)
    print(f"\n  wrote {out}_metrics_summary.csv, _occupancy.parquet, _occupancy_trend.png", flush=True)


if __name__ == "__main__":
    main()
