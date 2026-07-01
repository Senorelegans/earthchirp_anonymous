#!/usr/bin/env python3
"""
fig02_temperature.py — Paper 2 (A2O occupancy) temperature confound figure. Per species, monthly mean calling-activity
vs monthly mean temperature, with Pearson r. Honest message: continent-wide the activity-temperature link is
weak and species-specific (unlike the strong link at the 3-site temperate pilot) -> temperature is not a
uniform confound, but we still report occupancy (a rate) as the safer state variable.

Pulls per-site monthly temps via Open-Meteo (A2O site lat/lon), caches to <stem>_temps.parquet for reuse.
USAGE: python3 fig02_temperature.py --activity <stem>_a2o_activity.parquet --out <stem>
"""
import argparse, os, numpy as np, pandas as pd, requests
from datetime import date, timedelta
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

API = "https://api.acousticobservatory.org"


def site_temps(sites, ymin, ymax):
    out = {}
    for i, sid in enumerate(sites):
        try:
            s = requests.get(f"{API}/sites/{sid}", timeout=20).json()["data"]
            lat, lon = s.get("latitude"), s.get("longitude")
            if lat is None: continue
            end = min(date(ymax, 12, 31), date.today() - timedelta(days=7))
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
                "latitude": lat, "longitude": lon, "start_date": f"{ymin}-01-01",
                "end_date": end.isoformat(), "daily": "temperature_2m_mean", "timezone": "auto"}, timeout=40).json()
            if "daily" not in r: continue
            t = pd.DataFrame({"date": pd.to_datetime(r["daily"]["time"]), "t": r["daily"]["temperature_2m_mean"]})
            for ym, v in t.groupby(t.date.dt.strftime("%Y-%m")).t.mean().items(): out[(sid, ym)] = float(v)
        except Exception:
            pass
        if (i + 1) % 50 == 0: print(f"   temps {i+1}/{len(sites)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--species", default="Arunta_interclusa,Cicadetta_cantilatrix,Psaltoda_moerens,"
                    "Galanga_labeculata,Yoyetta_humphreyae,Aleeta_curvicosta")
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity)); out = os.path.expanduser(args.out)
    df["yr"] = df.year_month.str[:4].astype(int)

    tcache = f"{out}_temps.parquet"
    if os.path.exists(tcache):
        tdf = pd.read_parquet(tcache); print(f"  loaded temp cache ({len(tdf)} site-months)", flush=True)
    else:
        print("  pulling per-site monthly temps (Open-Meteo)...", flush=True)
        temps = site_temps(sorted(df.site.unique()), int(df.yr.min()), int(df.yr.max()))
        tdf = pd.DataFrame([(s, ym, v) for (s, ym), v in temps.items()], columns=["site", "year_month", "temp"])
        tdf.to_parquet(tcache, index=False)
    df = df.merge(tdf, on=["site", "year_month"], how="left")

    species = [s for s in args.species.split(",") if s in set(df.species)]
    n = len(species); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
    for ax in axes.flat: ax.axis("off")
    for i, s in enumerate(species):
        ax = axes.flat[i]; ax.axis("on")
        d = df[df.species == s][["site", "year_month", "activity", "temp"]].dropna()
        g = d.groupby(["site", "year_month"]).mean().reset_index()      # monthly mean per site
        if len(g) < 5: continue
        r, p = stats.pearsonr(g.temp, g.activity)
        ax.scatter(g.temp, g.activity, s=6, alpha=0.25, c="#4c72b0")
        m, b = np.polyfit(g.temp, g.activity, 1); xs = np.array([g.temp.min(), g.temp.max()])
        ax.plot(xs, m * xs + b, c="#c44e52", lw=2)
        ax.set_title(f"{s.replace('_',' ')}\nr={r:+.2f} (p={p:.1g})", fontsize=9, style="italic")
        ax.set_xlabel("monthly temp (°C)", fontsize=8); ax.set_ylabel("activity", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("Temperature confound: calling activity vs monthly temperature (weak/mixed continent-wide)", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{out}_temperature.png", dpi=600)
    print(f"  wrote {out}_temperature.png", flush=True)


if __name__ == "__main__":
    main()
