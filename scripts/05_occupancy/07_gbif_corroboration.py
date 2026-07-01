#!/usr/bin/env python3
"""
07_gbif_corroboration.py — independent SPATIAL validation of the acoustic detector against GBIF occurrence
records (citizen-science + museum). Fills the spatial-validity figure.

Logic: a site where we ACOUSTICALLY detect species X should sit near where X is INDEPENDENTLY recorded.
For each species we (1) pull GBIF georeferenced AU occurrences (open API, no key; GBIF mirrors ALA), (2)
compute per-A2O-site acoustic occupancy (off-season-thresholded detection rate), (3) for each site measure
GBIF occurrence presence/density within R km, and (4) test concordance: AUROC of acoustic occupancy ranking
sites by "GBIF record within R km" + Spearman(occupancy, log GBIF density). High AUROC = our acoustic map
matches the independent range. Reports occurrence/occupancy, never abundance.
USAGE: python3 07_gbif_corroboration.py --activity <stem>_a2o_activity.parquet --sites <site_coverage.csv> --out <stem>
Source: GBIF API (api.gbif.org, open); A2O site coords from 01_site_coverage.py.
"""
import argparse, os, time, numpy as np, pandas as pd, requests
from sklearn.metrics import roc_auc_score
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

WINTER = (6, 7, 8); GBIF = "https://api.gbif.org/v1"
SPECIES = ["Aleeta_curvicosta", "Psaltoda_moerens", "Arunta_interclusa", "Galanga_labeculata",
           "Yoyetta_cumberlandi", "Cyclochila_australasiae"]


def gbif_points(species, maxn=3000):
    name = species.replace("_", " ")
    key = requests.get(f"{GBIF}/species/match", params={"name": name}, timeout=30).json().get("usageKey")
    if not key: return key, np.empty((0, 2))
    pts, off = [], 0
    while off < maxn:
        r = requests.get(f"{GBIF}/occurrence/search", params={
            "taxonKey": key, "country": "AU", "hasCoordinate": "true", "limit": 300, "offset": off}, timeout=40).json()
        for o in r.get("results", []):
            if o.get("decimalLatitude") is not None:
                pts.append((o["decimalLatitude"], o["decimalLongitude"]))
        if r.get("endOfRecords", True): break
        off += 300
    return key, np.array(pts) if pts else np.empty((0, 2))


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0; p = np.pi / 180
    dlat = (lat2 - lat1) * p; dlon = (lon2 - lon1) * p
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activity", required=True); ap.add_argument("--sites", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--radius_km", type=float, default=100.0)
    args = ap.parse_args()
    df = pd.read_parquet(os.path.expanduser(args.activity))
    df["mon"] = df.year_month.str[5:7].astype(int)
    sites = pd.read_csv(os.path.expanduser(args.sites)).dropna(subset=["lat", "lon"]).set_index("site")

    species = [s for s in SPECIES if s in set(df.species)]
    rows = []; gbif_cache = {}; occ_cache = {}
    for s in species:
        d = df[df.species == s]
        thr = np.nanpercentile(d[d.mon.isin(WINTER)].activity, 95)
        site_occ = d.assign(det=d.activity > thr).groupby("site").det.mean()      # acoustic occupancy per site
        sc = sites.join(site_occ.rename("occ"), how="inner").dropna(subset=["occ"])
        key, pts = gbif_points(s); gbif_cache[s] = pts
        if len(pts) < 10 or len(sc) < 10:
            print(f"  {s}: insufficient (GBIF {len(pts)}, sites {len(sc)})", flush=True); continue
        # per-site GBIF density within radius + nearest distance
        ndens, ndist = [], []
        for _, row in sc.iterrows():
            dkm = haversine_km(row.lat, row.lon, pts[:, 0], pts[:, 1])
            ndens.append(int((dkm <= args.radius_km).sum())); ndist.append(float(dkm.min()))
        sc = sc.assign(gbif_n=ndens, gbif_min_km=ndist)
        occ_cache[s] = sc
        near = (sc.gbif_n > 0).astype(int)                                        # GBIF record within R km?
        auc = roc_auc_score(near, sc.occ) if near.nunique() == 2 else np.nan      # does acoustic occ rank "is-in-range"?
        rho, prho = stats.spearmanr(sc.occ, np.log1p(sc.gbif_n))
        rows.append({"species": s, "n_sites": len(sc), "gbif_records": len(pts),
                     "frac_sites_in_range": round(near.mean(), 2),
                     "AUROC_occ_vs_inrange": round(auc, 3), "spearman_occ_vs_density": round(rho, 3),
                     "spearman_p": round(prho, 4)})
        print(f"  {s}: {len(pts)} GBIF, {len(sc)} sites | AUROC(occ→in-range)={auc:.3f} | "
              f"Spearman(occ,density)={rho:+.2f} p={prho:.3f}", flush=True)

    out = os.path.expanduser(args.out)
    pd.DataFrame(rows).to_csv(f"{out}_gbif_corroboration.csv", index=False)

    # figure: per-species AU map — GBIF points (grey) + A2O sites colored by acoustic occupancy
    ns = len(occ_cache); ncol = 3; nrow = int(np.ceil(ns / ncol)) if ns else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axes.flat: ax.axis("off")
    for i, (s, sc) in enumerate(occ_cache.items()):
        ax = axes.flat[i]; ax.axis("on")
        pts = gbif_cache[s]
        ax.scatter(pts[:, 1], pts[:, 0], s=3, c="#bbb", alpha=0.5, label="GBIF record")
        sca = ax.scatter(sc.lon, sc.lat, c=sc.occ, cmap="viridis", s=22, edgecolor="k", lw=0.3, vmin=0)
        ax.set_title(s.replace("_", " "), fontsize=9, style="italic")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(112, 155); ax.set_ylim(-44, -10)
    fig.suptitle("Acoustic occupancy (A2O sites, colour) vs independent GBIF occurrences (grey)", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{out}_gbif_map.png", dpi=600)
    print(f"\n  wrote {out}_gbif_corroboration.csv, _gbif_map.png", flush=True)


if __name__ == "__main__":
    main()
