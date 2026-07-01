#!/usr/bin/env python3
"""
01_site_coverage.py — rank A2O sites by CONTINUOUS multi-year coverage, to pick the subset worth a full
species-detection pull + dynamic occupancy model. Metadata-only (reads recording COUNTS from the filter
response's meta.paging.total — no audio download), so it's fast.

For every A2O site it counts recordings per year (and per austral-summer month Dec-Mar = cicada season),
then scores: n_years_covered, longest gap-free year span, and summer-month coverage. Writes a ranked CSV so
02_a2o_pilot.py can be pointed at the top-N continuous sites.

Source: A2O API (api.acousticobservatory.org). USAGE: python3 01_site_coverage.py --years 2019-2025 --out <stem>
"""
import argparse, os, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.acousticobservatory.org"
SUMMER = (12, 1, 2, 3)   # austral cicada calling season


def list_sites():
    """All sites with id + lat/lon, paging through /sites."""
    sites, page = [], 1
    while True:
        r = requests.get(f"{API}/sites", params={"paging[items]": 100, "paging[page]": page}, timeout=30).json()
        data = r.get("data", [])
        if not data: break
        for s in data:
            sites.append((s["id"], s.get("latitude"), s.get("longitude"), s.get("name", "")))
        tot = r.get("meta", {}).get("paging", {}).get("total")
        if tot is not None and len(sites) >= tot: break
        page += 1
    return sites


def count(site_id, lo, hi):
    """Number of recordings (duration>30s) for a site in [lo, hi) via meta.paging.total."""
    body = {"filter": {"site_id": {"eq": site_id},
                       "recorded_date": {"greater_than_or_equal": lo, "less_than": hi},
                       "duration_seconds": {"greater_than": 30}},
            "paging": {"items": 1}}
    try:
        r = requests.post(f"{API}/audio_recordings/filter", json=body, timeout=30).json()
        return int(r.get("meta", {}).get("paging", {}).get("total", 0))
    except Exception:
        return -1


def site_coverage(site, y0, y1):
    sid, lat, lon, name = site
    per_year, summer = {}, {}
    for yr in range(y0, y1 + 1):
        per_year[yr] = count(sid, f"{yr}-01-01", f"{yr + 1}-01-01")
        # summer = Dec(yr-1)..Mar(yr) season
        s = 0
        for lo, hi in [(f"{yr-1}-12-01", f"{yr}-01-01"), (f"{yr}-01-01", f"{yr}-04-01")]:
            c = count(sid, lo, hi)
            if c > 0: s += c
        summer[yr] = s
    yrs_cov = [y for y, c in per_year.items() if c and c > 0]
    # longest gap-free run of covered years
    best = run = 0; prev = None
    for y in sorted(yrs_cov):
        run = run + 1 if prev is not None and y == prev + 1 else 1
        best = max(best, run); prev = y
    return {"site": sid, "name": name, "lat": lat, "lon": lon,
            "n_years": len(yrs_cov), "gapfree_span": best,
            "n_summers": sum(1 for v in summer.values() if v > 0),
            "total_recs": sum(c for c in per_year.values() if c > 0),
            **{f"y{y}": per_year[y] for y in per_year},
            **{f"s{y}": summer[y] for y in summer}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2019-2025"); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.years.split("-"))
    sites = list_sites()
    print(f"  {len(sites)} A2O sites; scanning coverage {y0}-{y1} (metadata only)...", flush=True)

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(site_coverage, s, y0, y1): s for s in sites}
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 25 == 0: print(f"   {i}/{len(sites)} sites scanned", flush=True)
    df = pd.DataFrame(rows)
    # rank: gap-free span first, then summer coverage, then total volume
    df = df.sort_values(["gapfree_span", "n_summers", "total_recs"], ascending=False).reset_index(drop=True)
    out = os.path.expanduser(args.out)
    df.to_csv(f"{out}_site_coverage.csv", index=False)
    full = df[(df.gapfree_span >= (y1 - y0 + 1)) & (df.lat.notna())]
    print(f"\n  wrote {out}_site_coverage.csv", flush=True)
    print(f"  sites with FULL gap-free {y0}-{y1} coverage + coords: {len(full)}", flush=True)
    cols = ["site", "name", "n_years", "gapfree_span", "n_summers", "total_recs"]
    print(df[cols].head(25).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
