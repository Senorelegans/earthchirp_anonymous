#!/usr/bin/env python3
"""
48_pull_xenocanto.py — harvest Xeno-canto Orthoptera (grasshoppers/crickets/katydids) for the library DELTA.

XC mostly feeds GBIF, so the value is species/recordings NOT yet in our GBIF set (recent uploads + XC-only
species). We harvest XC grp:grasshoppers (v3 API, key from .env), cap per species, write (url, species,
family) to <out>_urls.parquet (feed to 41 --from_urls), and report the species DELTA vs the GBIF harvest
(lib_urls.parquet) so we only embed net-new coverage. Cicadas aren't in XC's groups (GBIF-sourced).
USAGE: python3 48_pull_xenocanto.py --out <stem> [--per_species 20] [--quality AB] [--delta_vs <gbif urls.parquet>]
"""
import argparse, os, time, requests, pandas as pd

H = {"User-Agent": "Mozilla/5.0 (bioacoustics reference library)"}


def key():
    env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    return open(env).read().split("XENOCANTO_API_KEY=")[1].split()[0].strip()


def harvest(k, per_species, quality):
    page, out, spc = 1, [], {}
    while True:
        for tries in range(4):
            try:
                r = requests.get("https://xeno-canto.org/api/3/recordings",
                                 params={"query": "grp:grasshoppers", "key": k, "per_page": 500, "page": page},
                                 timeout=60, headers=H).json(); break
            except Exception:
                time.sleep(2)
        else:
            break
        recs = r.get("recordings", [])
        if not recs: break
        for d in recs:
            gen, sp, q = d.get("gen", "").strip(), d.get("sp", "").strip(), d.get("q", "")
            if not gen or not sp or (quality and q and q not in quality): continue
            species = f"{gen}_{sp}"
            if per_species and spc.get(species, 0) >= per_species: continue
            url = d.get("file") or ""
            if url.startswith("http"):
                out.append((url, species, "Orthoptera")); spc[species] = spc.get(species, 0) + 1
        tot = int(r.get("numPages", 1))
        if page % 5 == 0: print(f"   page {page}/{tot}: {len(out)} urls, {len(spc)} species", flush=True)
        if page >= tot: break
        page += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--per_species", type=int, default=20)
    ap.add_argument("--quality", default="AB", help="keep these XC quality grades (A best); '' = all")
    ap.add_argument("--delta_vs", default=None, help="GBIF urls.parquet; keep only XC species NOT in it")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    rows = harvest(key(), args.per_species, set(args.quality))
    df = pd.DataFrame(rows, columns=["url", "species", "family"])
    print(f"  XC grasshoppers: {len(df)} urls, {df.species.nunique()} species (quality {args.quality or 'all'})", flush=True)

    if args.delta_vs and os.path.exists(os.path.expanduser(args.delta_vs)):
        gb = set(pd.read_parquet(os.path.expanduser(args.delta_vs)).species)
        delta = df[~df.species.isin(gb)]
        print(f"  GBIF has {len(gb)} species; XC-only DELTA = {delta.species.nunique()} species, {len(delta)} recordings", flush=True)
        delta.to_parquet(f"{out}_urls.parquet", index=False)
        print(f"  wrote DELTA -> {out}_urls.parquet", flush=True)
    else:
        df.to_parquet(f"{out}_urls.parquet", index=False)
        print(f"  wrote ALL XC -> {out}_urls.parquet (no --delta_vs; diff against GBIF later)", flush=True)


if __name__ == "__main__":
    main()
