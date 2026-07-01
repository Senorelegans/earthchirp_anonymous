#!/usr/bin/env python3
"""
53_pull_insectsingers.py — harvest cicada song recording URLs from InsectSingers.com (D. Marshall / J. Cooley
et al.) for the EarthChirp reference library. Species name is encoded in each MP3 filename (Genus_species).

ATTRIBUTION / LICENCE: recordings (c) the InsectSingers authors (insectsingers.com). We keep ONLY the derived
Perch embeddings + per-recording source URL + species label for citation; we never redistribute their audio.
Cite InsectSingers as the source in the reference-library data statement.

Emits insectsingers_urls.parquet (url, species, family) for 41_pull_insect_library.py --from_urls to embed.
Source pages: https://www.insectsingers.com/100th_meridian_cicadas/{index,western_species}.html,
              https://www.insectsingers.com/world_examples/examples.html
USAGE: python3 53_pull_insectsingers.py --out <insect_global dir>/insectsingers
"""
import argparse, re, os, requests, pandas as pd
from urllib.parse import urljoin

H = {"User-Agent": "EarthChirp/1.0 (research; anonymous@example.org)"}
PAGES = ["https://www.insectsingers.com/100th_meridian_cicadas/index.html",
         "https://www.insectsingers.com/100th_meridian_cicadas/western_species.html",
         "https://www.insectsingers.com/world_examples/examples.html"]


def sp_from(url):
    fn = url.rsplit("/", 1)[-1]
    m = re.search(r"([A-Z][a-z]+)_([a-z]{3,})", fn)        # Genus_species
    if not m: return None
    g, s = m.group(1), m.group(2)
    if s in ("sp", "filtered", "cleaned", "song"): return None
    return f"{g} {s}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    rows, seen = [], set()
    for p in PAGES:
        try:
            html = requests.get(p, timeout=25, headers=H).text
        except Exception as e:
            print(f"  {p} ERR {e}"); continue
        base = p.rsplit("/", 1)[0] + "/"
        for m in re.findall(r"['\"]([^'\"]*\.mp3)['\"]", html):
            url = urljoin(base, m)
            if url in seen: continue
            seen.add(url)
            sp = sp_from(url)
            if sp: rows.append({"url": url, "species": sp, "family": "Cicadidae"})
    df = pd.DataFrame(rows).drop_duplicates("url")
    out = os.path.expanduser(args.out)
    df.to_parquet(f"{out}_urls.parquet", index=False)
    print(f"  {len(df)} recordings, {df.species.nunique()} species -> {out}_urls.parquet")


if __name__ == "__main__":
    main()
