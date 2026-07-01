#!/usr/bin/env python3
"""
56_make_zenodo_attributions.py — assemble the per-recording SOURCE ATTRIBUTION manifest for the Zenodo deposit.

EarthChirp does not redistribute third-party audio. It releases derived prototypes/embeddings plus this manifest:
every reference recording that fed the library, with its species, family and source URL, so each source recording
can be credited and traced back to its repository. One row per source recording.

Source tables (produced by the harvest scripts 41/45/48/53), each with columns [url, species, family]:
    lib_cap30_urls.parquet     GBIF Orthoptera + Cicadidae sound media (https://www.gbif.org), capped per species
    xc_netnew_urls.parquet     Xeno-canto net-new species (https://xeno-canto.org)
    sina_urls.parquet          Singing Insects of North America archive (https://orthsoc.org/sina / Zenodo 13312646)
    insectsingers_urls.parquet InsectSingers (https://insectsingers.com)

USAGE: python3 56_make_zenodo_attributions.py --data <data>/insect_global --out <deposit>/attributions.csv
"""
import argparse
import os
import pandas as pd

SOURCES = {
    "GBIF": "lib_cap30_urls.parquet",
    "Xeno-canto": "xc_netnew_urls.parquet",
    "SINA": "sina_urls.parquet",
    "InsectSingers": "insectsingers_urls.parquet",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir holding the per-source *_urls.parquet tables")
    ap.add_argument("--out", required=True, help="output attributions.csv path")
    args = ap.parse_args()
    data = os.path.expanduser(args.data)

    frames = []
    for source, fname in SOURCES.items():
        path = os.path.join(data, fname)
        if not os.path.exists(path):
            print(f"  WARNING: {fname} missing, skipping {source}", flush=True)
            continue
        d = pd.read_parquet(path)[["url", "species", "family"]].copy()
        d.insert(0, "source", source)
        frames.append(d)
        print(f"  {source:14s}: {len(d):>6} recordings", flush=True)

    att = pd.concat(frames, ignore_index=True).drop_duplicates("url")
    att = att.sort_values(["source", "species", "url"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    att.to_csv(args.out, index=False)
    print(f"\n  wrote {len(att)} attributed recordings across {att.source.nunique()} sources "
          f"({att.species.nunique()} species) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
