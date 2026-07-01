#!/usr/bin/env python3
"""
45_prep_extra_sources.py — turn non-GBIF insect-sound archives into the same (url, species, family) URL list
that 41 embeds, plus an attributions record. We only ever keep EMBEDDINGS (irreversible) + citations, never
redistribute the source audio.

SINA (Singing Insects of N. America, Walker) is published as a Darwin Core Archive on Zenodo (13312646),
CC-BY-NC 3.0: media.txt gives ScientificName + audio AccessURI; taxa.txt gives Order/Family. We parse it to
<out>_urls.parquet (feed to `41 --from_urls`) and write <out>_attributions.csv (species, source, license, owner).
Extend SOURCES with more DwC/Zenodo archives as needed.
USAGE: python3 45_prep_extra_sources.py --source sina --out ~/Desktop/bioacoustics_data/insect_global/sina
"""
import argparse, os, io, zipfile, csv, requests, pandas as pd

H = {"User-Agent": "Mozilla/5.0 (bioacoustics reference library)"}
SOURCES = {"sina": {"zenodo": "13312646", "name": "Singing Insects of North America (Walker)"}}


def parse_dwca(zip_bytes):
    """Return (media_df, taxa_df) from a Darwin Core Archive zip (media.txt + taxa.txt, tab-delimited)."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    def read(name):
        with z.open(name) as f:
            return pd.read_csv(f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE, on_bad_lines="skip")
    media = read("media.txt"); taxa = read("taxa.txt")
    return media, taxa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="sina", choices=list(SOURCES))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = os.path.expanduser(args.out); os.makedirs(os.path.dirname(out), exist_ok=True)
    src = SOURCES[args.source]

    zb = requests.get(f"https://zenodo.org/api/records/{src['zenodo']}/files/archive.zip/content", timeout=60, headers=H).content
    media, taxa = parse_dwca(zb)
    # audio rows: Type contains "Sound"
    snd = media[media["Type"].fillna("").str.contains("Sound", case=False)].copy()
    snd["species"] = snd["TaxonID"].str.strip()
    snd["url"] = snd["AccessURI"].str.strip()
    fam = dict(zip(taxa["ScientificName"].str.strip(), taxa.get("Family", pd.Series(dtype=str)).fillna("")))
    ordr = dict(zip(taxa["ScientificName"].str.strip(), taxa.get("Order", pd.Series(dtype=str)).fillna("")))
    snd["family"] = snd["species"].map(lambda s: fam.get(s) or ordr.get(s) or "Insecta")
    snd = snd[snd.url.str.startswith("http", na=False) & snd.species.notna()].drop_duplicates("url")

    urls = snd[["url", "species", "family"]]
    urls.to_parquet(f"{out}_urls.parquet", index=False)
    # attribution record (kept; never redistribute the audio itself)
    attr = snd.assign(source=src["name"], license=snd.get("License"), owner=snd.get("Owner"),
                      citation=snd.get("BibliographicCitation"))[
        ["species", "source", "license", "owner", "url"]]
    attr.to_csv(f"{out}_attributions.csv", index=False)
    print(f"  {src['name']}: {len(urls)} audio URLs, {urls.species.nunique()} species", flush=True)
    print(f"  licenses: {dict(snd['License'].fillna('?').str.replace('http://creativecommons.org/licenses/','cc-',regex=False).value_counts())}", flush=True)
    print(f"  wrote {out}_urls.parquet + {out}_attributions.csv", flush=True)
    print(f"  -> embed with: python3 41_pull_insect_library.py --from_urls --out {out} --model perch_v2_cpu", flush=True)


if __name__ == "__main__":
    main()
