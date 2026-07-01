#!/usr/bin/env python3
"""
80_pull_bat_data.py — discover + pull bulk-downloadable, species-labelled bat echolocation datasets for the
open-set morphospecies PoC (does TE-downshift + frozen Perch reject & cluster held-out bat species?).

There is no single global bat corpus (ChiroVox is browse-only behind the OBM portal, no bulk API; BSG-BATS paper
is paywalled). So we harvest scattered Zenodo deposits. This script queries the Zenodo REST API for candidate
datasets and prints title / DOI / #files / total size / license / WAV-ness, so we choose real targets by size
before downloading. With --download <record_id> it pulls that record's audio into the data dir.

Sources: Zenodo REST API https://developers.zenodo.org/  (q-search over type=dataset).
USAGE:
  python3 80_pull_bat_data.py                  # list candidates
  python3 80_pull_bat_data.py --download 7956064 [--dest <dir>]
"""
import argparse, os, sys, json, urllib.request, urllib.parse

API = "https://zenodo.org/api/records"
QUERIES = [
    "bat echolocation calls species classification",
    "bat echolocation reference calls library",
    "bat call recordings species labelled",
    "chiroptera acoustic monitoring species",
]
DEST_DEFAULT = "./data/datasets/bats"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "earthchirp-bat-poc/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024: return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}PB"


def list_candidates():
    seen = {}
    for q in QUERIES:
        url = f"{API}?{urllib.parse.urlencode({'q': q, 'type': 'dataset', 'size': 15, 'sort': 'mostrecent'})}"
        try:
            hits = get(url).get("hits", {}).get("hits", [])
        except Exception as e:
            print(f"  query failed ({q}): {e}", flush=True); continue
        for h in hits:
            rid = h.get("id")
            if rid in seen: continue
            files = h.get("files", [])
            tot = sum(f.get("size", 0) for f in files)
            exts = {os.path.splitext(f.get("key", ""))[1].lower() for f in files}
            audio = any(e in exts for e in (".wav", ".flac", ".zip", ".tar", ".gz", ".7z"))
            md = h.get("metadata", {})
            seen[rid] = {
                "id": rid, "title": md.get("title", "")[:90],
                "nfiles": len(files), "size": tot, "exts": sorted(e for e in exts if e),
                "lic": (md.get("license", {}) or {}).get("id", "?"),
                "audio": audio,
            }
    rows = sorted(seen.values(), key=lambda r: -r["size"])
    print(f"\n  {len(rows)} candidate bat datasets on Zenodo (sorted by size):\n", flush=True)
    for r in rows:
        flag = "AUDIO" if r["audio"] else "     "
        print(f"  [{flag}] id={r['id']:>9}  {human(r['size']):>9}  {r['nfiles']:>3}f  {r['lic']:<14} "
              f"{','.join(r['exts'])[:24]:<24} {r['title']}", flush=True)
    print("\n  -> pick by id: python3 80_pull_bat_data.py --download <id>", flush=True)


def download(rid, dest):
    rec = get(f"{API}/{rid}")
    title = rec.get("metadata", {}).get("title", str(rid))
    out = os.path.join(dest, f"zenodo_{rid}")
    os.makedirs(out, exist_ok=True)
    print(f"  record {rid}: {title}\n  -> {out}", flush=True)
    for f in rec.get("files", []):
        key = f.get("key"); link = f.get("links", {}).get("self")
        sz = f.get("size", 0); dst = os.path.join(out, key)
        if os.path.exists(dst) and os.path.getsize(dst) == sz:
            print(f"    have {key} ({human(sz)})", flush=True); continue
        print(f"    fetching {key} ({human(sz)}) ...", flush=True)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        req = urllib.request.Request(link, headers={"User-Agent": "earthchirp-bat-poc/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r, open(dst, "wb") as w:
            while True:
                b = r.read(1 << 20)
                if not b: break
                w.write(b)
    print("  done.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", type=int, default=None)
    ap.add_argument("--dest", default=DEST_DEFAULT)
    args = ap.parse_args()
    if args.download:
        download(args.download, args.dest)
    else:
        list_candidates()


if __name__ == "__main__":
    main()
