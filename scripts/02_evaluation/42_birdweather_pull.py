#!/usr/bin/env python3
"""
42_birdweather_pull.py — pull BirdWeather detections (BirdNET-powered) for the head-to-head benchmark.

BirdWeather has a public GraphQL API (app.birdweather.com/graphql, no token for public data). Each Detection
exposes a soundscape AUDIO url + GPS coords + BirdNET species label + confidence/probability/score. We pull:
  - INSECT detections (BirdNET's ~dozens of insect classes) = the AGREEMENT baseline, and
  - (later) soundscapes at insect-rich stations = the BREADTH test (insects BirdNET has no class for).
Then run our frozen-Perch insect tool on the same audio and compare. Sample only; internal benchmark use.
Source: BirdWeather GraphQL. USAGE (smoke): python3 42_birdweather_pull.py --smoke
"""
import argparse, os, requests, pandas as pd

GQL = "https://app.birdweather.com/graphql"
H = {"User-Agent": "Mozilla/5.0 (bioacoustics benchmark)"}


def gq(query, variables=None):
    r = requests.post(GQL, json={"query": query, "variables": variables or {}}, timeout=40, headers=H)
    j = r.json()
    if "errors" in j:
        raise RuntimeError(j["errors"])
    return j["data"]


def insect_species(limit=500):
    """All species BirdNET classifies as insects, via topSpecies(classifications:['insect'])."""
    d = gq("""query($n:Int){ topSpecies(limit:$n, classifications:["insect"],
                period:{count:10, unit:"year"}){ speciesId count
                species{ commonName scientificName } } }""", {"n": limit})
    return [{"id": x["speciesId"], "commonName": x["species"]["commonName"],
             "scientificName": x["species"]["scientificName"], "count": x["count"]} for x in d["topSpecies"]]


def detections_for(species_id, n=20):
    d = gq("""query($sid:ID,$n:Int){ detections(first:$n, speciesId:$sid){
                nodes{ id timestamp confidence probability score coords
                       species{ commonName scientificName }
                       station{ name }
                       soundscape{ url sampleRate duration } } } }""",
           {"sid": species_id, "n": n})
    return d["detections"]["nodes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="~/Desktop/bioacoustics_data/birdweather")
    ap.add_argument("--per_species", type=int, default=20)
    args = ap.parse_args()
    out = os.path.expanduser(args.out); os.makedirs(out, exist_ok=True)

    sp = insect_species()
    print(f"  BirdNET insect classes: {len(sp)} species", flush=True)
    for s in sp[:12]:
        print(f"    {s['commonName']} ({s['scientificName']})", flush=True)

    nsp = 3 if args.smoke else len(sp)
    rows = []
    for s in sp[:nsp]:
        try:
            dets = detections_for(s["id"], args.per_species)
        except Exception as e:
            print(f"   {s['commonName']}: query fail {e}"); continue
        for d in dets:
            ss = d.get("soundscape") or {}
            rows.append({"species": s["scientificName"], "common": s["commonName"],
                         "bw_confidence": d.get("confidence"), "bw_probability": d.get("probability"),
                         "score": d.get("score"), "timestamp": d.get("timestamp"),
                         "coords": d.get("coords"), "station": (d.get("station") or {}).get("name"),
                         "audio_url": ss.get("url"), "sample_rate": ss.get("sampleRate"),
                         "duration": ss.get("duration")})
        print(f"   {s['commonName']}: {len(dets)} detections", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{out}/bw_insect_detections.parquet", index=False)
    print(f"\n  {len(df)} detections, {df.audio_url.notna().sum()} with audio urls", flush=True)

    # download ONE soundscape to prove audio access end-to-end
    url = df[df.audio_url.notna()].audio_url.iloc[0] if df.audio_url.notna().any() else None
    if url:
        b = requests.get(url, timeout=40, headers=H).content
        fn = f"{out}/sample_soundscape.flac"
        open(fn, "wb").write(b)
        print(f"  downloaded sample audio: {len(b)/1e3:.0f} KB -> {fn}", flush=True)
        print(f"  sample row: {df[df.audio_url==url].iloc[0][['common','bw_confidence','coords','sample_rate']].to_dict()}", flush=True)
    print(f"\n  wrote {out}/bw_insect_detections.parquet", flush=True)


if __name__ == "__main__":
    main()
