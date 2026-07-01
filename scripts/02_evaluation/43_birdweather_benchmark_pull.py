#!/usr/bin/env python3
"""
43_birdweather_benchmark_pull.py — stage the BirdNET-vs-ours benchmark pull from BirdWeather (GraphQL).

Design (self-validating, paired in-season/off-season at BirdNET-identified insect-rich stations):
  1. Find INSECT-RICH stations = stations where BirdNET itself logged insects (guaranteed insect-present).
  2. At each, pull three sets of soundscape clips (audio url + meta):
       POSITIVE       = BirdNET INSECT detections                 -> our recall + species agreement
       BREADTH(in)    = BirdNET BIRD detections, IN-season        -> insects BirdNET ignored (the win)
       NEGATIVE(off)  = BirdNET BIRD detections, OFF-season        -> our false-positive rate (insects silent)
  Season split is client-side by month from the detection timestamp + station hemisphere (lat).
Later: run our frozen-Perch tool + GPS/season prior on the audio, compare. SAMPLE only; internal benchmark.
Source: BirdWeather GraphQL (app.birdweather.com/graphql), public. USAGE (smoke): python3 43_birdweather_benchmark_pull.py --smoke
"""
import argparse, os, datetime, requests, pandas as pd

GQL = "https://app.birdweather.com/graphql"; H = {"User-Agent": "Mozilla/5.0 (bioacoustics benchmark)"}
NODE = """nodes{ id timestamp confidence score probability
            coords{ lat lon } species{ commonName scientificName }
            station{ id name country state coords{ lat lon } }
            soundscape{ url sampleRate duration } }
          pageInfo{ hasNextPage endCursor }"""
N_SUM, S_SUM = {6, 7, 8, 9}, {12, 1, 2, 3}   # in-season (calling) months by hemisphere
N_WIN, S_WIN = {12, 1, 2}, {6, 7, 8}          # off-season


def gq(q, v=None):
    j = requests.post(GQL, json={"query": q, "variables": v or {}}, timeout=60, headers=H).json()
    if "errors" in j: raise RuntimeError(j["errors"])
    return j["data"]


DET_Q = ("query($after:String,$sids:[ID!],$cl:[String!],$period:InputDuration){ "
         "detections(first:200, after:$after, classifications:$cl, period:$period, "
         "stationIds:$sids, validSoundscape:true){ " + NODE + " } }")


def pull(classifications, station_ids=None, max_n=400, period=None):
    """Paginate detections for a classification (+ optional stations), return list of node dicts.
    period = {'count':N,'unit':'month'|'year'}; shorter avoids server-side query timeouts."""
    period = period or {"count": 3, "unit": "month"}
    out, after = [], None
    while len(out) < max_n:
        d = gq(DET_Q, {"after": after, "sids": station_ids, "cl": classifications, "period": period})
        page = d["detections"]; out += page["nodes"]
        if not page["pageInfo"]["hasNextPage"]: break
        after = page["pageInfo"]["endCursor"]
    return out[:max_n]


def in_season(month, lat):
    s = (N_SUM if lat >= 0 else S_SUM); return month in s


def off_season(month, lat):
    w = (N_WIN if lat >= 0 else S_WIN); return month in w


def flat(n, setname):
    ss = n.get("soundscape") or {}; c = n.get("coords") or {}; st = n.get("station") or {}
    return {"set": setname, "species": (n.get("species") or {}).get("scientificName"),
            "common": (n.get("species") or {}).get("commonName"),
            "confidence": n.get("confidence"), "score": n.get("score"), "timestamp": n.get("timestamp"),
            "lat": c.get("lat"), "lon": c.get("lon"), "station_id": st.get("id"), "station": st.get("name"),
            "country": st.get("country"), "audio_url": ss.get("url"), "sample_rate": ss.get("sampleRate"),
            "duration": ss.get("duration")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="~/Desktop/bioacoustics_data/birdweather")
    ap.add_argument("--n_stations", type=int, default=8)
    ap.add_argument("--per_set", type=int, default=400)
    args = ap.parse_args()
    out = os.path.expanduser(args.out); os.makedirs(out, exist_ok=True)
    nstat = 2 if args.smoke else args.n_stations
    per = 60 if args.smoke else args.per_set

    # 1) insect-rich stations from BirdNET's OWN insect detections (short window avoids server-side timeout)
    insect = pull(["insect"], max_n=400, period={"count": 1, "unit": "month"})
    st = {}
    for n in insect:
        s = n.get("station") or {}
        if s.get("id") and (s.get("coords") or {}).get("lat") is not None:
            st.setdefault(s["id"], {"name": s["name"], "lat": s["coords"]["lat"], "lon": s["coords"]["lon"],
                                    "country": s.get("country"), "n_insect": 0})
            st[s["id"]]["n_insect"] += 1
    # balance: top in-season (for positive+breadth) and top off-season (for the negative control)
    now_mo0 = datetime.date.today().month
    ranked = sorted(st.items(), key=lambda kv: -kv[1]["n_insect"])
    ins = [x for x in ranked if in_season(now_mo0, x[1]["lat"])][:max(1, nstat // 2)]
    off = [x for x in ranked if off_season(now_mo0, x[1]["lat"])][:max(1, nstat // 2)]
    top = ins + off
    print(f"  {len(st)} insect-rich stations; using {len(ins)} in-season + {len(off)} off-season", flush=True)
    for sid, m in top:
        seas = "IN" if in_season(now_mo0, m["lat"]) else ("OFF" if off_season(now_mo0, m["lat"]) else "shoulder")
        print(f"    [{seas}] {m['name']} ({m['country']}) lat={m['lat']:.1f}  {m['n_insect']} insect dets", flush=True)

    # The API only returns recent-first, so we can't deep-paginate to a past season. Instead use the CURRENT
    # season per station: stations now IN-season (their hemisphere's summer) give positive+breadth clips;
    # stations now OFF-season (winter) give the insect-silent negative. Both from the easy recent window.
    now_mo = datetime.date.today().month
    rows = []
    sids = [sid for sid, _ in top]
    for n in insect:                                  # positive = insect detections (only meaningful in-season)
        s = n.get("station") or {}
        if s.get("id") in sids and in_season(now_mo, (s.get("coords") or {}).get("lat", 0)):
            rows.append(flat(n, "positive_insect"))
    for sid, m in top:                                # avian clips at each station, recent
        birds = pull(["avian"], station_ids=[sid], max_n=per * 2, period={"count": 2, "unit": "month"})
        cur_in = in_season(now_mo, m["lat"]); cur_off = off_season(now_mo, m["lat"])
        for n in birds:
            if cur_in: rows.append(flat(n, "breadth_bird_inseason"))
            elif cur_off: rows.append(flat(n, "negative_bird_offseason"))
    df = pd.DataFrame(rows)
    df.to_parquet(f"{out}/bw_benchmark_clips.parquet", index=False)
    print("\n  set sizes:", flush=True)
    print(df.groupby("set").agg(clips=("audio_url", "size"), w_audio=("audio_url", lambda x: x.notna().sum())).to_string())
    print(f"\n  wrote {out}/bw_benchmark_clips.parquet ({len(df)} clips, {df.station_id.nunique()} stations)", flush=True)


if __name__ == "__main__":
    main()
