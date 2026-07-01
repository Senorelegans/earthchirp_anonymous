#!/usr/bin/env python3
"""
02_a2o_pilot.py — A2O conservation pilot: species-resolved multi-year cicada ACTIVITY trend.

THE Paper-2 proof-of-concept. Frozen Perch 2.0 (settled tool) is used to detect Australian cicada species
in the Australian Acoustic Observatory (A2O) over 6+ years, producing a species-resolved activity/phenology
time series — the downstream conservation deliverable nobody has shown.

Pipeline:
  (1) PROTOTYPES: pull Australian cicada species prototypes straight from the Paper-1 GLOBAL reference library
      (global_reflib_protos.npy, the Zenodo-archived recogniser prototypes) -> one 1536-d prototype per species
      (frozen, free, identical to the recogniser paper; all 31 InsectSet459 AU species are in the library).
  (2) SAMPLE: A2O API (api.acousticobservatory.org), stratified — N recordings per month per site across all
      years (balanced in time, not a random scoop).
  (3) DETECT: for each sampled recording, download a few 5 s windows (media.flac, 22.05 kHz), Perch-embed,
      cosine-match to the cicada prototypes -> per-species max similarity (an activity index).
  (4) AGGREGATE: per (year-month, species) -> mean activity -> the multi-year trend.

A2O is 22.05 kHz (11 kHz Nyquist) = audible band; Australian cicadas call 3-10 kHz, well captured. Report
ACTIVITY/occupancy, NOT abundance (calling-rate != abundance). CPU-only Perch. Source: InsectSet459 +
A2O (acousticobservatory.org, CC-BY).
USAGE: python3 02_a2o_pilot.py --reflib <global reflib stem> --sites 209,212 --per_month 10 \
         --years 2020-2025 --windows 3 --out <out_stem>
"""
import argparse, io, os, time, numpy as np, pandas as pd, requests, soundfile as sf, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.acousticobservatory.org"
SR, WIN_S = 32000, 5.0
WIN = int(SR * WIN_S)
AU_GENERA = ("Psaltoda", "Cyclochila", "Cicadetta", "Yoyetta", "Galanga", "Aleeta", "Henicopsaltria",
             "Thopha", "Arunta", "Pauropsalta", "Cystosoma", "Macrotristria", "Anapsaltoda")


def build_prototypes(reflib_stem):
    """Australian-cicada prototypes pulled straight from the Paper-1 GLOBAL reference library (the Zenodo-archived,
    group-label-fixed species prototypes), so Paper 2 uses the identical settled prototypes as the recogniser paper
    rather than a separate InsectSet459 build. The AU_GENERA filter pulls every Australian cicada the library carries
    (68 species; all 31 InsectSet459 AU species are among them). Species names are emitted
    as Genus_species (Title_case underscore) to match the downstream scripts and the existing activity parquets."""
    P = np.load(f"{reflib_stem}_reflib_protos.npy")
    idx = pd.read_parquet(f"{reflib_stem}_reflib_index.parquet")
    is_sp = (idx.level == "species").to_numpy()
    Psp, nms = P[is_sp], idx.name.to_numpy()[is_sp]
    protos, names = [], []
    for v, nm in zip(Psp, nms):
        parts = str(nm).strip().replace("_", " ").split("(")[0].split()[:2]
        if not parts:
            continue
        if any(g.lower() in " ".join(parts).lower() for g in AU_GENERA):
            # emit Genus_species (Title_case underscore) to match downstream scripts + existing activity parquets
            name = "_".join([parts[0].capitalize()] + [p.lower() for p in parts[1:]])
            protos.append(v / (np.linalg.norm(v) + 1e-9)); names.append(name)
    print(f"  {len(names)} Australian cicada prototypes (from the global reference library: {reflib_stem})", flush=True)
    return np.stack(protos), names


def list_all_sites():
    """All A2O site IDs (paging through /sites)."""
    ids, page = [], 1
    while True:
        r = requests.get(f"{API}/sites", params={"paging[items]": 100, "paging[page]": page}, timeout=30).json()
        data = r.get("data", [])
        if not data: break
        ids += [s["id"] for s in data]
        tot = r.get("meta", {}).get("paging", {}).get("total")
        if tot is not None and len(ids) >= tot: break
        page += 1
    return sorted(ids)


def sample_recordings(site_id, per_month, y0, y1):
    """Stratified: up to per_month recordings per (year, month) for a site, across [y0, y1]."""
    recs = []
    for yr in range(y0, y1 + 1):
        for mo in range(1, 13):
            lo = f"{yr}-{mo:02d}-01"; hi = f"{yr + (mo == 12)}-{(mo % 12) + 1:02d}-01"
            body = {"filter": {"site_id": {"eq": site_id},
                               "recorded_date": {"greater_than_or_equal": lo, "less_than": hi},
                               "duration_seconds": {"greater_than": 30}},
                    "sorting": {"order_by": "recorded_date", "direction": "asc"},
                    "paging": {"items": per_month}}
            try:
                r = requests.post(f"{API}/audio_recordings/filter", json=body, timeout=30).json()
                for d in r.get("data", []):
                    recs.append((d["id"], d["recorded_date"][:7], float(d["duration_seconds"]), site_id))
            except Exception as e:
                print(f"   sample err {yr}-{mo}: {e}", flush=True)
    return recs


def download_windows(rec, windows):
    """Download `windows` evenly-spaced 5 s segments for one recording (the PARALLEL unit, IO-bound).
    Returns (rec, [waveforms]) — Perch embedding stays serial in the main thread (TF not thread-safe)."""
    rid, ym, dur, sid = rec
    offs = np.linspace(5, max(6, dur - WIN_S - 5), windows)
    wavs = []
    for o in offs:
        try:
            url = f"{API}/audio_recordings/{rid}/media.flac?start_offset={o:.1f}&end_offset={o + WIN_S:.1f}"
            raw = requests.get(url, timeout=40).content
            w, sr = sf.read(io.BytesIO(raw))
            if w.ndim > 1: w = w.mean(1)
            if sr != SR: w = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=SR)
            w = np.pad(w, (0, WIN - len(w)))[:WIN] if len(w) < WIN else w[:WIN]
            wavs.append(w.astype(np.float32))
        except Exception:
            pass
    return rec, wavs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reflib", default="./data/insect_global/global",
                    help="global reference library stem (Paper-1 archived prototypes); reads <stem>_reflib_protos.npy")
    ap.add_argument("--sites", default="209,212", help="comma list, or 'all' for every A2O site")
    ap.add_argument("--per_month", type=int, default=10)
    ap.add_argument("--years", default="2020-2025"); ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--dl_workers", type=int, default=16, help="parallel download threads")
    ap.add_argument("--model", default="perch_v2_cpu", help="perch_v2_cpu (Mac) or perch_v2 (GPU box)")
    ap.add_argument("--ckpt_every", type=int, default=2000, help="flush parquet every N recordings (resumable)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.years.split("-"))
    out = os.path.expanduser(args.out)
    protos, names = build_prototypes(os.path.expanduser(args.reflib))

    sites = list_all_sites() if args.sites.strip() == "all" else [int(s) for s in args.sites.split(",")]
    print(f"  {len(sites)} sites -> sampling {args.per_month}/month x {y0}-{y1} (parallel)...", flush=True)
    recs = []; sdone = 0
    with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:    # parallelize the metadata sampling
        futs = {ex.submit(sample_recordings, sid, args.per_month, y0, y1): sid for sid in sites}
        for fut in as_completed(futs):
            recs += fut.result(); sdone += 1
            if sdone % 25 == 0: print(f"   sampled {sdone}/{len(sites)} sites ({len(recs)} recs)", flush=True)
    print(f"  total sampled: {len(recs)} recordings", flush=True)

    # RESUME: skip recordings already in the checkpoint parquet
    pq = f"{out}_a2o_activity.parquet"
    rows = []; done_ids = set()
    if os.path.exists(pq):
        prev = pd.read_parquet(pq); rows = prev.values.tolist(); done_ids = set(prev.rec_id.unique())
        print(f"  resuming: {len(done_ids)} recordings already done, {len(rows)} rows loaded", flush=True)
    recs = [r for r in recs if r[0] not in done_ids]
    print(f"  {len(recs)} recordings to embed with '{args.model}' ({args.windows} windows each)...", flush=True)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name(args.model)
    cols = ["year_month", "site", "species", "activity", "rec_id"]
    t0 = time.time(); done = 0; total = len(recs)
    # Process in BOUNDED BATCHES: submit a chunk, drain it, let its futures (and the downloaded audio they
    # hold) free before the next chunk. Submitting all futures at once retains every recording's wavs in RAM
    # -> OOM. Batch caps in-flight audio to ~BATCH recordings.
    BATCH = max(args.dl_workers * 8, 512)
    with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
        for b0 in range(0, total, BATCH):
            batch = recs[b0:b0 + BATCH]
            futs = [ex.submit(download_windows, r, args.windows) for r in batch]
            for fut in as_completed(futs):
                (rid, ym, dur, sid), wavs = fut.result(); done += 1
                if wavs:
                    E = model.batch_embed(np.stack(wavs))
                    E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(wavs), -1)[:, :1536]
                    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
                    sim = (En @ protos.T).max(0)           # best window per species -> activity index
                    for j, s in enumerate(names):
                        rows.append([ym, sid, s, float(sim[j]), rid])   # rec_id kept for spot-check trace-back
                if done % 50 == 0:
                    print(f"   {done}/{total}  {done/(time.time()-t0):.1f} rec/s", flush=True)
            futs = None                                     # free this batch's futures + retained audio
            if done % args.ckpt_every < BATCH:              # resumable checkpoint (~every ckpt_every recs)
                pd.DataFrame(rows, columns=cols).to_parquet(pq, index=False)
                print(f"   [ckpt] wrote {len(rows)} rows after {done} recs", flush=True)
    df = pd.DataFrame(rows, columns=cols)
    df.to_parquet(pq, index=False)
    top = df.groupby("species").activity.mean().sort_values(ascending=False)
    print(f"\n  wrote {pq} ({len(df)} rows, {df.year_month.nunique()} months, {df.site.nunique()} sites)", flush=True)
    print("  top cicada species by mean activity:", flush=True)
    for s, v in top.head(8).items():
        print(f"    {v:.3f}  {s}", flush=True)


if __name__ == "__main__":
    main()
