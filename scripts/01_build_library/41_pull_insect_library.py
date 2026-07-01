#!/usr/bin/env python3
"""
41_pull_insect_library.py — harvest the WORLD's open insect sound recordings (GBIF media: iNaturalist +
observation.org + museums) and embed them with frozen Perch, to grow the global reference library (39) from
459 species toward ~1850+ species (Orthoptera + Cicadidae). Breadth, not long-term — one+ prototype/species.

Pipeline: GBIF /occurrence/search (mediaType=Sound) for Orthoptera + Cicadidae -> (species, family, audio_url),
deduped. Then PARALLEL download+decode (m4a/mp3/wav via librosa+ffmpeg) -> loudest 5 s window -> BATCHED
frozen-Perch embed (CPU on Mac) -> append (emb, species, family, url). Resumable: skips URLs already done.
Output feeds 39_insect_reference_library.py (point its stem here) to rebuild prototypes at scale.
Source: GBIF API (api.gbif.org, open). USAGE: python3 41_pull_insect_library.py --out <stem> [--per_species N] [--dl_workers 32]
"""
import argparse, io, os, time, tempfile, numpy as np, pandas as pd, requests, librosa
from concurrent.futures import ThreadPoolExecutor, as_completed

GBIF = "https://api.gbif.org/v1"; SR, WIN = 32000, 5 * 32000
H = {"User-Agent": "Mozilla/5.0 (bioacoustics reference library)"}
FAMILIES = ["Orthoptera", "Cicadidae"]   # Orthoptera covers Tettigoniidae/Gryllidae/Acrididae; +cicadas


def gget(url, params, tries=5):
    """GET with retries (GBIF intermittently times out on deep pagination)."""
    for t in range(tries):
        try:
            return requests.get(url, params=params, timeout=90, headers=H).json()
        except Exception as e:
            if t == tries - 1: print(f"   gget gave up: {e}", flush=True); return {}
            time.sleep(2 * (t + 1))
    return {}


def harvest(families, per_species, max_recordings=None, ckpt_path=None):
    """All (url, species, family) with Sound media; optional per-species cap. Deduped by url.
    Resumable: loads ckpt_path if present, saves every 10k (harvest is slow GBIF pagination)."""
    seen, rows, spc = set(), [], {}
    if ckpt_path and os.path.exists(ckpt_path):
        prev = pd.read_parquet(ckpt_path)
        rows = list(zip(prev.url, prev.species, prev.family)); seen = set(prev.url)
        for s in prev.species: spc[s] = spc.get(s, 0) + 1
        print(f"   resuming harvest: {len(rows)} URLs already collected", flush=True)
    for fam in families:
        key = gget(f"{GBIF}/species/match", {"name": fam}).get("usageKey")
        off, tot = 0, None
        while off < 100000:
            r = gget(f"{GBIF}/occurrence/search",
                     {"taxonKey": key, "mediaType": "Sound", "limit": 300, "offset": off})
            res = r.get("results", []); tot = r.get("count", 0)
            if not res: break
            for o in res:
                sp = o.get("species")
                if not sp: continue
                for m in o.get("media", []):
                    u = m.get("identifier")
                    if m.get("type") == "Sound" and u and u not in seen:
                        if per_species and spc.get(sp, 0) >= per_species: continue
                        seen.add(u); spc[sp] = spc.get(sp, 0) + 1
                        rows.append((u, sp, fam))
            off += 300
            if off % 3000 == 0:
                print(f"   {fam}: harvested {len(rows)} urls ({off}/{tot})", flush=True)
                if ckpt_path: pd.DataFrame(rows, columns=["url", "species", "family"]).to_parquet(ckpt_path, index=False)
            if max_recordings and len(rows) >= max_recordings: break
        print(f"  {fam}: {len([r for r in rows if r[2]==fam])} urls, {len(set(r[1] for r in rows if r[2]==fam))} species", flush=True)
    return rows


def load5s(url):
    try:
        b = requests.get(url, timeout=(8, 45), headers=H).content
        ext = os.path.splitext(url.split("?")[0])[1] or ".mp3"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f: f.write(b); p = f.name
        try:
            w, _ = librosa.load(p, sr=SR, mono=True)
        finally: os.unlink(p)
        if len(w) < SR: return None
        if len(w) > WIN:                                  # loudest 5 s window
            hop = WIN // 2; starts = range(0, len(w) - WIN + 1, hop)
            s = max(starts, key=lambda a: float(np.abs(w[a:a + WIN]).mean())); w = w[s:s + WIN]
        return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--per_species", type=int, default=None)
    ap.add_argument("--dl_workers", type=int, default=32); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--model", default="perch_v2_cpu", help="perch_v2_cpu (Mac) or perch_v2 (GPU box)")
    ap.add_argument("--max_recordings", type=int, default=None, help="cap harvest (smoke test)")
    ap.add_argument("--harvest_only", action="store_true", help="harvest URL list to <out>_urls.parquet, then exit (no GPU)")
    ap.add_argument("--from_urls", action="store_true", help="skip harvest; embed from <out>_urls.parquet")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    urls_pq = f"{out}_urls.parquet"

    # HARVEST (network-bound, no GPU) is split from EMBED (GPU). Harvest locally cheap, embed on the box.
    if args.from_urls and os.path.exists(urls_pq):
        u = pd.read_parquet(urls_pq); rows = list(zip(u.url, u.species, u.family))
        print(f"  loaded {len(rows)} harvested URLs from {urls_pq}", flush=True)
    else:
        print("  harvesting GBIF sound media (Orthoptera + Cicadidae)...", flush=True)
        rows = harvest(FAMILIES, args.per_species, args.max_recordings, ckpt_path=urls_pq)
        pd.DataFrame(rows, columns=["url", "species", "family"]).to_parquet(urls_pq, index=False)
        print(f"  harvested {len(rows)} URLs, {len(set(r[1] for r in rows))} species -> {urls_pq}", flush=True)
    if args.harvest_only:
        print("  --harvest_only: done (run with --from_urls --model perch_v2 on the GPU box to embed)", flush=True)
        return
    print(f"  embedding {len(rows)} recordings with '{args.model}'...", flush=True)

    # resume
    embp, idxp = f"{out}_emb.npy", f"{out}_index.parquet"
    done = set(); embs = []; meta = []
    if os.path.exists(idxp):
        prev = pd.read_parquet(idxp); done = set(prev.url); meta = prev.to_dict("records")
        embs = list(np.load(embp)); print(f"  resuming: {len(done)} already embedded", flush=True)
    todo = [r for r in rows if r[0] not in done]
    print(f"  {len(todo)} to download+embed", flush=True)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name(args.model)
    t0 = time.time(); n = 0; buf_w, buf_m = [], []

    def flush_batch():
        nonlocal embs, meta
        if not buf_w: return
        E = model.batch_embed(np.stack(buf_w))
        E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(buf_w), -1)[:, :1536]
        for e, m in zip(E, buf_m): embs.append(e.astype(np.float32)); meta.append(m)
        buf_w.clear(); buf_m.clear()

    with ThreadPoolExecutor(max_workers=args.dl_workers) as ex:
        futs = {ex.submit(load5s, u): (u, sp, fam) for (u, sp, fam) in todo}
        for fut in as_completed(futs):
            u, sp, fam = futs[fut]; w = fut.result(); n += 1
            if w is not None:
                buf_w.append(w); buf_m.append({"url": u, "species": sp, "family": fam})
                if len(buf_w) >= args.batch: flush_batch()
            if n % 200 == 0: print(f"   {n}/{len(todo)}  {n/(time.time()-t0):.1f} rec/s  ({len(embs)} embedded)", flush=True)
            if n % args.ckpt_every == 0:
                flush_batch()
                np.save(embp, np.stack(embs)); pd.DataFrame(meta).to_parquet(idxp, index=False)
    flush_batch()
    np.save(embp, np.stack(embs)); pd.DataFrame(meta).to_parquet(idxp, index=False)
    df = pd.DataFrame(meta)
    print(f"\n  DONE: {len(df)} clips, {df.species.nunique()} species, {df.family.nunique()} families", flush=True)
    print(f"  wrote {embp}, {idxp}", flush=True)


if __name__ == "__main__":
    main()
