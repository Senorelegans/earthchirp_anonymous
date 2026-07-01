#!/usr/bin/env python3
"""
52_build_global_reflib.py — merge the per-source frozen-Perch embeddings (GBIF lib + Xeno-canto net-new + SINA)
into ONE global EarthChirp reference library, with species-name normalisation so the same taxon coming from
different sources (GBIF "Genus species" vs XC "Genus_species") collapses to a single label instead of splitting.

Emits two artefacts:
  (1) global_perch_emb.npy + global_index.parquet  — per-clip embeddings + (species, genus, group) labels;
      this is the training table for the classifier head (44_classifier_head.py --stem global).
  (2) global_reflib_protos.npy + global_reflib_index.parquet — TIERED prototypes (species / genus / group),
      L2-normalised mean-pooled embeddings, the detection asset (40_openset_recognizer.py).

Source embeddings produced by 41_pull_insect_library.py (--from_urls) per source. Cols per source index: url, species, family.
USAGE: python3 52_build_global_reflib.py --data <insect_global dir> --out <insect_global dir>/global
"""
import argparse, os, numpy as np, pandas as pd

SOURCES = ["lib", "xc_netnew", "sina", "insectsingers"]   # GBIF, Xeno-canto net-new, SINA, InsectSingers


def norm_species(s):
    return str(s).strip().lower().replace("_", " ").split("(")[0].strip()


def l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True); n[n == 0] = 1.0
    return M / n


def protos_for(labels, E, min_clips=1):
    names, M, ns = [], [], []
    for lab in sorted(set(labels)):
        if not lab: continue
        m = labels == lab
        if m.sum() < min_clips: continue
        names.append(lab); M.append(E[m].mean(0)); ns.append(int(m.sum()))
    return names, l2(np.array(M, np.float32)), ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--min_species_clips", type=int, default=1)
    args = ap.parse_args()
    data = os.path.expanduser(args.data); out = os.path.expanduser(args.out)

    embs, rows = [], []
    for src in SOURCES:
        ep, ip = f"{data}/{src}_emb.npy", f"{data}/{src}_index.parquet"
        if not (os.path.exists(ep) and os.path.exists(ip)):
            print(f"  skip {src} (missing)", flush=True); continue
        E = np.load(ep); idx = pd.read_parquet(ip).iloc[:len(E)].copy()
        E = E[:len(idx)]
        idx["source"] = src
        embs.append(E); rows.append(idx)
        print(f"  {src}: {len(idx)} clips", flush=True)

    idx = pd.concat(rows, ignore_index=True)
    E = np.vstack(embs).astype(np.float32)
    # drop unembedded/zero rows
    keep = np.linalg.norm(E, axis=1) > 0
    E, idx = E[keep], idx[keep].reset_index(drop=True)

    idx["species_n"] = idx.species.map(norm_species)
    idx["genus"] = idx.species_n.map(lambda s: s.split(" ")[0] if s else "")
    idx["group"] = idx.family.fillna("Orthoptera")   # Orthoptera / Cicadidae

    # de-dup: a few species appear in >1 source; that's fine, more clips = better prototype
    print(f"\n  merged: {len(idx)} clips, {idx.species_n.nunique()} species, "
          f"{idx.genus.nunique()} genera, {sorted(idx.group.unique())}", flush=True)

    # (1) per-clip training table for the classifier
    np.save(f"{out}_perch_emb.npy", E)
    pd.DataFrame({"species": idx.species_n, "genus": idx.genus, "group": idx.group,
                  "source": idx.source, "species_raw": idx.species}).to_parquet(f"{out}_index.parquet", index=False)
    print(f"  wrote {out}_perch_emb.npy + {out}_index.parquet (classifier table)", flush=True)

    # (2) tiered prototypes
    sp_names, sp_M, sp_n = protos_for(idx.species_n.to_numpy(), E, args.min_species_clips)
    ge_names, ge_M, ge_n = protos_for(idx.genus.to_numpy(), E, 1)
    gr_names, gr_M, gr_n = protos_for(idx.group.to_numpy(), E, 1)
    P = np.vstack([sp_M, ge_M, gr_M]).astype(np.float32)
    meta = pd.DataFrame(
        [{"name": n, "level": "species", "n_clips": c} for n, c in zip(sp_names, sp_n)]
        + [{"name": n, "level": "genus", "n_clips": c} for n, c in zip(ge_names, ge_n)]
        + [{"name": n, "level": "group", "n_clips": c} for n, c in zip(gr_names, gr_n)])
    np.save(f"{out}_reflib_protos.npy", P)
    meta.to_parquet(f"{out}_reflib_index.parquet", index=False)
    print(f"  PROTOTYPES: {len(sp_names)} species + {len(ge_names)} genus + {len(gr_names)} group "
          f"= {len(meta)} rows -> {out}_reflib_protos.npy", flush=True)
    # coverage: how many species have >=3 clips (stable prototype)
    stable = sum(1 for c in sp_n if c >= 3)
    print(f"  coverage: {stable}/{len(sp_names)} species have >=3 clips (stable); "
          f"{sum(1 for c in sp_n if c==1)} singletons", flush=True)


if __name__ == "__main__":
    main()
