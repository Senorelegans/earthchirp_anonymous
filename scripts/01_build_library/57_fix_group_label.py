#!/usr/bin/env python3
"""
57_fix_group_label.py — correct one stray taxonomic-group label in the built reference library.

One species, Cycloptilum trigonipalpum, arrived from SINA with family="Insecta" (a class-level placeholder), so
52_build_global_reflib.py (group = family.fillna) produced a spurious third group prototype. Its whole genus is
Orthoptera, and the library is only Orthoptera + Cicadidae, so the correct rule is group = Cicadidae if the family
is Cicadidae else Orthoptera. This script applies that WITHOUT re-running the full merge: it keeps the species- and
genus-level prototypes byte-identical and only recomputes the (now two) group prototypes from the same per-clip
embeddings, exactly as protos_for() in script 52 does (L2-normalised mean of each group's clips).

It first VALIDATES that recomputing the CURRENT (3-group) prototypes from the embeddings reproduces the stored ones,
so we know the recomputation matches the pipeline before trusting the relabelled version. Originals are backed up to
*.bak before any overwrite.

USAGE: python3 57_fix_group_label.py --rl <insect_global dir>/global [--apply]
       (without --apply it only validates and reports; --apply writes the corrected files)
"""
import argparse, os, shutil, numpy as np, pandas as pd


def l2(M):
    n = np.linalg.norm(M, axis=1, keepdims=True); n[n == 0] = 1.0
    return (M / n).astype(np.float32)


def group_protos(groups, E):
    names = sorted(g for g in set(groups) if g)
    M = np.array([E[groups == g].mean(0) for g in names], np.float32)
    return names, l2(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", required=True, help="library stem (expects <rl>_perch_emb.npy, _index.parquet, _reflib_*)")
    ap.add_argument("--apply", action="store_true", help="write the corrected files (otherwise validate only)")
    a = ap.parse_args()
    rl = os.path.expanduser(a.rl)

    E = np.load(f"{rl}_perch_emb.npy")
    idx = pd.read_parquet(f"{rl}_index.parquet")
    protos = np.load(f"{rl}_reflib_protos.npy")
    pidx = pd.read_parquet(f"{rl}_reflib_index.parquet")
    assert len(E) == len(idx), f"emb/index misaligned: {len(E)} vs {len(idx)}"
    print(f"  loaded {len(E)} clips, {len(pidx)} prototypes; group split now {idx.group.value_counts().to_dict()}", flush=True)

    # ---- VALIDATE: recompute current (3-group) protos and compare to stored ----
    gmask = pidx.level.values == "group"
    stored_names = pidx[gmask].name.tolist()
    stored_P = protos[gmask]
    cur_names, cur_P = group_protos(idx.group.to_numpy(), E)
    name_to_cur = {n: cur_P[i] for i, n in enumerate(cur_names)}
    maxdiff = max(float(np.abs(name_to_cur[n] - stored_P[i]).max()) for i, n in enumerate(stored_names))
    print(f"  VALIDATION: recomputed current group protos vs stored, max abs diff = {maxdiff:.2e} "
          f"({'OK' if maxdiff < 1e-5 else 'MISMATCH — do not apply'})", flush=True)
    if maxdiff >= 1e-5:
        raise SystemExit("recomputation does not match the stored prototypes; aborting")

    # ---- FIX: everything non-Cicadidae -> Orthoptera (collapses the stray 'Insecta') ----
    idx2 = idx.copy()
    moved = (~idx2.group.isin(["Cicadidae", "Orthoptera"])).sum()
    idx2.loc[~idx2.group.isin(["Cicadidae"]), "group"] = "Orthoptera"
    new_names, new_P = group_protos(idx2.group.to_numpy(), E)
    nclip = {g: int((idx2.group == g).sum()) for g in new_names}
    sp_species = idx2.drop_duplicates("species").group.value_counts().to_dict()
    print(f"  FIX: relabelled {moved} clip(s) to Orthoptera; group split now {idx2.group.value_counts().to_dict()}", flush=True)
    print(f"       species-level split: {sp_species}  (sum {sum(sp_species.values())})", flush=True)

    # ---- rebuild reflib: keep species+genus rows byte-identical, replace group rows ----
    nong = ~gmask
    new_protos = np.vstack([protos[nong], new_P]).astype(np.float32)
    new_pidx = pd.concat([pidx[nong],
                          pd.DataFrame([{"name": n, "level": "group", "n_clips": nclip[n]} for n in new_names])],
                         ignore_index=True)
    print(f"  rebuilt reflib: {new_pidx.level.value_counts().to_dict()}  ({len(new_pidx)} rows)", flush=True)

    if not a.apply:
        print("  (validate-only; re-run with --apply to write)", flush=True)
        return
    for f in (f"{rl}_reflib_protos.npy", f"{rl}_reflib_index.parquet", f"{rl}_index.parquet"):
        shutil.copy2(f, f + ".bak")
    np.save(f"{rl}_reflib_protos.npy", new_protos)
    new_pidx.to_parquet(f"{rl}_reflib_index.parquet", index=False)
    idx2.to_parquet(f"{rl}_index.parquet", index=False)
    print(f"  WROTE corrected {rl}_reflib_protos.npy + _reflib_index.parquet + _index.parquet (backups at *.bak)", flush=True)


if __name__ == "__main__":
    main()
