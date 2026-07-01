#!/usr/bin/env python3
"""
82_bat_openset_full.py — FULL-SCALE bat open-set: all NABat species (known library + held-out in-corpus novel) +
MORCEGOTECA Neotropical recordings as a CROSS-CORPUS novelty probe (the stronger generalization claim). Successor
to 81 (which used a 16-sp subset and showed reject-AUROC 0.905 / cluster-NMI 0.952 / placement~chance with TE x8).

Design:
- Read WAVs straight from the NABat per-species zips (no 60 GB extraction); cap clips/species.
- Normalise ALL audio to 256 kHz so NABat (256 k) and MORCEGOTECA (384 k) get the SAME TE x8 fold (avoids a
  TE-factor confound in the cross-corpus comparison). TE x8 = feed 160000 native(256k) samples AS 32 kHz ->
  folds 0-128 kHz into Perch's 0-16 kHz band.
- KNOWN = ~2/3 of NABat species (library prototypes, recording-disjoint proto/test split).
  NOVEL_in = held-out ~1/3 of NABat species. NOVEL_cross = MORCEGOTECA. OUT = NOISE class.
- Metrics (baseband vs TE x8):
  REJECT  reject-AUROC of known-test vs {NOVEL_in}, {MORCEGOTECA}, {NOISE}.
  DISCOVER cluster NMI of NOVEL_in species (and MORCEGOTECA where n permits).
  PLACE   genus/family placement of NOVEL_in clips, WITH a known-test placement CONTROL (diagnoses 81's
          below-chance genus: if known-test also low -> prototype bug; if known high & novel low -> acoustic
          convergence is real, calls track sonotype not phylogeny).
Data: NABat ML v1.0 (USGS 10.5066/P969TX8F, 256 kHz, voucher-verified) + MORCEGOTECA (ppbio.inpa.gov.br, 384 kHz).
USAGE: python3 82_bat_openset_full.py [--cap 45]
"""
import argparse, os, glob, zipfile, io, csv, re, numpy as np, soundfile as sf, librosa, pandas as pd
from sklearn.metrics import roc_auc_score, normalized_mutual_info_score as nmi
from sklearn.cluster import AgglomerativeClustering

BATS = "./data/datasets/bats"; MORC = f"{BATS}/morcegoteca"
NAT, SR, WIN = 256000, 32000, 5 * 32000; TE = NAT // SR
l2 = lambda M: M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def taxonomy():
    m = {}; p = f"{BATS}/NABat_Species_Codes.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            m[r["4 Letter Code"].strip()] = (r["Family"].strip(), r["Genus"].strip())
    return m


def peak_center(w):
    hop = NAT // 100
    if len(w) <= WIN: return len(w) // 2
    return int(np.argmax(np.add.reduceat(w * w, np.arange(0, len(w), hop))) * hop)


def windows_from_wav(w, sr):
    if sr != NAT and len(w): w = librosa.resample(w, orig_sr=sr, target_sr=NAT)   # normalise to 256k -> uniform TE x8
    c = peak_center(w)
    a = w[max(0, c - 5 * NAT // 2): c + 5 * NAT // 2]
    ab = librosa.resample(a, orig_sr=NAT, target_sr=SR) if len(a) else np.zeros(WIN, np.float32)
    bb = np.pad(ab, (0, max(0, WIN - len(ab))))[:WIN]
    s = w[max(0, c - WIN // 2): c + WIN // 2]
    te = np.pad(s, (0, max(0, WIN - len(s))))[:WIN]
    return bb, te


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=45); args = ap.parse_args()
    tax = taxonomy(); rng = np.random.RandomState(0)
    BB, TEr, code, rec, corpus = [], [], [], [], []
    # NABat: read from zips
    for z in sorted(glob.glob(f"{BATS}/zips/*.zip")):
        c = os.path.basename(z)[:-4]
        try: zf = zipfile.ZipFile(z)
        except Exception: print(f"  bad zip {c}", flush=True); continue
        names = [n for n in zf.namelist() if n.lower().endswith(".wav")]; rng.shuffle(names); names = names[:args.cap]
        n_ok = 0
        for n in names:
            try: w, sr = sf.read(io.BytesIO(zf.read(n)))
            except Exception: continue
            if w.ndim > 1: w = w.mean(1)
            bb, te = windows_from_wav(w.astype(np.float32), sr)
            BB.append(bb); TEr.append(te); code.append(c); rec.append(os.path.basename(n)); corpus.append("nabat"); n_ok += 1
        print(f"  nabat {c}: {n_ok}", flush=True)
    # MORCEGOTECA cross-corpus
    for p in sorted(glob.glob(f"{MORC}/*.wav")):
        sp = "MORC_" + re.sub(r"\d+$", "", os.path.splitext(os.path.basename(p))[0])
        try: w, sr = sf.read(p)
        except Exception: continue
        if w.ndim > 1: w = w.mean(1)
        bb, te = windows_from_wav(w.astype(np.float32), sr)
        BB.append(bb); TEr.append(te); code.append(sp); rec.append(os.path.basename(p)); corpus.append("morceg")
    BB, TEr = np.stack(BB), np.stack(TEr)
    code, rec, corpus = np.array(code), np.array(rec), np.array(corpus)
    print(f"  total clips {len(code)} | morceg {int((corpus=='morceg').sum())}", flush=True)

    species = sorted(set(code[(corpus == "nabat") & (code != "NOISE")]))
    novel_in = set(species[::3]); known = sorted(set(species) - novel_in)     # ~1/3 held out, spans genera
    print(f"  KNOWN {len(known)} | NOVEL_in {len(novel_in)} | morceg sp {len(set(code[corpus=='morceg']))} | NOISE {'yes' if (code=='NOISE').any() else 'no'}", flush=True)

    from perch_hoplite.zoo import model_configs
    model = model_configs.load_model_by_name("perch_v2_cpu")
    def embed(W, tag):
        o = []
        for i in range(0, len(W), 16):
            E = model.batch_embed(np.stack(W[i:i+16]))
            o.append(np.asarray(E.embeddings if hasattr(E, "embeddings") else E).reshape(len(W[i:i+16]), -1)[:, :1536])
            if (i+16) % 320 == 0: print(f"    {tag} {i+16}/{len(W)}", flush=True)
        return l2(np.vstack(o))
    print("  embedding baseband ...", flush=True); Ebb = embed(BB, "bb")
    print(f"  embedding TE x{TE} ...", flush=True); Ete = embed(TEr, "te")
    np.savez(f"{BATS}/bat_openset_full_cache.npz", Ebb=Ebb, Ete=Ete, code=code, rec=rec, corpus=corpus)

    def evaluate(E, name):
        # known prototypes + genus/family prototypes, recording-disjoint proto/test
        protos, ktest_idx = [], []
        gen_proto, fam_proto = {}, {}
        for c in known:
            idx = np.where(code == c)[0]; recs = rec[idx]; ur = sorted(set(recs))
            r2 = np.random.RandomState(1); r2.shuffle(ur); half = max(1, len(ur)//2); pr = set(ur[:half])
            pm = np.array([r in pr for r in recs])
            if pm.sum() == 0 or (~pm).sum() == 0: pm = np.arange(len(idx)) % 2 == 0
            pv = E[idx[pm]].mean(0); protos.append((c, pv)); ktest_idx += list(idx[~pm])
            fam, gen = tax.get(c, ("?", "?")); gen_proto.setdefault(gen, []).append(pv); fam_proto.setdefault(fam, []).append(pv)
        cnames = [c for c, _ in protos]; P = l2(np.stack([v for _, v in protos]))
        ktest = np.array(ktest_idx)
        gnames = list(gen_proto); G = l2(np.stack([np.mean(gen_proto[g], 0) for g in gnames]))
        fnames = list(fam_proto); F = l2(np.stack([np.mean(fam_proto[f], 0) for f in fnames]))

        ms = lambda idx: (E[idx] @ P.T).max(1)
        s_in = ms(ktest)
        groups = {"NOVEL_in": np.where(np.isin(code, list(novel_in)))[0],
                  "MORCEGOTECA(x-corpus)": np.where(corpus == "morceg")[0],
                  "NOISE": np.where(code == "NOISE")[0]}
        print(f"\n  [{name}] REJECT (known-test in-dist, n={len(s_in)}):", flush=True)
        for gname, gi in groups.items():
            if len(gi) < 5: print(f"     {gname}: n={len(gi)} too few", flush=True); continue
            so = ms(gi); au = roc_auc_score(np.r_[np.ones(len(s_in)), np.zeros(len(so))], np.r_[s_in, so])
            print(f"     reject-AUROC known-vs-{gname}: {au:.3f}  (n_out={len(gi)})", flush=True)

        def clust(idx, lab):
            if len(idx) < 6: return
            y = code[idx]; b = -1
            for t in np.linspace(0.05, 1.5, 24):
                try: cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(E[idx])
                except Exception: continue
                if 1 < len(set(cl)) < len(idx)*0.9: b = max(b, nmi(y, cl))
            k = len(set(y)); clk = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(E[idx])
            pur = pd.DataFrame({"c": clk, "y": y}).groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum()/len(y)
            print(f"  [{name}] DISCOVER {lab}: NMI {b:.3f} | purity@k={k} {pur:.3f}  (n={len(idx)}, {k} sp)", flush=True)
        clust(groups["NOVEL_in"], "NOVEL_in")
        clust(groups["MORCEGOTECA(x-corpus)"], "MORCEGOTECA")

        def place(idx, lab):
            for rank, names, M in (("genus", gnames, G), ("family", fnames, F)):
                ri = 1 if rank == "genus" else 0
                truth = np.array([tax.get(c, ("?", "?"))[ri] for c in code[idx]])
                pred = np.array(names)[(E[idx] @ M.T).argmax(1)]; ok = np.isin(truth, names)
                acc = 100*(pred[ok] == truth[ok]).mean() if ok.any() else float("nan")
                print(f"  [{name}] PLACE {lab} {rank}: {acc:.1f}% ({int(ok.sum())} clips, {len(names)} classes, chance ~{100/len(names):.1f}%)", flush=True)
        place(groups["NOVEL_in"], "NOVEL_in")
        place(ktest, "KNOWN-test(CONTROL)")            # if this is high but NOVEL_in low -> acoustic convergence is real, not a bug

    print("\n  ===== FULL BAT OPEN-SET =====", flush=True)
    evaluate(Ebb, "baseband"); evaluate(Ete, f"TE x{TE}")


if __name__ == "__main__":
    main()
