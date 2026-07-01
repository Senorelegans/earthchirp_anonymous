#!/usr/bin/env python3
"""
97_embedder_comparison.py — embedder ablation on ECOSoundSet (Perch 2.0 vs AVES). The early InsectSet459 embedder
test was leakage-confounded (Perch's training overlaps the iNaturalist/Xeno-canto insect audio that InsectSet459
draws on). ECOSoundSet is a clean venue: it is an independent 2026 corpus that postdates both Perch 2.0 (2025) and
AVES (2023), so neither encoder could have trained on it. We embed the SAME recording-disjoint clips (one per
recording-species, as in 87/92) with each encoder and run the IDENTICAL morphospecies clustering at the 0.40 cutoff
plus a recording-disjoint nearest-centroid accuracy, so only the encoder differs. Perch embeddings reuse 60's cache;
AVES (HuBERT-base, 16 kHz, mean-pooled to 768-d) is computed here from the same clips.
USAGE: python3 97_embedder_comparison.py
"""
import os, glob, json, numpy as np, pandas as pd, librosa, torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari, \
    adjusted_mutual_info_score as ami
from sklearn.model_selection import GroupShuffleSplit

SEG = "./data/ecosoundset"; MODELS = "./data/water/models"
INSECT = {"Orthoptera", "Hemiptera"}; CAP = 22; MIN = 20; THR = 0.40; SR = 16000
l2 = lambda M: M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)
norm = lambda s: " ".join(str(s).strip().lower().replace("_", " ").split("(")[0].split()[:2])

# ---- same recording-disjoint selection as 87/92, aligned to Perch's cache ----
have = {os.path.basename(p) for p in glob.glob(f"{SEG}/*.wav")}
d = pd.read_csv(f"{SEG}/annotated_audio_segments.csv", low_memory=False); d = d[d.label_category.isin(INSECT)].copy()
d["sp"] = d.label.map(norm); d = d[d.audio_segment_file_name.isin(have)].drop_duplicates("audio_segment_file_name")
vc = d.sp.value_counts(); d = d[d.sp.isin(vc[vc >= MIN].index)]
fn2rec = dict(zip(d.audio_segment_file_name, d.recording_id.astype(str)))
rng = np.random.RandomState(0); rows = []
for sp, g in d.groupby("sp"):
    f = g.audio_segment_file_name.tolist(); rng.shuffle(f); f = f[:CAP]
    for fn in f: rows.append({"fn": fn, "sp": sp, "rec": fn2rec[fn]})
sel = pd.DataFrame(rows); P = np.load(f"{SEG}/fewshot_emb.npy")
ok = np.linalg.norm(P, axis=1) > 0; sel, P = sel[ok].reset_index(drop=True), l2(P[ok])
first = sel.drop_duplicates(["rec", "sp"]).index.values
sel, P = sel.iloc[first].reset_index(drop=True), P[first]
y = pd.Categorical(sel.sp).codes; g = sel.rec.values
print(f"  {len(sel)} clips (one per recording-species), {sel.sp.nunique()} species", flush=True)

# ---- AVES embeddings of the same clips ----
dev = "mps" if torch.backends.mps.is_available() else "cpu"
import torchaudio
cfg = json.load(open(f"{MODELS}/aves-base-bio.model_config.json")); cfg.setdefault("aux_num_out", None)
aves = torchaudio.models.wav2vec2_model(**cfg)
aves.load_state_dict(torch.load(f"{MODELS}/aves-base-bio.torchaudio.pt", map_location="cpu"))
aves = aves.eval().to(dev)


def embed_batch(wavs):
    L = max(len(w) for w in wavs); x = torch.zeros(len(wavs), L); lens = torch.tensor([len(w) for w in wavs])
    for k, w in enumerate(wavs): x[k, :len(w)] = torch.from_numpy(w)
    with torch.no_grad():
        feats, out_lens = aves.extract_features(x.to(dev), lengths=lens.to(dev))
    h = feats[-1]; T = h.shape[1]
    mask = (torch.arange(T, device=dev)[None, :] < out_lens[:, None]).float().unsqueeze(-1)
    return ((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()


CACHE = f"{SEG}/aves_emb_recdisjoint.npy"
if os.path.exists(CACHE) and np.load(CACHE).shape[0] == len(sel):
    A = l2(np.load(CACHE)); print("  loaded cached AVES embeddings", flush=True)
else:
    A, buf = [], []
    for i, fn in enumerate(sel.fn):
        w, _ = librosa.load(f"{SEG}/{fn}", sr=SR, mono=True); buf.append(w[:5 * SR].astype(np.float32))
        if len(buf) == 16: A.append(embed_batch(buf)); buf = []
        if (i + 1) % 320 == 0: print(f"    AVES {i+1}/{len(sel)}", flush=True)
    if buf: A.append(embed_batch(buf))
    A = np.vstack(A); np.save(CACHE, A); A = l2(A)


def purity(yt, cp):
    df = pd.DataFrame({"c": cp, "y": yt}); return df.groupby("c").y.agg(lambda x: x.value_counts().iloc[0]).sum() / len(df)


def ncc(E, n=200):   # recording-disjoint nearest-centroid accuracy
    accs = []
    for tr, te in GroupShuffleSplit(n_splits=n, test_size=0.35, random_state=0).split(E, y, g):
        cls = sorted(set(y[tr]) & set(y[te]))
        if len(cls) < 2: continue
        cen = l2(np.stack([E[tr][y[tr] == c].mean(0) for c in cls])); mm = np.isin(y[te], cls)
        accs.append((np.array(cls)[(E[te][mm] @ cen.T).argmax(1)] == y[te][mm]).mean())
    return np.mean(accs)


def best_cluster(E):
    """Each embedder at its OWN NMI-maximising threshold (fair: AVES's tighter cosine geometry needs a smaller
    cutoff than Perch, so a single fixed cutoff would unfairly collapse it)."""
    best = (-1, None)
    for t in np.linspace(0.02, 1.5, 40):
        cl = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=t).fit_predict(E)
        if 1 < len(set(cl)) < len(E) * 0.95:
            s = nmi(y, cl)
            if s > best[0]: best = (s, cl)
    return best[1]


K = len(set(y))   # fair clustering: force the true number of clusters, so over-segmentation can't confound
print(f"\n  {'encoder':>8} {'dim':>5} {'NCC-acc':>8} {'ARI@k':>6} {'NMI@k':>6} {'AMI@k':>6}  (acc = recording-disjoint nearest-centroid; @k = clustering forced to {K} clusters)", flush=True)
RES = {}
for name, E in (("Perch", P), ("AVES", A)):
    clk = AgglomerativeClustering(n_clusters=K, metric="cosine", linkage="average").fit_predict(E)
    RES[name] = {"acc": 100 * ncc(E), "ARI": ari(y, clk), "NMI": nmi(y, clk), "AMI": ami(y, clk), "dim": E.shape[1]}
    r = RES[name]
    print(f"  {name:>8} {r['dim']:>5} {r['acc']:7.0f}% {r['ARI']:6.2f} {r['NMI']:6.2f} {r['AMI']:6.2f}", flush=True)
print(f"\n  FOR FIG: " + " ".join(f"{n}_acc={RES[n]['acc']:.0f} {n}_ari={RES[n]['ARI']:.2f} {n}_nmi={RES[n]['NMI']:.2f} {n}_ami={RES[n]['AMI']:.2f}" for n in ("Perch", "AVES")), flush=True)
