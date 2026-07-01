#!/usr/bin/env python3
"""
make_example_data.py — generate the tiny SYNTHETIC example dataset that ships with EarthChirp so the recogniser
runs end to end with no downloads and no model. These are NOT real recordings or real prototypes; they are random
1536-d unit vectors arranged so the gate produces all three outcomes (named species, morphospecies, non-insect),
purely to exercise and demonstrate the interface (`python -m earthchirp.run --demo`).

Writes, next to this script:
    example_library_reflib_protos.npy / example_library_reflib_index.parquet   toy tiered prototypes
    example_outgroup.npy                                                        toy non-insect outgroup prototypes
    example_queries.npy                                                         toy clips to recognise
    example_labels.csv                                                          their ground-truth species/group

Re-generate with: python earthchirp/examples/make_example_data.py
"""
import os
import numpy as np
import pandas as pd

D = 1536
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(0)


def unit(M):
    return M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9, None)


# six toy species across two groups (a stand-in for Orthoptera vs Cicadidae)
SPECIES = [("gryllus campestris", "Orthoptera"), ("tettigonia viridissima", "Orthoptera"),
           ("chorthippus biguttulus", "Orthoptera"), ("oecanthus pellucens", "Orthoptera"),
           ("cicada orni", "Cicadidae"), ("lyristes plebejus", "Cicadidae")]

sp_vecs = unit(rng.randn(len(SPECIES), D).astype(np.float32))
groups = sorted({g for _, g in SPECIES})
gr_vecs = {}
for g in groups:                                   # group prototype = mean of its species directions
    gr_vecs[g] = unit(np.mean([sp_vecs[i] for i, (_, gg) in enumerate(SPECIES) if gg == g], axis=0))
genus = [s.split(" ")[0] for s, _ in SPECIES]

# tiered prototype block (species, then genus, then group), with a level/name index
rows, mats = [], []
for i, (s, g) in enumerate(SPECIES):
    rows.append(("species", s)); mats.append(sp_vecs[i])
for i, gname in enumerate(genus):
    rows.append(("genus", gname)); mats.append(sp_vecs[i])      # one genus per species in the toy set
for g in groups:
    rows.append(("group", g)); mats.append(gr_vecs[g])
protos = unit(np.stack(mats).astype(np.float32))
pidx = pd.DataFrame(rows, columns=["level", "name"])

# two toy non-insect outgroup prototypes (urban + geophony), unrelated directions
outgroup = unit(rng.randn(2, D).astype(np.float32))

# queries: 8 confident (near a species), 8 ambiguous (-> morphospecies), 4 non-insect (near an outgroup)
q, qsp, qgr = [], [], []
for _ in range(8):
    i = rng.randint(len(SPECIES))
    q.append(unit(sp_vecs[i] + 0.15 * rng.randn(D)))           # high cosine -> named
    qsp.append(SPECIES[i][0]); qgr.append(SPECIES[i][1])
for _ in range(8):
    i = rng.randint(len(SPECIES))
    q.append(unit(0.45 * sp_vecs[i] + 0.9 * rng.randn(D)))     # diffuse -> below gate -> morphospecies
    qsp.append(SPECIES[i][0]); qgr.append(SPECIES[i][1])
for _ in range(4):
    j = rng.randint(len(outgroup))
    q.append(unit(outgroup[j] + 0.15 * rng.randn(D)))          # near outgroup -> non-insect
    qsp.append("__noise__"); qgr.append("__noise__")
queries = np.stack(q).astype(np.float32)

# a tiny toy MLP classifier head (same dict shape as 44_classifier_head.py: {"model", "classes"}), so the
# `--clf-head` / namer='head' path is demo-testable. Small hidden layer keeps the file ~100 KB, not the real ~14 MB.
import joblib
from sklearn.neural_network import MLPClassifier

train_E, train_y = [], []
for i, (s, _) in enumerate(SPECIES):
    for _ in range(12):
        train_E.append(unit(sp_vecs[i] + 0.2 * rng.randn(D))); train_y.append(s)
clf = MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=0).fit(np.stack(train_E), train_y)
joblib.dump({"model": clf, "classes": list(clf.classes_)},
            os.path.join(HERE, "example_library_classifier_head.joblib"))

np.save(os.path.join(HERE, "example_library_reflib_protos.npy"), protos)
pidx.to_parquet(os.path.join(HERE, "example_library_reflib_index.parquet"), index=False)
np.save(os.path.join(HERE, "example_outgroup.npy"), outgroup)
np.save(os.path.join(HERE, "example_queries.npy"), queries)
pd.DataFrame({"species": qsp, "group": qgr}).to_csv(os.path.join(HERE, "example_labels.csv"), index=False)
print(f"  wrote synthetic example data to {HERE}/ : {len(protos)} prototypes, {len(queries)} query clips", flush=True)
