#!/usr/bin/env python3
"""
94_bat_genus_count.py — report the bat genus candidate-set size for §3.3/§3.6 (reviewer round-3: the insect genus
placement states its 619-genus denominator, the bat side did not). Replicates 91/82's split (NABat known set =
species not in the held-out novel third, species[::3]) and counts the distinct genera among the known species, i.e.
the candidate set the novel clips are placed into. Reuses 82's cache + the NABat species-code table.
USAGE: python3 94_bat_genus_count.py
"""
import csv, numpy as np

BATS = "./data/datasets/bats"
z = np.load(f"{BATS}/bat_openset_full_cache.npz", allow_pickle=True)
code, corpus = z["code"], z["corpus"]
tx = {r["4 Letter Code"].strip(): r["Genus"].strip() for r in csv.DictReader(open(f"{BATS}/NABat_Species_Codes.csv"))}

spb = sorted(set(code[(corpus == "nabat") & (code != "NOISE")]))
novel = set(spb[::3]); known = sorted(set(spb) - novel)
known_genera = sorted({tx.get(c, "?") for c in known})
print(f"  NABat: {len(spb)} species | known {len(known)} | novel {len(novel)}", flush=True)
print(f"  bat genus candidate set (known genera): {len(known_genera)}", flush=True)
print(f"  genera: {', '.join(known_genera)}", flush=True)
