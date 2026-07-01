#!/usr/bin/env python3
"""
recognise.py — the deployable EarthChirp recogniser. ONE confidence-gated decision per 5-s clip:

  * non-insect rejection  -> the nearest prototype is a non-insect outgroup (urban / geophony), so the clip is
                             not forced onto an insect class;
  * named species         -> the clip is insect-like AND its best species-prototype cosine is at or above the gate;
  * morphospecies         -> the clip is insect-like but below the gate, so it is returned as an unnamed,
                             coarsely-placed acoustic unit (group, and genus where asked) rather than a guessed name.

This mirrors the evaluation scripts exactly (02_evaluation/58_outgroup_reject.py for rejection, 95_fewshot_recdisjoint.py
and 03_figures/64_unified_gate_fig.py for the gate). The library lives in two files produced by
01_build_library/52_build_global_reflib.py:
    <stem>_reflib_protos.npy     L2-normalised tiered prototypes (species / genus / group), one row each
    <stem>_reflib_index.parquet  columns: level in {species, genus, group}, name
Optional non-insect outgroup prototypes (urban + geophony), an (N, D) .npy, are produced by 58_outgroup_reject.py.

The gate is a cosine threshold on the species-match confidence. The paper's "confident ~20% of clips" is one
operating point on this gate: with ten local clips per species it names the most confident fifth of clips at ~71%
precision (peak 79%) and routes the rest to morphospecies. The right gate is deployment-specific, so calibrate it
with `calibrate_gate(...)` against a small labelled set rather than trusting the default.

USAGE:
    from earthchirp.recognise import EarthChirp
    ec = EarthChirp.load("<data>/global", outgroup="<data>/global_outgroup.npy", gate=0.62)
    print(ec.recognise(emb))                      # emb: a (1536,) Perch embedding
    ec.add_reference("gryllus campestris", local_embs)   # training-free few-shot adaptation
    # or from audio (needs the Perch model + tensorflow installed):
    print(ec.recognise(ec.embed_wav("clip.wav")))

CLI:
    python -m earthchirp.recognise --stem <data>/global --emb clip_emb.npy [--outgroup og.npy] [--gate 0.62]
"""
import argparse
import numpy as np
import pandas as pd


def _l2(M):
    M = np.asarray(M, dtype=np.float32)
    if M.ndim == 1:
        M = M[None, :]
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-9, None)


class EarthChirp:
    """A loaded EarthChirp reference library plus the confidence-gated decision rule."""

    def __init__(self, names, protos, levels, outgroup=None, gate=0.55, clf_head=None, namer=None):
        protos = _l2(protos)
        levels = np.asarray(levels)
        names = np.asarray(names)
        self.gate = float(gate)
        # optional MLP classifier head (44_classifier_head.py). The paper finds it does no better than the
        # training-free prototype, so 'prototype' is the default namer; 'head' uses the MLP for the species name.
        self._head = clf_head
        self.namer = namer or ("head" if clf_head is not None else "prototype")
        # split the tiered prototype block by rank so each decision queries the right tier
        self._sp_names = names[levels == "species"]
        self._sp = protos[levels == "species"]
        self._ge_names = names[levels == "genus"]
        self._ge = protos[levels == "genus"]
        self._gr_names = names[levels == "group"]
        self._gr = protos[levels == "group"]
        self._outgroup = _l2(outgroup) if outgroup is not None and len(outgroup) else None
        if not len(self._sp):
            raise ValueError("no species-level prototypes found in the reference library")

    # ---- construction -------------------------------------------------------
    @classmethod
    def load(cls, stem, outgroup=None, gate=0.55, clf_head=None, namer=None):
        """Load <stem>_reflib_protos.npy + <stem>_reflib_index.parquet (and optional outgroup .npy / classifier head).

        clf_head: path to a <stem>_classifier_head.joblib (44_classifier_head.py) or its loaded dict. When given,
        the namer defaults to 'head'; pass namer='prototype' to keep the training-free namer and load the head only
        for comparison.
        """
        protos = np.load(f"{stem}_reflib_protos.npy")
        idx = pd.read_parquet(f"{stem}_reflib_index.parquet")
        og = np.load(outgroup) if isinstance(outgroup, str) else outgroup
        head = None
        if clf_head is not None:
            import joblib
            h = joblib.load(clf_head) if isinstance(clf_head, str) else clf_head
            head = {"model": h["model"], "classes": np.asarray(h["classes"], dtype=object)}
        return cls(idx["name"].to_numpy(), protos, idx["level"].to_numpy(),
                   outgroup=og, gate=gate, clf_head=head, namer=namer)

    # ---- training-free few-shot adaptation ----------------------------------
    def add_reference(self, species, embs):
        """Average local clips for `species` into a prototype and append it (no gradient training).

        Matches the paper's few-shot recipe: a handful of local reference clips become an extra species prototype,
        sharpening recognition for the deployment fauna in seconds.
        """
        proto = _l2(np.asarray(embs).mean(0))
        self._sp = np.vstack([self._sp, proto])
        self._sp_names = np.append(self._sp_names, str(species))
        genus = str(species).split(" ")[0]
        self._ge = np.vstack([self._ge, proto])
        self._ge_names = np.append(self._ge_names, genus)
        return self

    # ---- naming back-ends ---------------------------------------------------
    def _name_scores(self, E, sp_cos):
        """Return (predicted species names, naming confidence) under the selected namer.

        'prototype' (default): nearest species-prototype cosine. 'head': the MLP head's argmax and max-softmax.
        """
        if self.namer == "head" and self._head is not None:
            P = self._head["model"].predict_proba(E)
            best = P.argmax(1)
            return self._head["classes"][best], P.max(1)
        best = sp_cos.argmax(1)
        return self._sp_names[best], sp_cos[np.arange(len(E)), best]

    # ---- the decision -------------------------------------------------------
    def recognise(self, emb):
        """Return one decision for a single (D,) embedding."""
        return self.recognise_batch(_l2(emb))[0]

    def recognise_batch(self, embs):
        """Return a list of decisions, one per row of `embs` (an (N, D) array)."""
        E = _l2(embs)
        sp_cos = E @ self._sp.T                          # (N, n_species)
        # the species NAME comes from the selected namer; rejection and coarse placement stay prototype-based
        name_pred, name_conf = self._name_scores(E, sp_cos)
        # nearest insect cosine drives the non-insect rejection, exactly as in 58_outgroup_reject.py
        insect_cos = np.max([sp_cos.max(1),
                             (E @ self._ge.T).max(1) if len(self._ge) else sp_cos.max(1),
                             (E @ self._gr.T).max(1) if len(self._gr) else sp_cos.max(1)], axis=0)
        og_cos = (E @ self._outgroup.T).max(1) if self._outgroup is not None else np.full(len(E), -np.inf)
        gr_best = (E @ self._gr.T).argmax(1) if len(self._gr) else None
        ge_best = (E @ self._ge.T).argmax(1) if len(self._ge) else None

        out = []
        for i in range(len(E)):
            group = self._gr_names[gr_best[i]] if gr_best is not None else None
            genus = self._ge_names[ge_best[i]] if ge_best is not None else None
            if og_cos[i] >= insect_cos[i]:
                out.append({"decision": "non-insect", "species": None, "genus": None,
                            "group": None, "confidence": float(insect_cos[i])})
            elif name_conf[i] >= self.gate:
                out.append({"decision": "species", "species": str(name_pred[i]),
                            "genus": genus, "group": group, "confidence": float(name_conf[i])})
            else:
                # below the gate: an unnamed morphospecies, placed only as coarsely as is reliable
                out.append({"decision": "morphospecies", "species": None, "genus": genus,
                            "group": group, "confidence": float(name_conf[i])})
        return out

    # ---- gate calibration ---------------------------------------------------
    def calibrate_gate(self, embs, target_coverage=0.20, set_gate=True):
        """Pick the gate so that ~`target_coverage` of clips clear it (the paper's confident-fraction operating point).

        Returns the cosine threshold. Pass a representative set of deployment-like embeddings (after any few-shot
        adaptation). With target_coverage=0.20 this reproduces the "name the most confident ~20%" operating point.
        """
        E = _l2(embs)
        _, conf = self._name_scores(E, E @ self._sp.T)
        thr = float(np.quantile(conf, 1.0 - target_coverage))
        if set_gate:
            self.gate = thr
        return thr

    # ---- optional audio front-end (needs the Perch model + tensorflow) ------
    def embed_wav(self, path):
        """Embed a wav with frozen Perch 2.0. Imported lazily so the recogniser works on precomputed embeddings
        without tensorflow installed."""
        from earthchirp.perch import embed_file   # provided by the library-build code; optional at inference
        return embed_file(path)


def _main():
    ap = argparse.ArgumentParser(description="EarthChirp confidence-gated recogniser")
    ap.add_argument("--stem", required=True, help="reference-library stem (expects <stem>_reflib_protos.npy + _index.parquet)")
    ap.add_argument("--emb", required=True, help=".npy of one (D,) or many (N, D) Perch embeddings to recognise")
    ap.add_argument("--outgroup", default=None, help="optional (N, D) .npy of non-insect outgroup prototypes")
    ap.add_argument("--gate", type=float, default=0.55, help="cosine gate on species-match confidence")
    a = ap.parse_args()
    ec = EarthChirp.load(a.stem, outgroup=a.outgroup, gate=a.gate)
    embs = np.load(a.emb)
    for i, r in enumerate(ec.recognise_batch(embs if embs.ndim == 2 else embs[None, :])):
        if r["decision"] == "species":
            print(f"  [{i}] SPECIES        {r['species']}  (conf {r['confidence']:.3f})", flush=True)
        elif r["decision"] == "morphospecies":
            print(f"  [{i}] MORPHOSPECIES  group={r['group']} genus~{r['genus']}  (conf {r['confidence']:.3f}, below gate {ec.gate:.3f})", flush=True)
        else:
            print(f"  [{i}] NON-INSECT     (rejected, insect cos {r['confidence']:.3f})", flush=True)


if __name__ == "__main__":
    _main()
