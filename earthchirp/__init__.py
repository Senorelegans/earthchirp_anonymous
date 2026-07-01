"""EarthChirp: a deployable, training-free recogniser for singing insects built on frozen Perch 2.0.

Quick start (precomputed embeddings, no tensorflow needed):
    from earthchirp import EarthChirp
    ec = EarthChirp.load("<data>/global", outgroup="<data>/global_outgroup.npy", gate=0.62)
    decisions = ec.recognise_batch(embeddings)        # embeddings: (N, 1536)

End to end from recordings or embeddings, with plots + tables written out:
    python -m earthchirp.run --library <data>/global --recordings <wav_dir> --out results/
    python -m earthchirp.run --emb clips.npy --out results/        # uses the bundled example library if --library omitted

A runnable synthetic demo (no downloads):
    python -m earthchirp.run --demo --out results/
"""
from earthchirp.recognise import EarthChirp

__all__ = ["EarthChirp"]
__version__ = "0.1.0"
