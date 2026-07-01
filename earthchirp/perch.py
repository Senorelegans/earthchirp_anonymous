#!/usr/bin/env python3
"""
perch.py — the frozen Perch 2.0 audio front-end. Turns a wav into the 1536-d embedding the recogniser consumes,
using the SAME loading and model call as the library-build scripts (01_build_library/41_pull_insect_library.py):
loudest 5-s window at 32 kHz, perch_hoplite zoo model, first 1536 dims.

This is the only part of EarthChirp that needs tensorflow + perch_hoplite. It is imported lazily by the recogniser
and the runner, so working from precomputed embeddings needs neither. Time-expansion (for ultrasonic / bat audio)
is supported by `te_factor`, matching 04_ultrasonic_bats/77_ultrasonic_timeexpand.py: native-rate audio is read as
if it were 32 kHz, folding the ultrasonic band into the model's input range.

SOURCE of the recipe: Perch 2.0 [@perch2025], loaded via perch_hoplite (github.com/google-research/perch-hoplite).

USAGE:
    from earthchirp.perch import PerchEmbedder
    emb = PerchEmbedder().embed_file("clip.wav")               # (1536,)
    embs = PerchEmbedder().embed_files(["a.wav", "b.wav"])     # (2, 1536)
    bat = PerchEmbedder().embed_file("bat.wav", te_factor=8)   # 256 kHz read as 32 kHz
"""
import numpy as np

SR, WIN = 32000, 5 * 32000   # 5 s at 32 kHz, the Perch input window


def load5s(path, te_factor=1):
    """Loudest 5-s window as a (WIN,) float32 array. With te_factor>1 the file is treated as if recorded at
    32 kHz (time-expansion), folding ultrasonic energy into the band; no resampling is applied in that case."""
    import soundfile as sf
    w, sr = sf.read(path, dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(1)
    if te_factor == 1 and sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    if len(w) > WIN:                                          # loudest 5 s window (same rule as the build scripts)
        hop = WIN // 2
        starts = range(0, len(w) - WIN + 1, hop)
        s = max(starts, key=lambda a: float(np.abs(w[a:a + WIN]).mean()))
        w = w[s:s + WIN]
    return np.pad(w, (0, max(0, WIN - len(w))))[:WIN].astype(np.float32)


class PerchEmbedder:
    """Lazily-loaded frozen Perch 2.0 embedder. `model_name` is 'perch_v2_cpu' (Mac) or 'perch_v2' (GPU box)."""

    def __init__(self, model_name="perch_v2_cpu"):
        self.model_name = model_name
        self._model = None

    def _ensure(self):
        if self._model is None:
            from perch_hoplite.zoo import model_configs
            self._model = model_configs.load_model_by_name(self.model_name)
        return self._model

    def embed_windows(self, windows):
        """Embed a list/array of (WIN,) windows -> (N, 1536)."""
        model = self._ensure()
        E = model.batch_embed(np.stack(windows))
        E = np.asarray(E.embeddings if hasattr(E, "embeddings") else E)
        return E.reshape(len(windows), -1)[:, :1536].astype(np.float32)

    def embed_file(self, path, te_factor=1):
        return self.embed_windows([load5s(path, te_factor)])[0]

    def embed_files(self, paths, te_factor=1, batch=64, verbose=True):
        out = []
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            out.append(self.embed_windows([load5s(p, te_factor) for p in chunk]))
            if verbose:
                print(f"  embedded {min(i + batch, len(paths))}/{len(paths)} recordings", flush=True)
        return np.vstack(out)


def embed_file(path, te_factor=1, model_name="perch_v2_cpu"):
    """Convenience one-shot used by EarthChirp.embed_wav."""
    return PerchEmbedder(model_name).embed_file(path, te_factor)
