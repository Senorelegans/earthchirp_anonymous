# EarthChirp

**A global reference library for insect acoustic recognition and discovery across the audible and ultrasonic spectrum.**

EarthChirp turns a frozen bioacoustic foundation model (Perch 2.0) into a deployable recognizer for singing
insects (Orthoptera and Cicadidae). It pairs a **2,012-species reference library** with a single
confidence-gated recognizer: a clip gets a **named species** where the match is strong, a phylogenetically-placed
**morphospecies** where it is not, and a **non-insect rejection** where it is noise. No training, no GPU at
inference, ~29 MB of releasable prototypes + classifier head usable with the public Perch model.

This repository contains the **code and figures** for the EarthChirp paper. Reference **audio is not
redistributed**; only derived embeddings/prototypes and source attributions are released.

## What EarthChirp does (and doesn't): honest summary

| Capability | Result | Generalises zero-shot? |
|---|---|---|
| Detect insects vs. vertebrate biophony | AUROC **0.95** | yes |
| Reject anthropogenic mechanical noise | AUROC 0.74 → **0.93** (training-free outgroup) | yes |
| Morphospecies discovery (independent data, recording-disjoint) | NMI **0.77** (chance-corrected AMI 0.37, ARI 0.20) | yes |
| Fine species **naming**, zero-shot cross-region | ~26% (open-set) | **no** (domain shift) |
| Fine naming with few local clips | → **58%** @ 10 clips/species (recording-disjoint) | n/a (adapts) |
| Unified gate: precision of confident names | weak (zero-shot) → **~71%** on the confident ~20% (peak 79%, few-shot) | n/a |
| Ultrasonic insects via **time-expansion** | 84% → **98%** (recording-disjoint) | yes |
| Cross-taxon transfer to **bats** (open-set) | reject non-bat AUROC **0.99**, places genus κ 0.50 | yes (generality demo) |

The honest one-liner: **a strong insect detector, coarse classifier and morphospecies-discovery tool that is
noise-robust and few-shot-adaptable, rather than a precise zero-shot cross-region species namer.** The model's
16 kHz frequency ceiling is not a hard limit: **time-expansion** folds ultrasonic energy into the band, recovering
purely-ultrasonic insects and carrying the same frozen pipeline, unchanged, to an unrelated ultrasonic taxon
(bats) where it rejects, discovers and provisionally places species the library has never seen.

## Repository layout

```
earthchirp/            the deployable recogniser (the unit behind the paper's claims)
  perch.py             frozen Perch 2.0 audio front-end (wav -> 1536-d embedding, + time-expansion)
  recognise.py         the confidence-gated decision: named species / morphospecies / non-insect rejection
  report.py            decisions -> tables (CSV) + plots (PNG)
  run.py               THE end-to-end entry point (embeddings or recordings -> tables + plots)
  examples/            tiny synthetic example data + make_example_data.py (so `--demo` runs with no downloads)
scripts/
  00_build_paper.py    provenance driver: runs the live scripts in order, captures all numbers to RESULTS_LOG.txt
  01_build_library/    harvest reference audio -> embed -> tiered prototypes + classifier head
  02_evaluation/       the test suite (ECOSoundSet, ESC-50, BirdWeather, few-shot, gate, outgroup, rigor/CIs)
  03_figures/          figure-generating scripts (render the paper figures, Fig 1-6)
  04_ultrasonic_bats/  time-expansion ultrasonic recognition + cross-taxon bat open-set (§3.6)
requirements.txt
```

## Run the recogniser

The `earthchirp/` package is the deployable unit: give it recordings or precomputed embeddings, get back the
confidence-gated decisions (**named species** where the match is strong, **morphospecies** where it is not,
**non-insect rejection** for noise) as tables and plots. One entry point, `python -m earthchirp.run`.

```bash
pip install -r requirements.txt

# 0. Smoke test on bundled SYNTHETIC example data (no downloads, no model):
python -m earthchirp.run --demo --calibrate 0.20 --out results_demo/
#   -> results_demo/recognitions.csv, summary.csv, accuracy.csv, decision_breakdown.png, confidence_hist.png

# 1. Recognise your own RECORDINGS (embeds them with frozen Perch; needs tensorflow + perch_hoplite):
python -m earthchirp.run --library <data>/global --outgroup <data>/global_outgroup.npy \
    --recordings my_wavs/ --calibrate 0.20 --out results/

# 2. Recognise precomputed EMBEDDINGS (N x 1536 .npy; no tensorflow needed):
python -m earthchirp.run --library <data>/global --emb clips.npy --gate 0.62 --out results/

# 3. Training-free few-shot adaptation for your local fauna (a few clips per species, averaged into prototypes):
python -m earthchirp.run --library <data>/global --reference ref_clips/ --recordings my_wavs/ --out results/
#   ref_clips/ holds one subfolder per species (e.g. ref_clips/gryllus_campestris/*.wav)

# 4. Ultrasonic / bat audio: fold the ultrasonic band in with time-expansion (factor = native_rate / 32 kHz):
python -m earthchirp.run --library <data>/global --recordings bat_wavs/ --te_factor 8 --out results_bats/

# 5. Name with the MLP classifier head instead of the training-free prototype (the paper finds it no better):
python -m earthchirp.run --library <data>/global --clf-head <data>/global_clf_classifier_head.joblib \
    --emb clips.npy --out results/        # --namer head is implied; rejection + coarse placement stay prototype-based
```

As a library:

```python
from earthchirp import EarthChirp
ec = EarthChirp.load("<data>/global", outgroup="<data>/global_outgroup.npy")
ec.calibrate_gate(my_embeddings, target_coverage=0.20)   # name the most confident ~20%
ec.add_reference("gryllus campestris", local_clip_embeddings)   # optional few-shot
for d in ec.recognise_batch(my_embeddings):
    print(d)   # {'decision': 'species'|'morphospecies'|'non-insect', 'species':..., 'group':..., 'confidence':...}
```

The reference library (`<data>/global_reflib_protos.npy` + `_index.parquet`) and the optional outgroup prototypes
come from the build/eval scripts below (`52_build_global_reflib.py`, `58_outgroup_reject.py`). The `--gate` is a
cosine threshold on naming confidence; `--calibrate 0.20` sets it to name the most confident ~20% of clips, the
operating point reported in the paper (~71% precision there, peak 79%, with ten local clips per species).

## Reproduce

```bash
pip install -r requirements.txt        # tensorflow[and-cuda]==2.21.0 if embedding the library on GPU

# 1. Build the library (network-bound harvest, then embed). GPU optional, only speeds embedding.
python scripts/01_build_library/41_pull_insect_library.py --out <data>/lib --harvest_only
python scripts/01_build_library/41_pull_insect_library.py --out <data>/lib --from_urls --model perch_v2
python scripts/01_build_library/48_pull_xenocanto.py ...   # + 53 InsectSingers, 45 SINA
python scripts/01_build_library/52_build_global_reflib.py --data <data> --out <data>/global
python scripts/01_build_library/44_classifier_head.py --stem <data>/global --out <data>/global_clf

# 2. Evaluate (each script prints its headline numbers)
python scripts/02_evaluation/55_ecosoundset_benchmark.py   ...   # ID accuracy
python scripts/02_evaluation/56_esc50_specificity.py       ...   # specificity
python scripts/02_evaluation/58_outgroup_reject.py         ...   # noise-reject (0.74 -> 0.93)
python scripts/02_evaluation/60_fewshot_adaptation.py      ...   # few-shot recovery curve
python scripts/02_evaluation/87_ecoss_operating_point.py   ...   # morphospecies cluster sweep (0.40 cutoff)
python scripts/02_evaluation/90_rigor_v2.py                ...   # recording-level CIs + balanced acc / kappa
python scripts/02_evaluation/54_birdweather_benchmark_score.py ... # BirdNET comparison

# 3. Ultrasonic + cross-taxon (§3.6)
python scripts/04_ultrasonic_bats/77_ultrasonic_timeexpand.py ...  # time-expansion on ultrasonic katydids
python scripts/04_ultrasonic_bats/82_bat_openset_full.py      ...  # bat open-set (NABat + MORCEGOTECA)

# 4. Figures
python scripts/03_figures/70_fig_library.py   # etc. -> figures/

# Or regenerate everything from cached embeddings and capture the numbers:
python scripts/00_build_paper.py              # -> RESULTS_LOG.txt
```

## Data sources & attribution

Reference recordings: **GBIF** (Orthoptera + Cicadidae sound media; iNaturalist + others), **Xeno-canto**,
**SINA** (Singing Insects of North America), **InsectSingers**. Evaluation: **ECOSoundSet** (Zenodo 15043892),
**ESC-50**, **BirdWeather**; ultrasonic/cross-taxon: **Barro Colorado Island** katydids, **NABat** and
**MORCEGOTECA** bats. Frozen embedder: **Perch 2.0** (public). We release derived embeddings/prototypes
and per-recording source URLs for attribution only; we do not redistribute third-party audio.

## Citation

[Author(s) withheld for peer review] (2026). *EarthChirp: a global reference library for insect acoustic recognition and discovery across the audible and ultrasonic spectrum.* (preprint).

## License

Code: MIT (see LICENSE). Released prototypes/embeddings: CC-BY; subject to upstream source licenses for
attribution. No third-party audio is redistributed.
