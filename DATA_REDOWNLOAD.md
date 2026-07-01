# Re-downloading the raw audio (cleared 2026-06; embedding caches kept)

Raw audio + download archives were cleared from `~/Desktop/bioacoustics_data/` to save ~127 GB. All derived
**embedding caches** (`*.npz` / `*.npy` / `*.parquet`), the **global reference library** (`insect_global/`), the
Raven annotation tables, and `datasets/insectset459/` were KEPT, so all Paper-1 figures still rebuild from cache
and the Paper-2 spot-check still works. Raw audio is only needed to *rebuild* a cache (re-embed) or re-run an eval
from scratch. To refetch:

| Cleared | Size | How to re-download |
|---------|------|--------------------|
| `datasets/bats/zips/` + `extracted/` | 67G | `python earthchirp_repo/scripts/04_ultrasonic_bats/80_pull_bat_data.py` (NABat / MORCEGOTECA; sources in its docstring) |
| `ecosoundset/_dl/` + `ecosoundset/*.wav` | 30G | ECOSoundSet on Zenodo (see `02_evaluation` ECOSoundSet loader docstring); recording_metadata.csv + annotated_audio_segments.csv kept |
| `datasets/bci_katydid/*.wav` | 4.5G | BCI Panama katydid soundscape (ter Hofstede / Symes); source in `04_ultrasonic_bats/77_ultrasonic_timeexpand.py` docstring |
| `datasets/neotropical_katydids/*.wav` | 2.9G | same BCI source; Raven FINAL_v5 selection tables were KEPT |
| `esc50/*.wav` | 0.8G | ESC-50: https://github.com/karolpiczak/ESC-50 |

The reference-library prototypes themselves (the only thing Paper 2's detector needs) are also archived on
Zenodo (DOI 10.5281/zenodo.20696319), independent of the raw audio above.
