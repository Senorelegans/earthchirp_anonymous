#!/usr/bin/env python3
"""
00_build_paper.py — provenance driver for Paper 1 / EarthChirp. This is the source of truth for which scripts
are LIVE: every script that produces a figure or a cited number is listed here, in order. Running it regenerates
all figures and reprints every headline number into RESULTS_LOG.txt (stamped with the manuscript git commit), so
you can diff the log against the numbers in earthchirp.md and catch any drift between code and paper. Any .py in
paper1/ NOT listed here is, by definition, not part of the live pipeline.

Two stages:
  PREREQ  — harvest + embedding scripts that build the caches on ~/Desktop/bioacoustics_data (slow; need the Perch
            model and network). Skipped by default; run with --full to rebuild from scratch.
  REPRODUCE — figure + stat scripts that read those caches (fast, CPU-only). Run by default.

USAGE:
  python3 00_build_paper.py          # reproduce figures + numbers from existing caches -> RESULTS_LOG.txt
  python3 00_build_paper.py --full   # also run the harvest/embedding prerequisites first
"""
import subprocess, sys, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
MANU = os.path.join(HERE, "..", "manuscript", "earthchirp")
LOG = os.path.join(HERE, "RESULTS_LOG.txt")
FULL = "--full" in sys.argv

# (script, what it produces in the paper). Order = dependency order.
PREREQ = [
    ("41_pull_insect_library.py", "GBIF library embeddings"),
    ("48_pull_xenocanto.py", "Xeno-canto delta urls"),
    ("45_prep_extra_sources.py", "SINA url list"),
    ("53_pull_insectsingers.py", "InsectSingers urls"),
    ("52_build_global_reflib.py", "global 2,012-sp reference library + prototypes"),
    ("42_birdweather_pull.py", "BirdWeather detections"),
    ("43_birdweather_benchmark_pull.py", "BirdWeather benchmark clips"),
    ("80_pull_bat_data.py", "NABat + MORCEGOTECA bat audio"),
    ("60_fewshot_adaptation.py", "fewshot_emb.npy cache (ECOSoundSet)"),
    ("58_outgroup_reject.py", "ESC-50 embedding cache + outgroup"),
    ("56_esc50_specificity.py", "ESC-50 specificity cache"),
    ("55_ecosoundset_benchmark.py", "ECOSoundSet closed-set scored cache"),
    ("82_bat_openset_full.py", "bat_openset_full_cache.npz"),
    ("77_ultrasonic_timeexpand.py", "neotropical katydid TE cache"),
    ("78_ultrasonic_fusion_species.py", "te78_cache.npz (bci katydid)"),
]

REPRODUCE = [
    # stats (print the cited numbers)
    ("57_ecoss_clfhead_test.py", "§3.4 classifier-head accuracy (~25%)"),
    ("65_augmentation_test.py", "§3.4 augmentation null"),
    ("54_birdweather_benchmark_score.py", "§3.5 BirdWeather recall/recovered/FP"),
    ("74_guerrero_comparison.py", "§3.3 Guerrero NMI 0.80 vs 0.75"),
    ("75_fusion_test.py", "§3.3 fusion-adds-nothing"),
    ("76_fusion_ultrasonic_subset.py", "§3.3 fusion null on ultrasonic"),
    ("79_rescore_concat.py", "§3.6 single-pass-suffices"),
    ("87_ecoss_operating_point.py", "§3.3 operating-point sweep (0.40 cutoff)"),
    ("88_openset_fulllib.py", "§3.4 open-set naming (~26%)"),
    ("90_rigor_v2.py", "§3.2/§3.3/§3.6 recording-level CIs + balanced acc/kappa"),
    ("91_fewshot_seeds.py", "§3.4 few-shot 5-seed + genus kappa"),
    ("92_cluster_ci.py", "§3.3 clustering CIs (jackknife)"),
    # figures (regenerate the PNGs)
    ("70_fig_library.py", "Fig 1"),
    ("59_fig_urban_outgroup.py", "Fig 2 (writes figs/, copy to manuscript)"),
    ("66_fig_morphospecies.py", "Fig 3 + Fig S1"),
    ("61_fig_fewshot.py", "Fig 4a (writes figs/, copy to manuscript)"),
    ("64_unified_gate_fig.py", "Fig 4b (writes figs/, copy to manuscript)"),
    ("67_fig_birdnet.py", "Fig 5"),
    ("83_fig_ultrasonic_bats.py", "Fig 6"),
    ("93_bat_cluster_ci.py", "Supp S2 bat clustering CIs (recording-level jackknife)"),
]


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", MANU, "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def find_script(name):
    """Scripts live in the 01-04 subfolders; locate by basename."""
    import glob
    hits = glob.glob(os.path.join(HERE, "**", name), recursive=True)
    return hits[0] if hits else None


def run(stage, items, fh):
    ok = fail = 0
    for script, produces in items:
        path = find_script(script)
        fh.write(f"\n{'='*90}\n[{stage}] {script}  ->  {produces}\n{'-'*90}\n"); fh.flush()
        print(f"[{stage}] {script} ...", flush=True)
        if not path:
            fh.write(f"  SKIP: {script} not found under scripts/\n"); fail += 1; continue
        try:
            r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=3600)
            fh.write(r.stdout)
            if r.returncode != 0:
                fh.write(f"\n  *** FAILED (exit {r.returncode}) ***\n{r.stderr[-1500:]}\n"); fail += 1
            else:
                ok += 1
        except subprocess.TimeoutExpired:
            fh.write("  *** TIMEOUT (>3600s) ***\n"); fail += 1
        fh.flush()
    return ok, fail


def main():
    with open(LOG, "w") as fh:
        fh.write(f"EarthChirp / Paper 1 build log\nmanuscript commit: {git_commit()}\n"
                 f"mode: {'FULL (prereq + reproduce)' if FULL else 'REPRODUCE (from caches)'}\n")
        ok = fail = 0
        if FULL:
            a, b = run("PREREQ", PREREQ, fh); ok += a; fail += b
        else:
            fh.write(f"\n(PREREQ harvest/embedding stage skipped; run with --full to rebuild caches)\n")
        a, b = run("REPRODUCE", REPRODUCE, fh); ok += a; fail += b
        fh.write(f"\n{'='*90}\nSUMMARY: {ok} ok, {fail} failed\n")
    print(f"\nwrote {LOG}  ({ok} ok, {fail} failed)", flush=True)


if __name__ == "__main__":
    main()
