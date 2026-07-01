#!/usr/bin/env python3
"""
10_review_ui_audio.py — AUDIO-only click-through review for the A2O spot-check (08_spotcheck.py output).

The audio counterpart to 09_review_ui.py (which is visual/spectrogram-only). Here you judge purely by EAR,
blind to the spectrogram: it auto-plays the A2O detection clip, you can replay it or play a real InsectSet459
reference clip for the species to compare, then score match/no-match. Writes to a SEPARATE review_audio.csv
(column match_1_or_0) so the visual and audio reviews stay independent and can be cross-tabulated for
inter-modality agreement. Opens on the first UNLABELED row so you can resume. Prints precision(top-20) +
empirical threshold at the end.

KEYS:  space = replay DETECTION  |  r = play REFERENCE  |  1/→ = MATCH  |  0/← = NO MATCH  |  u = back  |  q = quit
USAGE: python3 10_review_ui_audio.py --dir ~/Desktop/bioacoustics_data/spotcheck/Aleeta_curvicosta
DEPS:  macOS `afplay` (built in).
"""
import argparse, os, glob, subprocess, sys
import pandas as pd
import tkinter as tk

C_BG, C_MATCH, C_NO = "#1e1e1e", "#2e7d32", "#c62828"
INSECT459 = os.path.expanduser("~/Desktop/bioacoustics_data/datasets/insectset459")


def flac_for(d, idx, rid):
    hit = glob.glob(f"{d}/{idx:02d}_rec{rid}_act*.flac")
    return hit[0] if hit else None


def ref_wav(species):
    """First raw InsectSet459 clip for the species (Train or Validation) = the audio reference."""
    for sub in ("Train", "Validation"):
        hit = sorted(glob.glob(f"{INSECT459}/{sub}/{species}_*.wav"))
        if hit: return hit[0]
    return None


class AudioReviewer:
    def __init__(self, root, d, df, csv):
        self.root, self.d, self.df, self.csv = root, d, df, csv
        self.proc = None
        self.ref = ref_wav(str(df.iloc[0].species)) if len(df) else None
        blank = df.index[df.match_1_or_0.astype(str).str.strip() == ""]
        self.i = int(blank[0]) if len(blank) else 0

        root.title(f"AUDIO review: {os.path.basename(d)}"); root.configure(bg=C_BG)
        root.geometry("640x340")
        self.header = tk.Label(root, font=("Helvetica", 16, "bold"), fg="white", bg=C_BG, wraplength=600)
        self.header.pack(pady=(22, 6))
        self.status = tk.Label(root, font=("Helvetica", 13), fg="#aaa", bg=C_BG); self.status.pack(pady=4)

        play = tk.Frame(root, bg=C_BG); play.pack(pady=8)
        mk = lambda parent, col, t, c, cmd: (lambda b: (b.grid(row=0, column=col, padx=6),
                                                        b.bind("<Button-1>", lambda e: cmd()), b)[-1])(
            tk.Label(parent, text=t, font=("Helvetica", 14, "bold"), width=18, height=2,
                     bg=c, fg="white", cursor="pointinghand"))
        mk(play, 0, "▶ DETECTION (space)", "#1565c0", self.play_det)
        mk(play, 1, "♪ REFERENCE (r)", "#6a1b9a", self.play_ref)

        bar = tk.Frame(root, bg=C_BG); bar.pack(pady=14)
        mk(bar, 0, "✓ MATCH (1/→)", C_MATCH, lambda: self.mark(1))
        mk(bar, 1, "✗ NO (0/←)", C_NO, lambda: self.mark(0))
        mk(bar, 2, "↶ BACK (u)", "#555", self.back)

        for k in ("1", "Right"): root.bind(k, lambda e: self.mark(1))
        for k in ("0", "Left"): root.bind(k, lambda e: self.mark(0))
        root.bind("<space>", lambda e: self.play_det()); root.bind("r", lambda e: self.play_ref())
        root.bind("u", lambda e: self.back()); root.bind("q", lambda e: self.finish())
        self.show(autoplay=True)

    def _play(self, path, tag, color):
        if not path: return
        if self.proc and self.proc.poll() is None: self.proc.terminate()
        self.proc = subprocess.Popen(["afplay", path])
        self.status.config(text=tag, fg=color)

    def play_det(self):
        row = self.df.iloc[self.i]
        self._play(flac_for(self.d, int(row["idx"]), int(row.rec_id)),
                   f"▶ playing A2O DETECTION  rec {int(row.rec_id)}", "#42a5f5")

    def play_ref(self):
        self._play(self.ref, f"♪ playing REFERENCE  ({os.path.basename(self.ref) if self.ref else 'none'})",
                   "#ce93d8")

    def show(self, autoplay=False):
        if self.i >= len(self.df): return self.finish()
        row = self.df.iloc[self.i]
        done = (self.df.match_1_or_0.astype(str).str.strip() != "").sum()
        cur = str(row.match_1_or_0).strip()
        tag = {"1": "● already: MATCH", "0": "● already: NO MATCH"}.get(cur, "unlabeled — listen, then score")
        self.header.config(text=f"[{self.i + 1}/{len(self.df)}]   {row.species}\n"
                                f"act={row.activity}   {row.year_month}  site {row.site}  rec {int(row.rec_id)}")
        self.status.config(text=f"{tag}        ({done} labeled)   space=detection  r=reference", fg="#aaa")
        if autoplay: self.play_det()

    def mark(self, v):
        self.df.iat[self.i, self.df.columns.get_loc("match_1_or_0")] = v
        self.df.to_csv(self.csv, index=False)
        self.i += 1; self.show(autoplay=True)

    def back(self):
        if self.i > 0: self.i -= 1
        self.show(autoplay=True)

    def finish(self):
        self.df.to_csv(self.csv, index=False)
        m = pd.to_numeric(self.df.match_1_or_0, errors="coerce")
        top = self.df.assign(m=m).sort_values("activity", ascending=False).head(20)
        prec = top.m.mean()
        matched = self.df.assign(m=m)[lambda x: x.m == 1]
        thr = matched.activity.min() if len(matched) else float("nan")
        print(f"\n  AUDIO {os.path.basename(self.d)}: labeled {int(m.notna().sum())}/{len(self.df)}")
        print(f"  precision (top-20) = {prec:.3f}" if pd.notna(prec) else "  precision: n/a")
        print(f"  lowest matched activity (empirical threshold) = {thr:.3f}")
        self.header.config(text=f"DONE (audio)\nprecision(top20)={prec:.2f}  threshold≈{thr:.3f}")
        self.status.config(text="saved to review_audio.csv — close the window.", fg="white")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="spotcheck/<species> folder with review.csv + .flac")
    args = ap.parse_args()
    d = os.path.expanduser(args.dir)
    src, csv = f"{d}/review.csv", f"{d}/review_audio.csv"
    if not os.path.exists(src): sys.exit(f"no review.csv in {d}")
    if os.path.exists(csv):
        df = pd.read_csv(csv)                       # resume the audio pass
    else:
        df = pd.read_csv(src).copy(); df["match_1_or_0"] = ""   # fresh audio pass, separate file
    df = df.sort_values("idx").reset_index(drop=True)
    df["match_1_or_0"] = df["match_1_or_0"].fillna("").astype(str).replace("nan", "")
    root = tk.Tk(); AudioReviewer(root, d, df, csv); root.mainloop()


if __name__ == "__main__":
    main()
