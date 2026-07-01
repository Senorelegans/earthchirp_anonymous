#!/usr/bin/env python3
"""
09_review_ui.py — VISUAL (spectrogram-only) click-through review for the A2O spot-check (08_spotcheck.py).

Blind spectrogram match-to-reference: shows each [reference | A2O detection] pair, you score match/no-match
purely from the image (no audio confound; audio review is the separate 10_review_ui_audio.py). Autosaves
match_1_or_0 into review.csv after every click; opens on the first UNLABELED row so you can resume. At the
end it prints precision over the top-20 and the activity where matches stop (= empirical threshold).

KEYS:  1 / → = MATCH (1)   |   0 / ← = NO MATCH (0)   |   u = undo/back   |   q = quit
USAGE: python3 09_review_ui.py --dir ~/Desktop/bioacoustics_data/spotcheck/Aleeta_curvicosta
DEPS:  pillow (pip install pillow).
"""
import argparse, os, glob, sys
import pandas as pd
import tkinter as tk
from PIL import Image, ImageTk

C_BG, C_MATCH, C_NO, C_DIM = "#1e1e1e", "#2e7d32", "#c62828", "#888"


def png_for(d, idx, rid):
    hit = glob.glob(f"{d}/{idx:02d}_rec{rid}.png")
    return hit[0] if hit else None


class Reviewer:
    def __init__(self, root, d, df, csv):
        self.root, self.d, self.df, self.csv = root, d, df, csv
        # start on first unlabeled row (blank match), else row 0
        blank = df.index[df.match_1_or_0.astype(str).str.strip() == ""]
        self.i = int(blank[0]) if len(blank) else 0

        root.title(f"Spot-check: {os.path.basename(d)}")
        root.configure(bg=C_BG)
        self.header = tk.Label(root, font=("Helvetica", 15, "bold"), fg="white", bg=C_BG)
        self.header.pack(pady=(10, 4))
        self.canvas = tk.Label(root, bg=C_BG); self.canvas.pack(padx=10)
        self.status = tk.Label(root, font=("Helvetica", 12), fg=C_DIM, bg=C_BG); self.status.pack(pady=4)

        bar = tk.Frame(root, bg=C_BG); bar.pack(pady=10)

        def mk(col, t, c, cmd):
            # macOS native tk.Button ignores bg -> use a colored Label as the button
            b = tk.Label(bar, text=t, font=("Helvetica", 15, "bold"), width=15, height=2,
                         bg=c, fg="white", cursor="pointinghand")
            b.grid(row=0, column=col, padx=6)
            b.bind("<Button-1>", lambda e: cmd())
            return b

        mk(0, "✓ MATCH (1/→)", C_MATCH, lambda: self.mark(1))
        mk(1, "✗ NO (0/←)", C_NO, lambda: self.mark(0))
        mk(2, "↶ BACK (u)", "#555", self.back)

        for k in ("1", "Right"): root.bind(k, lambda e: self.mark(1))
        for k in ("0", "Left"): root.bind(k, lambda e: self.mark(0))
        root.bind("u", lambda e: self.back()); root.bind("q", lambda e: self.finish())
        self.show()

    def show(self):
        if self.i >= len(self.df):
            return self.finish()
        row = self.df.iloc[self.i]
        idx, rid = int(row["idx"]), int(row.rec_id)
        done = (self.df.match_1_or_0.astype(str).str.strip() != "").sum()
        self.header.config(text=f"[{self.i + 1}/{len(self.df)}]  act={row.activity}  "
                                f"{row.year_month}  site {row.site}  rec {rid}   ({done} labeled)")
        p = png_for(self.d, idx, rid)
        if p:
            im = Image.open(p)
            sw = 1700 / im.width                      # scale wide row up/down to a big window
            im = im.resize((int(im.width * sw), int(im.height * sw)))
            self.tk_img = ImageTk.PhotoImage(im)
            self.canvas.config(image=self.tk_img)
        cur = str(row.match_1_or_0).strip()
        tag = {"1": ("● already: MATCH", C_MATCH), "0": ("● already: NO MATCH", C_NO)}.get(cur, ("unlabeled", C_DIM))
        self.status.config(text=f"left = REFERENCE  |  right = A2O DETECTION       {tag[0]}", fg=tag[1])

    def mark(self, v):
        self.df.iat[self.i, self.df.columns.get_loc("match_1_or_0")] = v
        self.df.to_csv(self.csv, index=False)   # autosave every click
        self.i += 1; self.show()

    def back(self):
        if self.i > 0: self.i -= 1
        self.show()

    def finish(self):
        self.df.to_csv(self.csv, index=False)
        m = pd.to_numeric(self.df.match_1_or_0, errors="coerce")
        top = self.df.assign(m=m).sort_values("activity", ascending=False).head(20)
        prec = top.m.mean()
        # lowest activity that still scored a match = empirical detection floor
        matched = self.df.assign(m=m)[lambda x: x.m == 1]
        thr = matched.activity.min() if len(matched) else float("nan")
        print(f"\n  {os.path.basename(self.d)}: labeled {int(m.notna().sum())}/{len(self.df)}")
        print(f"  precision (top-20) = {prec:.3f}" if pd.notna(prec) else "  precision: n/a")
        print(f"  lowest matched activity (empirical threshold) = {thr:.3f}")
        self.header.config(text=f"DONE — precision(top20)={prec:.2f}  threshold≈{thr:.3f}  (saved)")
        self.status.config(text="close the window. results printed to terminal + saved to review.csv", fg="white")
        self.canvas.config(image="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="spotcheck/<species> folder with review.csv + PNGs")
    args = ap.parse_args()
    d = os.path.expanduser(args.dir); csv = f"{d}/review.csv"
    if not os.path.exists(csv): sys.exit(f"no review.csv in {d}")
    df = pd.read_csv(csv).sort_values("idx").reset_index(drop=True)
    if "match_1_or_0" not in df: df["match_1_or_0"] = ""
    df["match_1_or_0"] = df["match_1_or_0"].fillna("").astype(str).replace("nan", "")
    root = tk.Tk()
    Reviewer(root, d, df, csv)
    root.mainloop()


if __name__ == "__main__":
    main()
