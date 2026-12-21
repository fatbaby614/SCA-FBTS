#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Aggregate fair-baseline OOF predictions to subject-level metrics.

Reads results/phase2/fair_baseline/<dataset>/<run>/predictions/*.npz,
pools each subject's held-out epochs per seed (accuracy / macro-F1 /
kappa), averages across seeds for the five-seed deep baselines, and
writes a sleep_evaluation_subjects_*.csv compatible with
generate_significance_tests.py (subject-level Friedman / Wilcoxon).

SCA-FBTS-epoch is excluded: the significance panel is the seven
algorithms of the main evaluation (SCA-FBTS-full + six comparators).
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, cohen_kappa_score

ALGO_MAP = {
    "SCA-FBTS-full": "SCA-FBTS",
    "TinySleepNet": "Tiny",
    "DeepSleepNet": "Deep",
    "SSC-SleepNet": "SSC",
    "HandcraftedFeatures": "RF",
    "RiemannBroadband": "RTS",
    "MDM": "MDM",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True,
                    help="fair baseline run dir (contains predictions/)")
    ap.add_argument("--out", required=True,
                    help="output sleep_evaluation_subjects_*.csv path")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.run_dir, "predictions", "*.npz")))
    if not paths:
        raise FileNotFoundError(f"no npz under {args.run_dir}/predictions")

    rows = []
    for path in paths:
        d = np.load(path, allow_pickle=True)
        algo = str(d["algo"])
        if algo not in ALGO_MAP:
            print(f"skip (not in panel): {algo}")
            continue
        seed = int(d["seed"])
        y_true = np.asarray(d["y_true"])
        y_pred = np.asarray(d["y_pred"])
        subj = np.asarray(d["subject"]).astype(str)
        for s in np.unique(subj):
            m = subj == s
            yt, yp = y_true[m], y_pred[m]
            rows.append({
                "algorithm": ALGO_MAP[algo],
                "seed": seed,
                "subject": s,
                "accuracy": float((yt == yp).mean()),
                "macro_f1": float(f1_score(yt, yp, average="macro",
                                            zero_division=0)),
                "kappa": float(cohen_kappa_score(yt, yp)),
            })

    df = pd.DataFrame(rows)
    agg = (df.groupby(["algorithm", "subject"], as_index=False)
             [["accuracy", "macro_f1", "kappa"]].mean())
    agg.to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    print(f"  rows={len(agg)} subjects={agg['subject'].nunique()} "
          f"algos={sorted(agg['algorithm'].unique())}")
    seeds = df.groupby("algorithm")["seed"].nunique()
    print(f"  seeds per algo: {seeds.to_dict()}")


if __name__ == "__main__":
    main()
