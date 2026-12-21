#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Redraw the OOF hypnogram figure from saved OOF predictions (no retraining).

Reads every `oof_predictions_sleep_edf_<algo>_<ts>.npz` produced by
`generate_hypnogram_oof.py` and replots the comparison panel for one subject,
using publishable panel labels (`Subject <n> (SC-xx)`).

All accuracy percentages come from the OOF prediction files, i.e. from
held-out folds of the same subject-wise 5-fold CV as the paper.

Usage (workstation, after all algorithms have finished):
    python replot_hypnogram_oof.py \
        --results-dir /path/to/results \
        --night-splits night_epoch_counts.csv
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import visualization

ALGO_ORDER = ["SCA-FBTS", "TinySleepNet", "DeepSleepNet", "SSC-SleepNet", "MDM",
              "Riemannian TS", "Handcrafted+RF"]


def load_oof(results_dir):
    """Load all OOF npz files, keyed by display algorithm name."""
    files = sorted(glob.glob(os.path.join(results_dir,
                                         "oof_predictions_sleep_edf_*.npz")))
    if not files:
        raise FileNotFoundError(
            f"No oof_predictions_sleep_edf_*.npz under {results_dir}")

    ref_subjects, ref_true = None, None
    pred_by_algo, pooled_acc = {}, {}

    for path in files:
        stem = os.path.basename(path)[len("oof_predictions_sleep_edf_"):-len(".npz")]
        algo = re.sub(r'_\d{8}_\d{6}$', '', stem)   # strip the trailing timestamp
        d = np.load(path, allow_pickle=True)
        true_i, pred_i, subj_i = d["oof_true"], d["oof_pred"], d["subject"]

        if ref_subjects is None:
            ref_subjects, ref_true = subj_i, true_i
        elif not np.array_equal(ref_subjects, subj_i):
            raise ValueError(f"{os.path.basename(path)}: epoch order/subjects "
                             f"differ from the first OOF file; cannot stack panels")
        elif not np.array_equal(ref_true, true_i):
            raise ValueError(f"{os.path.basename(path)}: ground truth differs "
                             f"from the first OOF file; cannot stack panels")

        pred_by_algo[algo] = pred_i
        pooled_acc[algo] = float(np.mean(true_i == pred_i))

    order = [a for a in ALGO_ORDER if a in pred_by_algo]
    order += [a for a in pred_by_algo if a not in order]
    return ref_subjects, ref_true, pred_by_algo, pooled_acc, order


def build_label_map(subjects):
    """SC-04 -> 'Subject 5 (SC-04)': index is the rank in sorted subject order."""
    ordered = sorted(set(subjects))
    return {s: f"Subject {i + 1} ({s})" for i, s in enumerate(ordered)}


def load_night_splits(path, subject):
    """Read a night-epoch-count CSV and return the epoch boundaries of `subject`."""
    df = pd.read_csv(path)
    df = df[df["subject"] == subject].sort_values("night")
    return [int(n) for n in df["n_epochs"]]


def main():
    parser = argparse.ArgumentParser(
        description='Redraw the OOF hypnogram panel from saved OOF predictions')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory holding oof_predictions_sleep_edf_*.npz')
    parser.add_argument('--algorithm', type=str, default='SCA-FBTS',
                        help='Algorithm whose held-out accuracy defines the '
                             'subject ranking (default: SCA-FBTS)')
    parser.add_argument('--subject', type=str, default=None,
                        help='Canonical subject id (e.g. SC-81). Default: the '
                             'subject with median held-out accuracy.')
    parser.add_argument('--night-splits', type=str, default=None,
                        help='CSV with columns subject,night,n_epochs giving the '
                             'per-night epoch counts of each subject')
    parser.add_argument('--night', type=int, default=1,
                        help='Which night to plot when splits are known (1 or 2)')
    parser.add_argument('--algorithms', type=str, nargs='+', default=None,
                        help='Subset of algorithms to show as panels, in the given '
                             'order (default: every algorithm found)')
    parser.add_argument('--figsize', type=float, nargs=2, default=None,
                        metavar=('W', 'H'),
                        help='Figure size in inches (default: scaled by panel count)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output PNG path (default: <results-dir>/hypnogram_comparison_oof_<subject>.png)')
    args = parser.parse_args()

    subjects, oof_true, pred_by_algo, pooled_acc, order = load_oof(args.results_dir)
    label_map = build_label_map(subjects)

    print("Loaded OOF predictions for: " + ", ".join(order))
    print("Pooled OOF accuracy (held-out, subject-wise 5-fold CV):")
    for algo in order:
        print(f"  {algo:<20s} {pooled_acc[algo]:.2%}")
    print(f"Total epochs: {len(subjects)}  |  subjects: {len(set(subjects))}")

    if args.algorithm not in pred_by_algo:
        raise ValueError(f"--algorithm {args.algorithm} not among {order}")

    panels = args.algorithms if args.algorithms else order
    missing = [a for a in panels if a not in pred_by_algo]
    if missing:
        raise ValueError(f"Requested panels not available: {missing}. Found {order}")

    # Target subject: median held-out accuracy of the ranking algorithm.
    dfr = pd.DataFrame({'subject': subjects,
                        'correct': pred_by_algo[args.algorithm] == oof_true})
    acc_by_subject = dfr.groupby('subject')['correct'].mean().sort_values()

    target = args.subject or acc_by_subject.index[len(acc_by_subject) // 2]
    if target not in set(subjects):
        raise ValueError(f"Subject {target} not found in {sorted(set(subjects))}")

    mask = subjects == target
    true_i = oof_true[mask]

    print(f"\nTarget subject: {label_map[target]}  "
          f"({mask.sum()} epochs across all loaded nights)")

    # Restrict to one night when the per-night epoch counts are known, so the
    # x-axis is a single night rather than two nights concatenated.
    if args.night_splits:
        splits = load_night_splits(args.night_splits, target)
        if sum(splits) != int(mask.sum()):
            print(f"  [warn] night splits sum to {sum(splits)} but the subject has "
                  f"{int(mask.sum())} epochs; plotting all epochs as one block")
        else:
            lo = int(np.sum(splits[:args.night - 1]))
            hi = lo + splits[args.night - 1]
            true_i = true_i[lo:hi]
            pred_by_algo = {a: p[mask][lo:hi] for a, p in pred_by_algo.items()}
            print(f"  night {args.night} only: {len(true_i)} epochs "
                  f"({len(true_i) * 30 / 3600:.1f} h)")
    else:
        pred_by_algo = {a: p[mask] for a, p in pred_by_algo.items()}
        print("  no --night-splits given: plotting all nights concatenated")

    for algo in panels:
        print(f"  held-out accuracy, {label_map[target]}: "
              f"{algo} = {np.mean(true_i == pred_by_algo[algo]):.1%}")

    out = args.out or os.path.join(
        args.results_dir, f"hypnogram_comparison_oof_{target}.png")
    # Keep each panel tall enough for short N1 runs to stay visible.
    figsize = tuple(args.figsize) if args.figsize else (13.0, 1.9 * len(panels) + 0.9)
    # visualization adds its own "Subject " prefix to the title. Pass the
    # canonical id (e.g. SC-81), not the "Subject N (SC-81)" rank label: the
    # rank is an artefact of the sorted subject list and means nothing to a
    # reader.
    visualization.plot_hypnogram_comparison(
        true_labels=true_i,
        pred_labels_dict={a: pred_by_algo[a] for a in panels},
        subject_id=target,
        save_path=out,
        figsize=figsize,
    )
    print(f"\nFigure saved to: {out}")


if __name__ == '__main__':
    main()