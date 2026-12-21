#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Generate out-of-fold (OOF) hypnogram figures.

Unlike generate_hypnogram.py (which fits and predicts on the SAME subject,
i.e. resubstitution -- the displayed accuracy is optimistic and cannot be
used in the manuscript), this script produces a prediction for every epoch
from a model trained WITHOUT that epoch's subject, using exactly the same
subject-wise GroupKFold splits as `evaluate_sleep.py --cv-mode subject`
(the protocol reported in the paper).

Outputs (per algorithm, in --output-dir):
  1. oof_predictions_<dataset>_<algo>_<ts>.npz   (oof_true / oof_pred / subject / fold)
  2. oof_subject_accuracy_<dataset>_<algo>_<ts>.csv (per-subject held-out accuracy)
  3. hypnogram_oof_<dataset>_<subject>_<ts>.png  (figure for the target subject)

The pooled OOF accuracy printed at the end should match the paper's
accuracy for that algorithm on that dataset (same data, same splits,
same model).

Usage (Linux workstation):
    python generate_hypnogram_oof.py \
        --data-path /mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0

    # ISRUC / DREAMS held-out confusion matrices (for the manuscript tables):
    python generate_hypnogram_oof.py --dataset isruc \
        --data-path /mnt/data1/home/tanhuang/datasets/ISRUC_Sleep
    python generate_hypnogram_oof.py --dataset dreams \
        --data-path /mnt/data1/home/tanhuang/datasets/dreams

    # multi-algorithm comparison panel (each extra algorithm costs a full 5-fold run):
    python generate_hypnogram_oof.py \
        --data-path /mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0 \
        --algorithm SCA-FBTS \
        --compare-algorithms TinySleepNet DeepSleepNet MDM

    # pick a specific subject to plot (canonical id as printed in the console):
    python generate_hypnogram_oof.py --data-path ... --subject SC4001
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import inspect
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.algorithms_config import RESULTS_PATH, get_timestamped_filename
from algorithms_collection import get_algorithm
from evaluate_sleep import _build_cv_splits, _parse_subjects_arg
import data_loader_sleep as data_loader
import visualization


def run_oof_predictions(algo_name, X, y, splits, epochs):
    """Train on K-1 folds, predict the held-out fold, for every fold."""
    n_epochs_total = len(y)
    oof_true = np.zeros(n_epochs_total, dtype=np.int64)
    oof_pred = np.zeros(n_epochs_total, dtype=np.int64)
    oof_fold = np.zeros(n_epochs_total, dtype=np.int64)

    n_channels, n_times = X.shape[1], X.shape[2]
    n_classes = len(np.unique(y))

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        print(f"  [Fold {fold_idx + 1}/{len(splits)}] "
              f"train={len(train_idx)} epochs, test={len(test_idx)} epochs")
        model = get_algorithm(algo_name, n_channels, n_times, n_classes, fs=100)
        fit_params = inspect.signature(model.fit).parameters
        if 'epochs' in fit_params:
            model.fit(X[train_idx], y[train_idx], epochs=epochs)
        else:
            model.fit(X[train_idx], y[train_idx])

        oof_pred[test_idx] = model.predict(X[test_idx])
        oof_true[test_idx] = y[test_idx]
        oof_fold[test_idx] = fold_idx + 1
        fold_acc = np.mean(oof_pred[test_idx] == y[test_idx])
        print(f"  [Fold {fold_idx + 1}] held-out accuracy: {fold_acc:.1%}")

    assert (oof_fold > 0).all(), "Some epochs were never predicted"
    return oof_true, oof_pred, oof_fold


def main():
    parser = argparse.ArgumentParser(
        description='Out-of-fold hypnogram under subject-wise 5-fold CV (no train=test leakage)')
    parser.add_argument('--dataset', type=str, default='sleep_edf',
                        choices=['sleep_edf', 'isruc', 'dreams'],
                        help='Dataset to run (default: sleep_edf). For isruc/dreams, pass the '
                             'same --data-path/--subjects as the manuscript evaluation run.')
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to the dataset root')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: results path from config)')
    parser.add_argument('--subjects', type=str, nargs='+', default=None,
                        help='Subject tokens, e.g. 0~77. Default: 0~77 for sleep_edf '
                             '(the paper protocol); loader defaults for isruc/dreams.')
    parser.add_argument('--recording', type=int, nargs='+', default=[1, 2],
                        help='Sleep-EDF recording indices (default: both nights)')
    parser.add_argument('--select-n-channels', type=int, default=2,
                        help='Number of EEG channels (default: 2, same as paper)')
    parser.add_argument('--algorithm', type=str, default='SCA-FBTS',
                        help='Main algorithm for the hypnogram figure')
    parser.add_argument('--compare-algorithms', type=str, nargs='+', default=None,
                        help='Additional algorithms for a comparison panel (each costs a full 5-fold run)')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Training epochs for deep learning models (default: 300)')
    parser.add_argument('--subject', type=str, default=None,
                        help='Canonical subject id to plot (e.g. SC4001). '
                             'Default: the subject whose held-out accuracy is the median.')
    args = parser.parse_args()

    if args.subjects is None and args.dataset == 'sleep_edf':
        args.subjects = ['0~77']  # all 78, same as paper

    output_dir = args.output_dir or RESULTS_PATH
    os.makedirs(output_dir, exist_ok=True)

    subjects = _parse_subjects_arg(args.subjects)

    print("=" * 60)
    print("Out-of-fold Hypnogram Generator (subject-wise 5-fold CV)")
    print("=" * 60)

    print(f"\nLoading data (dataset={args.dataset})...")
    load_kwargs = dict(data_path=args.data_path,
                       subjects=subjects,
                       select_n_channels=args.select_n_channels)
    if args.dataset == 'sleep_edf':
        load_kwargs['recording'] = args.recording
    X, y, meta = data_loader.load_sleep_dataset(args.dataset, **load_kwargs)
    groups = meta['subject'].astype(str).to_numpy()
    print(f"Loaded {len(y)} epochs, {len(np.unique(groups))} subjects")

    # Identical split logic to evaluate_sleep.py --cv-mode subject (the paper protocol)
    splits = _build_cv_splits(X, y, meta, cv_mode='subject')

    algorithms = [args.algorithm]
    for a in (args.compare_algorithms or []):
        if a not in algorithms:
            algorithms.append(a)

    oof_true_main = None
    pred_by_algo = {}
    for algo_name in algorithms:
        print(f"\nRunning OOF predictions for {algo_name} ...")
        oof_true, oof_pred, oof_fold = run_oof_predictions(algo_name, X, y, splits, args.epochs)
        pred_by_algo[algo_name] = oof_pred
        if algo_name == args.algorithm:
            oof_true_main = oof_true

        tag = algo_name.replace('+', 'plus')
        npz_path = os.path.join(
            output_dir, get_timestamped_filename(f'oof_predictions_{args.dataset}_{tag}', 'npz'))
        np.savez_compressed(npz_path, oof_true=oof_true, oof_pred=oof_pred,
                            subject=groups, fold=oof_fold)
        print(f"OOF predictions saved to: {npz_path}")

        df = pd.DataFrame({'subject': groups, 'true': oof_true, 'pred': oof_pred})
        df['correct'] = df['true'] == df['pred']
        subj_acc = (df.groupby('subject', sort=True)
                      .agg(n_epochs=('correct', 'size'), accuracy=('correct', 'mean'))
                      .reset_index())
        csv_path = os.path.join(
            output_dir, get_timestamped_filename(f'oof_subject_accuracy_{args.dataset}_{tag}', 'csv'))
        subj_acc.to_csv(csv_path, index=False)
        print(f"Subject-level accuracy saved to: {csv_path}")

        pooled = np.mean(df['correct'])
        print(f"Pooled OOF accuracy ({algo_name}): {pooled:.1%} "
              f"<-- should match the paper's {args.dataset} accuracy for {algo_name}")

    # ---- select target subject and plot ----
    df_main = pd.DataFrame({'subject': groups,
                            'correct': oof_true_main == pred_by_algo[args.algorithm]})
    subj_acc = df_main.groupby('subject', sort=True)['correct'].mean()

    target = args.subject
    if target is None:
        target = subj_acc.sort_values().index[len(subj_acc) // 2]
        print(f"\nNo --subject given; using median-accuracy subject: {target}")
    if target not in set(groups):
        raise ValueError(f"Subject '{target}' not found. Available: {sorted(set(groups))}")

    mask = groups == target
    true_i = oof_true_main[mask]
    print(f"\nPlotting hypnogram for {target} ({mask.sum()} epochs, "
          f"held-out accuracy {np.mean(true_i == pred_by_algo[args.algorithm][mask]):.1%})")

    if len(algorithms) == 1:
        fig_path = os.path.join(
            output_dir, get_timestamped_filename(f'hypnogram_oof_{args.dataset}_{target}', 'png'))
        visualization.plot_hypnogram(
            true_labels=true_i,
            pred_labels=pred_by_algo[args.algorithm][mask],
            subject_id=target,
            algorithm_name=args.algorithm,
            save_path=fig_path,
        )
    else:
        pred_dict = {a: pred_by_algo[a][mask] for a in algorithms}
        fig_path = os.path.join(
            output_dir, get_timestamped_filename(f'hypnogram_comparison_oof_{args.dataset}_{target}', 'png'))
        visualization.plot_hypnogram_comparison(
            true_labels=true_i,
            pred_labels_dict=pred_dict,
            subject_id=target,
            save_path=fig_path,
        )
    print(f"Hypnogram figure saved to: {fig_path}")

    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60)


if __name__ == '__main__':
    main()
