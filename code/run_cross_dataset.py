#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Cross-dataset generalization experiment.
Trains models on a Source dataset (e.g. Sleep-EDF) and evaluates directly on a Target dataset (e.g. ISRUC).
Demonstrates the domain adaptation and generalization capabilities of SCA-FBTS.
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from data_loader_sleep import load_sleep_dataset
from algorithms_collection import get_algorithm

STAGE_NAMES = ['W', 'N1', 'N2', 'N3', 'REM']

# Channel harmonisation.  Sleep-EDF Expanded ships two bipolar derivations
# (Fpz-Cz, Pz-Oz).  ISRUC-Sleep subgroup 1 ships six contralateral-mastoid
# referential EEG channels whose exact labels depend on the dataset edition:
# the workstation copy uses F3-A2/C3-A2/O1-A2/F4-A1/C4-A1/O2-A1 with LOC-A2/
# ROC-A1 EOG, other copies use F3-M2/C3-M2/O1-M2/F4-M1/C4-M1/O2-M1 with
# E1-M2/E2-M1 EOG (all 200 Hz, physical unit uV, plus polygraphy channels
# that must never be selected).  Bare-electrode matching below handles both
# spellings.  A frontal and a posterior derivation are kept on both sides so
# the cross-database test compares comparable scalp regions instead of
# whichever two channels happen to come first in the file.  The referencing
# scheme still differs (bipolar vs mastoid reference); this is reported as a
# limitation rather than corrected.
SOURCE_CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz']
TARGET_CHANNELS = ['F3', 'O1']


def _class_counts(y):
    vals, counts = np.unique(y, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}


def _describe(tag, X, y):
    print(f"  {tag}: shape={X.shape} "
          f"per-channel std={np.round(X.std(axis=(0, 2)), 3).tolist()}")
    print(f"  {tag} class counts {_class_counts(y)} "
          f"(labels 0=W,1=N1,2=N2,3=N3,4=REM)")

def main():
    parser = argparse.ArgumentParser(description="Cross-dataset Generalization")
    parser.add_argument('--source-data-path', type=str, required=True, help='Source dataset path')
    parser.add_argument('--target-data-path', type=str, required=True, help='Target dataset path')
    parser.add_argument('--output-dir', type=str, default='results/common', help='Output directory')
    parser.add_argument('--quick', action='store_true', help='Use few subjects for quick test')
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # To ensure fairness, we train on parts of Sleep-EDF and test on parts of ISRUC
    if args.quick:
        source_subjects = list(range(2))
        target_subjects = list(range(1, 3))
        algorithms = ['SCA-FBTS']
    else:
        # Full mode.  The previous literal ``list(range(39))`` mixed two units:
        # the loader rejects indices beyond the subject list and the published
        # numbers could not be reproduced from this script.  Train on every
        # source subject instead: subjects=None -> the whole 'cassette' subset
        # of the Expanded release (72 subjects with the two EEG channels, 100 Hz).
        source_subjects = None
        target_subjects = list(range(1, 20))  # Test on ISRUC subjects 1-19 (one skipped)
        algorithms = ['HandcraftedFeatures+RF', 'SCA-FBTS', 'DeepSleepNet']

    print("="*80)
    print("Cross-Dataset Generalization Experiment")
    print(f"Source (Train): Sleep-EDF (subjects={source_subjects or 'all'})")
    print(f"Target (Test): ISRUC ({len(target_subjects)} subjects)")
    print("="*80)

    # 1. Load Source Data
    print("\nLoading Source Data (Sleep-EDF)...")
    X_train, y_train, _ = load_sleep_dataset(
        'sleep_edf',
        data_path=args.source_data_path,
        subjects=source_subjects,
        select_channels=SOURCE_CHANNELS,
    )
    print(f"Source Data Shape: {X_train.shape}, Classes: {np.unique(y_train)}")
    _describe('source', X_train, y_train)

    # 2. Load Target Data
    print("\nLoading Target Data (ISRUC)...")
    X_test, y_test, meta_test = load_sleep_dataset(
        'isruc',
        data_path=args.target_data_path,
        subjects=target_subjects,
        select_channels=TARGET_CHANNELS,
    )
    print(f"Target Data Shape: {X_test.shape}, Classes: {np.unique(y_test)}")
    _describe('target', X_test, y_test)

    if X_test.shape[1] != X_train.shape[1]:
        raise SystemExit(
            f"Channel mismatch: source has {X_train.shape[1]} channels, target has "
            f"{X_test.shape[1]}. Check that {TARGET_CHANNELS} exist in the ISRUC "
            f"recordings (channel labels are printed by the ISRUC loader).")

    # Both sides must share the label space, otherwise macro-F1 mixes
    # incomparable classes and the accuracy is not interpretable.
    label_space_train = set(np.unique(y_train).tolist())
    label_space_test = set(np.unique(y_test).tolist())
    if label_space_train != label_space_test:
        print(f"  [!] Label spaces differ: source-only={sorted(label_space_train - label_space_test)}, "
              f"target-only={sorted(label_space_test - label_space_train)}")

    # Reference point: a trivial classifier that always predicts the most
    # frequent target stage.  Without it a low accuracy cannot be separated from
    # an implementation failure (reviewer stop-line 3).
    target_counts = np.bincount(y_test, minlength=len(STAGE_NAMES))
    majority_acc = target_counts.max() / target_counts.sum()
    print(f"  Target majority-class baseline: "
          f"{STAGE_NAMES[int(target_counts.argmax())]} -> accuracy {majority_acc:.4f}")

    # 3. Resample to align time dimensions (Sleep-EDF: 100 Hz, ISRUC: 200 Hz)
    # Use polyphase resampling with an anti-aliasing filter instead of naive
    # decimation (taking every Nth sample), which would alias high-frequency
    # content into the band of interest.
    from math import gcd
    from scipy.signal import resample_poly
    if X_train.shape[2] != X_test.shape[2]:
        n_in = X_test.shape[2]
        n_out = X_train.shape[2]
        up, down = n_out, n_in
        g = gcd(up, down)
        up, down = up // g, down // g
        print(f"\nResampling target data {n_in} -> {n_out} samples (factor {down}/{up})")
        X_test = resample_poly(X_test, up, down, axis=2)
        print(f"Target Data (after resampling): {X_test.shape}")

    # 4. Evaluate algorithms
    results = []
    print("\nStarting evaluation...")
    n_channels = X_train.shape[1]
    n_times = X_train.shape[2]

    for algo_name in algorithms:
        print("-" * 50)
        print(f"Evaluating: {algo_name}")
        model = get_algorithm(algo_name, n_channels=n_channels, n_times=n_times)

        print("  Training on Source (Sleep-EDF)...")
        try:
            model.fit(X_train, y_train)
        except Exception as e:
            print(f"  [Error] Training failed for {algo_name}: {e}")
            continue

        print("  Predicting on Target (ISRUC)...")
        try:
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            mf1 = f1_score(y_test, y_pred, average='macro')
            per_class = f1_score(y_test, y_pred, average=None,
                                 labels=list(range(len(STAGE_NAMES))),
                                 zero_division=0)

            print(f"  >> Accuracy: {acc:.4f}, Macro-F1: {mf1:.4f} "
                  f"(majority baseline {majority_acc:.4f})")
            print("  >> Per-class F1: " + ", ".join(
                f"{name}={score:.3f}" for name, score in zip(STAGE_NAMES, per_class)))

            cm = confusion_matrix(y_test, y_pred, labels=list(range(len(STAGE_NAMES))))
            cm_df = pd.DataFrame(cm, index=[f'true_{n}' for n in STAGE_NAMES],
                                 columns=[f'pred_{n}' for n in STAGE_NAMES])
            cm_path = os.path.join(args.output_dir,
                                   f'cross_dataset_confusion_{algo_name.replace("+", "_")}.csv')
            cm_df.to_csv(cm_path)
            print(f"  >> Confusion matrix saved to {cm_path}")
            print(cm_df.to_string())

            # [2026-12-18] keep per-epoch predictions with subject ids for
            # per-subject re-analysis (headline numbers are unchanged).
            subj = meta_test['subject'].astype(str).to_numpy()
            if len(subj) == len(y_test):
                pred_path = os.path.join(
                    args.output_dir, f'cross_dataset_predictions_{algo_name.replace("+", "_")}.npz')
                np.savez_compressed(pred_path, y_true=y_test, y_pred=y_pred, subject=subj)
                print(f"  >> Predictions saved to {pred_path}")
            else:
                print(f"  [!] meta has {len(subj)} rows for {len(y_test)} epochs; predictions not saved")

            row = {'Algorithm': algo_name, 'Accuracy': acc, 'Macro-F1': mf1,
                   'Majority-Baseline': majority_acc}
            row.update({f'F1_{name}': float(score) for name, score in zip(STAGE_NAMES, per_class)})
            results.append(row)
        except Exception as e:
            print(f"  [Error] Prediction failed for {algo_name}: {e}")

    if not results:
        print("No results to plot.")
        return

    # 5. Save Results and Plot
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, 'cross_dataset_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Plot
    plt.figure(figsize=(10, 6))
    # Colors for traditional, riemann, proposed, deep
    colors = ['#9E9E9E', '#2196F3', '#FF5722', '#F44336']
    if len(algorithms) == 2:
        colors = ['#2196F3', '#FF5722']

    bars = plt.bar(df['Algorithm'], df['Accuracy'], color=colors[:len(df)])

    # Add title and labels
    plt.ylabel('Accuracy on Target Dataset (ISRUC)', fontsize=12, fontweight='bold')
    plt.title('Cross-Dataset Generalization\nTrain: Sleep-EDF $\\rightarrow$ Test: ISRUC', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=15, ha='right', fontsize=11)
    plt.ylim(0, 1.0)
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    fig_path = os.path.join(args.output_dir, 'cross_dataset_accuracy.png')
    plt.savefig(fig_path, dpi=300, facecolor='white')
    print(f"Plot saved to {fig_path}")

if __name__ == '__main__':
    main()
