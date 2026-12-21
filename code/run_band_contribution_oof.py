#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Frequency-band contribution analysis (LOBO + single-band) for SCA-FBTS with
out-of-fold (OOF) prediction saving.

Same models, splits and metrics as run_band_contribution_analysis.py
(SCAFBTSBandAnalysis: SVM, 3-epoch temporal smoothing, subject-wise GroupKFold),
but additionally stores the OOF predictions of every configuration so that
per-stage (W/N1/N2/N3/REM) F1 can be computed afterwards, and supports DREAMS.

Usage:
    python run_band_contribution_oof.py --dataset sleep_edf --subjects 0~77 --n-folds 5
    python run_band_contribution_oof.py --dataset isruc --subjects 1~40
    python run_band_contribution_oof.py --dataset dreams --subjects all
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import json
import subprocess
import time
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

import data_loader_sleep as data_loader
from run_band_contribution_analysis import SCAFBTSBandAnalysis, SCA_FBTS_BANDS

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
LABELS = [0, 1, 2, 3, 4]


def parse_subjects(text):
    if text.lower() == 'all':
        return None
    if '~' in text:
        start, end = text.split('~')
        return list(range(int(start), int(end) + 1))
    return [int(x) for x in text.split(',')]


def load_data(dataset, data_path, subjects):
    if dataset == 'sleep_edf':
        return data_loader.load_sleep_edf(data_path=data_path, subjects=subjects, select_n_channels=2)
    if dataset == 'isruc':
        return data_loader.load_isruc_sleep(data_path=data_path, subjects=subjects, select_n_channels=2)
    if dataset == 'dreams':
        return data_loader.load_dreams_sleep(data_path=data_path, subjects=subjects, select_n_channels=2,
                                             database='patients')
    raise ValueError(f"Unknown dataset: {dataset}")


def run_config(X, y, groups, splits, active_bands, tag, out_dir, results, fold_rows):
    """Fit one band configuration on every fold; store OOF predictions."""
    n = len(y)
    y_true = np.full(n, -1, dtype=np.int64)
    y_pred = np.full(n, -1, dtype=np.int64)
    fold_id = np.full(n, -1, dtype=np.int64)
    accs, f1s, kappas = [], [], []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        model = SCAFBTSBandAnalysis(active_bands=active_bands)
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        acc = accuracy_score(y[test_idx], pred)
        accs.append(acc)
        f1s.append(f1_score(y[test_idx], pred, labels=LABELS, average='macro', zero_division=0))
        kappas.append(cohen_kappa_score(y[test_idx], pred))
        y_true[test_idx] = y[test_idx]
        y_pred[test_idx] = pred
        fold_id[test_idx] = fold_idx
        fold_rows.append({'config': tag, 'fold': fold_idx, 'accuracy': acc, 'macro_f1': f1s[-1],
                          'n_test': len(test_idx)})
        print(f"  [{tag}] fold {fold_idx}: acc={acc:.4f} mf1={f1s[-1]:.4f} n={len(test_idx)}", flush=True)
    assert (y_true >= 0).all(), "some epochs never fell in a test fold"
    np.savez_compressed(out_dir / 'oof' / f'{tag}.npz', y_true=y_true, y_pred=y_pred, subject=groups,
                        fold=fold_id)
    results.append({'config': tag, 'accuracy_mean': float(np.mean(accs)), 'accuracy_std': float(np.std(accs)),
                    'macro_f1_mean': float(np.mean(f1s)), 'macro_f1_std': float(np.std(f1s)),
                    'kappa_mean': float(np.mean(kappas))})
    return float(np.mean(accs))


def main():
    default_data = ("E:/datasets/Sleep/sleep-edf-database-expanded-1.0.0" if sys.platform == 'win32'
                    else "/mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0")
    ap = argparse.ArgumentParser(description='Frequency band contribution analysis with OOF saving')
    ap.add_argument('--dataset', type=str, required=True, choices=['sleep_edf', 'isruc', 'dreams'])
    ap.add_argument('--data-path', type=str, default=default_data)
    ap.add_argument('--n-folds', type=int, default=5)
    ap.add_argument('--subjects', type=str, default='all',
                    help="Subject range (0~77 / 1~40) or 'all' (loader default)")
    ap.add_argument('--output-dir', type=str, default='results/common/band_analysis_oof')
    args = ap.parse_args()

    subjects = parse_subjects(args.subjects)
    try:
        git_hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT.parent,
                                           stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_hash = 'unknown'
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / args.dataset / ts
    (out_dir / 'oof').mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Band contribution analysis with OOF saving | dataset={args.dataset} | subjects={subjects}")
    print("=" * 80)
    X, y, meta = load_data(args.dataset, args.data_path, subjects)
    y = np.asarray(y).astype(np.int64)
    groups = meta['subject'].astype(str).to_numpy()
    print(f"Data loaded: {X.shape[0]} epochs, {X.shape[1]} channels, {X.shape[2]} samples, "
          f"{len(np.unique(groups))} subjects, classes={np.unique(y)}", flush=True)

    n_splits = min(args.n_folds, len(np.unique(groups)))
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    print(f"Subject-wise GroupKFold, {n_splits} folds; fold sizes={[len(t) for _, t in splits]}", flush=True)

    results, fold_rows = [], []
    print("\n[Baseline] all bands", flush=True)
    baseline_acc = run_config(X, y, groups, splits, None, 'all_bands', out_dir, results, fold_rows)
    print(f"  baseline fold-mean accuracy = {baseline_acc:.4f}", flush=True)

    band_names = [name for _, _, name in SCA_FBTS_BANDS]
    print("\n[Ablation] leave-one-band-out", flush=True)
    for b in range(len(SCA_FBTS_BANDS)):
        active = [i for i in range(len(SCA_FBTS_BANDS)) if i != b]
        run_config(X, y, groups, splits, active, f'no_{band_names[b]}', out_dir, results, fold_rows)
    print("\n[Single band]", flush=True)
    for b in range(len(SCA_FBTS_BANDS)):
        run_config(X, y, groups, splits, [b], f'only_{band_names[b]}', out_dir, results, fold_rows)

    res = pd.DataFrame(results)
    res['accuracy_drop'] = baseline_acc - res['accuracy_mean']
    res['contribution_percent'] = res['accuracy_drop'] / baseline_acc * 100
    res['band_removed'] = res['config'].str.replace('^no_', '', regex=True).where(
        res['config'].str.startswith('no_'), None)
    res['band_index'] = res['band_removed'].map({n: i for i, n in enumerate(band_names)})
    res.loc[res['config'].str.startswith('only_'), 'band_removed'] = (
        res.loc[res['config'].str.startswith('only_'), 'config'].str.replace('only_', '', regex=False)
        + ' (only)')
    res.loc[res['config'].str.startswith('only_'), 'band_index'] = (
        res.loc[res['config'].str.startswith('only_'), 'config'].str.replace('only_', '', regex=False)
        .map({n: i for i, n in enumerate(band_names)}))
    res['baseline_accuracy'] = baseline_acc
    cols = ['band_removed', 'band_index', 'accuracy_mean', 'accuracy_std', 'baseline_accuracy',
            'accuracy_drop', 'contribution_percent', 'macro_f1_mean', 'macro_f1_std', 'kappa_mean', 'config']
    res[cols].to_csv(out_dir / 'band_contribution_results.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / 'fold_accuracies.csv', index=False)

    # Per-stage metrics from the pooled OOF predictions of every configuration.
    stage_rows = []
    for r in results:
        oof = np.load(out_dir / 'oof' / f"{r['config']}.npz")
        yt, yp = oof['y_true'], oof['y_pred']
        p, rec, f1, sup = precision_recall_fscore_support(yt, yp, labels=LABELS, zero_division=0)
        for i, st in enumerate(STAGES):
            stage_rows.append({'config': r['config'], 'stage': st, 'precision': p[i], 'recall': rec[i],
                               'f1': f1[i], 'support': int(sup[i])})
        stage_rows.append({'config': r['config'], 'stage': 'macro', 'precision': p.mean(), 'recall': rec.mean(),
                           'f1': f1.mean(), 'support': int(sup.sum())})
    pd.DataFrame(stage_rows).to_csv(out_dir / 'per_stage_f1.csv', index=False)

    with open(out_dir / 'run_config.json', 'w') as f:
        json.dump({'dataset': args.dataset, 'data_path': args.data_path, 'subjects': args.subjects,
                   'n_folds': n_splits, 'n_subjects': int(len(np.unique(groups))), 'n_epochs': int(len(y)),
                   'n_channels': int(X.shape[1]), 'n_times': int(X.shape[2]), 'class_counts': {
                       int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
                   'bands': [list(b) for b in SCA_FBTS_BANDS], 'classifier': 'svm',
                   'temporal_smoothing': True, 'smoothing_window': 3, 'git_hash': git_hash,
                   'timestamp': ts}, f, indent=2)

    print("\nSummary (fold-mean accuracy):")
    show = res[~res['config'].str.startswith('all_')].sort_values('accuracy_mean', ascending=False)
    for _, row in show.iterrows():
        print(f"  {row['config']:<18s} acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"drop={row['accuracy_drop']:+.4f} mf1={row['macro_f1_mean']:.4f}")
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
