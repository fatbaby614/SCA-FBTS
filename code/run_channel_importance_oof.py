#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Channel importance analysis (leave-one-channel-out + single-channel) for
SCA-FBTS with out-of-fold (OOF) prediction saving and per-stage F1.

Same model and subject-wise GroupKFold as run_channel_importance_analysis.py,
plus OOF storage so that W/N1/N2/N3/REM F1 can be tabulated afterwards.

Usage:
    python run_channel_importance_oof.py --dataset sleep_edf --subjects 0~77 --n-folds 5
    python run_channel_importance_oof.py --dataset isruc   --subjects 1~40 --n-channels 2
    python run_channel_importance_oof.py --dataset isruc   --subjects 1~40 --n-channels 6
    python run_channel_importance_oof.py --dataset dreams  --subjects all
"""

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

import data_loader_sleep as data_loader
from run_channel_importance_analysis import SCAFBTSChannelAnalysis

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
LABELS = [0, 1, 2, 3, 4]

CHANNEL_NAMES = {
    'sleep_edf': ['EEG Fpz-Cz', 'EEG Pz-Oz'],
    'isruc': ['F3-A2', 'F4-A1', 'C3-A2', 'C4-A1', 'O1-A2', 'O2-A1'],
    'dreams': ['FP1-A2', 'CZ-A1'],
}


def parse_subjects(text):
    if text.lower() == 'all':
        return None
    if '~' in text:
        start, end = text.split('~')
        return list(range(int(start), int(end) + 1))
    return [int(x) for x in text.split(',')]


def load_data(dataset, data_path, subjects, n_channels):
    if dataset == 'sleep_edf':
        return data_loader.load_sleep_edf(data_path=data_path, subjects=subjects, select_n_channels=n_channels)
    if dataset == 'isruc':
        return data_loader.load_isruc_sleep(data_path=data_path, subjects=subjects, select_n_channels=n_channels)
    if dataset == 'dreams':
        return data_loader.load_dreams_sleep(data_path=data_path, subjects=subjects, select_n_channels=n_channels,
                                             database='patients')
    raise ValueError(f"Unknown dataset: {dataset}")


def run_config(X, y, groups, splits, active_channels, tag, out_dir, results, fold_rows):
    n = len(y)
    y_true = np.full(n, -1, dtype=np.int64)
    y_pred = np.full(n, -1, dtype=np.int64)
    fold_id = np.full(n, -1, dtype=np.int64)
    accs, f1s, kappas = [], [], []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        model = SCAFBTSChannelAnalysis(active_channels=active_channels)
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
    ap = argparse.ArgumentParser(description='Channel importance analysis with OOF saving')
    ap.add_argument('--dataset', type=str, required=True, choices=['sleep_edf', 'isruc', 'dreams'])
    ap.add_argument('--data-path', type=str, default=default_data)
    ap.add_argument('--n-folds', type=int, default=5)
    ap.add_argument('--subjects', type=str, default='all')
    ap.add_argument('--n-channels', type=int, default=None,
                    help="select_n_channels passed to the loader (default: the main-run montage of each database)")
    ap.add_argument('--output-dir', type=str, default='results/common/channel_analysis_oof')
    args = ap.parse_args()

    n_ch = args.n_channels
    if n_ch is None:
        n_ch = {'sleep_edf': 2, 'isruc': 2, 'dreams': 2}[args.dataset]
    subjects = parse_subjects(args.subjects)
    try:
        git_hash = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT.parent,
                                           stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_hash = 'unknown'
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / args.dataset / f'{n_ch}ch' / ts
    (out_dir / 'oof').mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Channel importance analysis with OOF saving | dataset={args.dataset} | subjects={subjects} | "
          f"n_channels={n_ch}")
    print("=" * 80)
    X, y, meta = load_data(args.dataset, args.data_path, subjects, n_ch)
    y = np.asarray(y).astype(np.int64)
    groups = meta['subject'].astype(str).to_numpy()
    n_channels = X.shape[1]
    channel_names = CHANNEL_NAMES[args.dataset][:n_channels]
    if 'channel' in meta.columns:
        # the loader records the picked channel names; use them when available
        try:
            picked = list(meta['channel'].unique())
            if len(picked) == n_channels:
                channel_names = picked
        except Exception:
            pass
    print(f"Data loaded: {X.shape[0]} epochs, {n_channels} channels {channel_names}, {X.shape[2]} samples, "
          f"{len(np.unique(groups))} subjects, classes={np.unique(y)}", flush=True)

    n_splits = min(args.n_folds, len(np.unique(groups)))
    splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    print(f"Subject-wise GroupKFold, {n_splits} folds; fold sizes={[len(t) for _, t in splits]}", flush=True)

    results, fold_rows = [], []
    print("\n[Baseline] all channels", flush=True)
    baseline_acc = run_config(X, y, groups, splits, None, 'all_channels', out_dir, results, fold_rows)
    print(f"  baseline fold-mean accuracy = {baseline_acc:.4f}", flush=True)

    print("\n[Ablation] leave-one-channel-out", flush=True)
    for c in range(n_channels):
        active = [i for i in range(n_channels) if i != c]
        run_config(X, y, groups, splits, active, f'no_{c}', out_dir, results, fold_rows)
    if n_channels > 1:
        print("\n[Single channel]", flush=True)
        for c in range(n_channels):
            run_config(X, y, groups, splits, [c], f'only_{c}', out_dir, results, fold_rows)

    res = pd.DataFrame(results)
    res['channel_removed'] = res['config'].str.replace('^no_', '', regex=True).where(
        res['config'].str.startswith('no_'), None)
    res['channel_index'] = pd.to_numeric(res['channel_removed'], errors='coerce')
    res['channel_removed'] = res['channel_index'].apply(
        lambda i: channel_names[int(i)] if pd.notna(i) else None)
    only_mask = res['config'].str.startswith('only_')
    res.loc[only_mask, 'channel_index'] = res.loc[only_mask, 'config'].str.replace('only_', '', regex=False).astype(int)
    res.loc[only_mask, 'channel_removed'] = res.loc[only_mask, 'channel_index'].apply(
        lambda i: channel_names[int(i)] + ' (only)')
    res['baseline_accuracy'] = baseline_acc
    res['accuracy_drop'] = baseline_acc - res['accuracy_mean']
    res['importance_percent'] = res['accuracy_drop'] / baseline_acc * 100
    cols = ['channel_removed', 'channel_index', 'accuracy_mean', 'accuracy_std', 'baseline_accuracy',
            'accuracy_drop', 'importance_percent', 'macro_f1_mean', 'macro_f1_std', 'kappa_mean', 'config']
    res[cols].to_csv(out_dir / 'channel_importance_results.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / 'fold_accuracies.csv', index=False)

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
                   'select_n_channels': n_ch, 'channel_names': list(map(str, channel_names)),
                   'n_folds': n_splits, 'n_subjects': int(len(np.unique(groups))), 'n_epochs': int(len(y)),
                   'class_counts': {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
                   'classifier': 'svm', 'temporal_smoothing': True, 'smoothing_window': 3,
                   'git_hash': git_hash, 'timestamp': ts}, f, indent=2)

    print("\nSummary (fold-mean accuracy):")
    for _, row in res.iterrows():
        print(f"  {str(row['config']):<14s} acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"drop={row['accuracy_drop']:+.4f} mf1={row['macro_f1_mean']:.4f}")
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
