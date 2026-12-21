"""Quantify the two temporal-smoothing paths used in the manuscript.

Main evaluation (evaluate_sleep + FilterBankTangentSpace.predict) calls
model.predict once on the WHOLE subject-wise test fold, so the moving-average
smoothing (plus the N1 rescue) runs across record boundaries that happen to
sit in the same fold.

Ablation (run_ablation_matrix) applies the same smoother PER RECORD via
phase2_common.smooth_proba_per_record.

Both paths round to the same fold-mean metrics, but individual epoch votes
near night boundaries can differ. This script trains SCA-FBTS exactly as the
main evaluation does, then re-derives both prediction sets from the SAME raw
probabilities and reports:
  - how many epoch predictions differ between the two paths
  - how many of those differences lie within `window` epochs of a record edge
  - accuracy / macro-F1 / kappa under each path (fold-mean and pooled)

Usage (workstation, data required):
    python code/quantify_smoothing_paths.py \
        --data-path /mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0

Outputs:
    results/common/smoothing_path_audit_<ts>.csv   (per fold)
    results/common/smoothing_path_audit_<ts>.json  (summary)
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from config.algorithms_config import FS
from algorithms_collection import get_algorithm
from phase2_common import (compute_metrics, load_dataset,
                           n1_protected_predictions, record_segments,
                           smooth_proba_per_record, build_cv_splits)


def parse_args():
    p = argparse.ArgumentParser(description='Smoothing-path audit (fold-level vs per-record)')
    p.add_argument('--data-path', type=str, required=True)
    p.add_argument('--dataset', type=str, default='sleep_edf',
                   choices=['sleep_edf', 'isruc', 'dreams'])
    p.add_argument('--subjects', type=int, default=None,
                   help='first n subjects (None = loader default / paper protocol)')
    p.add_argument('--algorithm', type=str, default='SCA-FBTS')
    p.add_argument('--window', type=int, default=3)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--output-dir', type=str, default=None)
    return p.parse_args()


def raw_proba(model, X):
    """Raw (unsmoothed) probabilities with canonical 0..4 columns."""
    flag = getattr(model, 'temporal_smoothing', None)
    try:
        if flag is not None:
            model.temporal_smoothing = False
        proba = np.asarray(model.predict_proba(X), dtype=float)
    finally:
        if flag is not None:
            model.temporal_smoothing = flag
    # SVC emits one column per training class; re-index onto 0..4.
    classes = np.asarray(getattr(model, 'classes_', np.arange(proba.shape[1])))
    out = np.zeros((proba.shape[0], 5), dtype=float)
    for col, c in enumerate(classes):
        out[:, int(c)] = proba[:, col]
    return out


def main():
    args = parse_args()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'results', 'common')
    os.makedirs(out_dir, exist_ok=True)

    X, y, meta = load_dataset(args.dataset, data_path=args.data_path,
                              subjects=args.subjects)
    print(f'loaded {len(y)} epochs, {meta["subject"].nunique()} subjects, X {X.shape}')
    splits = build_cv_splits(meta, args.n_splits)
    print(f'{len(splits)} subject-wise folds')

    rows = []
    for fold_id, (train_idx, test_idx) in enumerate(splits):
        model = get_algorithm(args.algorithm, X.shape[1], X.shape[2], 5, fs=FS)
        model.fit(X[train_idx], y[train_idx])

        # Path A: production main evaluation (fold-level smoothing inside predict)
        pred_a = np.asarray(model.predict(X[test_idx]))

        # Shared raw probabilities for both paths
        proba_raw = raw_proba(model, X[test_idx])
        meta_test = meta.iloc[test_idx].reset_index(drop=True)

        # Path B: ablation convention (per-record smoothing + N1 protection)
        proba_rec = smooth_proba_per_record(proba_raw, meta_test, window=args.window)
        pred_b = n1_protected_predictions(proba_raw, proba_rec, np.arange(5))

        y_te = np.asarray(y[test_idx])
        changed = np.where(pred_a != pred_b)[0]

        # distance (in epochs) of each changed vote to the nearest record edge
        segments = record_segments(meta_test)
        edges = sorted({s for s, _ in segments} | {e for _, e in segments})
        near_edge = 0
        for i in changed:
            dist = min(min(abs(i - e), len(pred_a)) for e in edges)
            if dist <= args.window:
                near_edge += 1

        ma, mb = compute_metrics(y_te, pred_a, 5), compute_metrics(y_te, pred_b, 5)
        rows.append({
            'fold': fold_id, 'n_test': len(y_te),
            'n_changed': int(len(changed)),
            'n_changed_near_record_edge': int(near_edge),
            'changed_subjects': int(meta_test.iloc[changed]['subject'].nunique()) if len(changed) else 0,
            'acc_foldlevel': ma['accuracy'], 'acc_per_record': mb['accuracy'],
            'macro_f1_foldlevel': ma['macro_f1'], 'macro_f1_per_record': mb['macro_f1'],
            'kappa_foldlevel': ma['cohen_kappa'], 'kappa_per_record': mb['cohen_kappa'],
        })
        print(f"-- fold {fold_id}: changed={len(changed)} (near edge {near_edge}) "
              f"acc {ma['accuracy']:.4f} vs {mb['accuracy']:.4f} "
              f"f1 {ma['macro_f1']:.4f} vs {mb['macro_f1']:.4f}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, f'smoothing_path_audit_{args.dataset}_{ts}.csv')
    df.to_csv(csv_path, index=False)

    summary = {
        'generated_at': datetime.now().isoformat(),
        'dataset': args.dataset, 'algorithm': args.algorithm,
        'window': args.window, 'n_folds': len(df),
        'total_test_epochs': int(df['n_test'].sum()),
        'total_changed_predictions': int(df['n_changed'].sum()),
        'total_changed_near_record_edge': int(df['n_changed_near_record_edge'].sum()),
        'pct_changed': float(df['n_changed'].sum() / df['n_test'].sum() * 100),
        'fold_mean_acc_foldlevel': float(df['acc_foldlevel'].mean()),
        'fold_mean_acc_per_record': float(df['acc_per_record'].mean()),
        'fold_mean_macro_f1_foldlevel': float(df['macro_f1_foldlevel'].mean()),
        'fold_mean_macro_f1_per_record': float(df['macro_f1_per_record'].mean()),
        'fold_mean_kappa_foldlevel': float(df['kappa_foldlevel'].mean()),
        'fold_mean_kappa_per_record': float(df['kappa_per_record'].mean()),
        'csv': csv_path,
    }
    json_path = os.path.join(out_dir, f'smoothing_path_audit_{args.dataset}_{ts}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f'saved -> {csv_path}\nsaved -> {json_path}')


if __name__ == '__main__':
    main()
