"""Phase 2: fair epoch-level baseline comparison with pre-registered seeds.

Implements plan §3.3A: all models output epoch-level predictions only (no
temporal smoothing); class weighting is a single explicit switch applied to
every model that supports it; deep models run over >=5 pre-registered seeds;
statistics use subjects as the unit (subject-level bootstrap 95% CIs).

Outputs (results/phase2/fair_baseline/<dataset>/<run_id>/):
  per_fold_metrics.csv      one row per (algo, seed, fold)
  per_subject_metrics.csv   one row per (algo, seed, subject, record)
  summary_mean_std.csv      mean/SD over seeds and folds
  subject_ci.json           subject-level bootstrap 95% CIs (per algo)
  predictions/<algo>_seed<k>.npz  per-fold y_true/y_pred/proba (for
                            run_postprocessing_eval.py and clinical analyses)
  run_config.json           full protocol configuration

Example:
  python code/run_fair_baseline.py --dataset sleep_edf --quick
  python code/run_fair_baseline.py --dataset sleep_edf --class-weight balanced
"""
import argparse
import os

import numpy as np
import pandas as pd

from config.algorithms_config import FS
from phase2_common import (CANONICAL_N_CLASSES, DEEP_MODEL_KEYS, DEEP_SEEDS,
                           CLASSICAL_SEED, FAIR_DISPLAY_NAMES,
                           PUBLISHED_CONFIG_ALGOS, build_cv_splits,
                           canonicalize_proba, compute_metrics,
                           load_dataset, mean_std_summary, per_subject_metrics,
                           phase2_output_dir, save_json, save_predictions_npz,
                           subject_ci_table, timestamp)
from phase2_models import make_fair_model

DEFAULT_ALGOS = ['HandcraftedFeatures', 'RiemannBroadband', 'MDM',
                 'DeepSleepNet', 'TinySleepNet', 'SSC-SleepNet',
                 'SCA-FBTS-epoch', 'SCA-FBTS-full']

CORE_METRIC_COLS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1',
                    'cohen_kappa'] + [f'stage_{s}_f1' for s in
                                      ('W', 'N1', 'N2', 'N3', 'REM')]


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 fair epoch-level baselines')
    p.add_argument('--dataset', required=True, choices=['sleep_edf', 'isruc', 'dreams'])
    p.add_argument('--data-path', default=None)
    p.add_argument('--subjects', type=int, default=None,
                   help='first N subjects only (default: all)')
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--class-weight', choices=['none', 'balanced'], default='none')
    p.add_argument('--algorithms', nargs='*', default=DEFAULT_ALGOS)
    p.add_argument('--k-features', type=int, default=100)
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--deep-seeds', nargs='*', type=int, default=DEEP_SEEDS)
    p.add_argument('--no-save-proba', action='store_true')
    p.add_argument('--quick', action='store_true',
                   help='smoke test: 3 subjects, 3 folds, 1 seed, 2 epochs (deep)')
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def seeds_for(algo, deep_seeds, class_weight):
    if algo in DEEP_MODEL_KEYS:
        return list(deep_seeds)
    # classical models: single fixed seed (documented, never selected)
    return [CLASSICAL_SEED]


def deep_epochs(quick):
    return 2 if quick else None


def onehot_proba(y_pred, classes):
    proba = np.zeros((len(y_pred), len(classes)), dtype=float)
    for i, c in enumerate(classes):
        proba[y_pred == c, i] = 1.0
    return proba


def run_fold(algo, seed, fold_id, train_idx, test_idx, X, y, meta, args):
    n_ch, n_times = X.shape[1], X.shape[2]
    n_classes = int(max(y.max(), 4)) + 1
    model = make_fair_model(algo, n_ch, n_times, n_classes=n_classes, fs=FS,
                            class_weight=args.class_weight, seed=seed,
                            k_features=args.k_features)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test = X[test_idx]
    fit_kwargs = {}
    if algo in DEEP_MODEL_KEYS and args.quick:
        fit_kwargs['epochs'] = 2
    model.fit(X_train, y_train, **fit_kwargs)

    y_pred_model = np.asarray(model.predict(X_test))
    model_classes = np.asarray(model.classes_)
    if hasattr(model, 'predict_proba'):
        raw_proba = np.asarray(model.predict_proba(X_test), dtype=float)
    else:
        raw_proba = onehot_proba(y_pred_model, model_classes)
    # Re-index onto the canonical 0..4 stage axis: deep nets emit one column
    # per stage, sklearn-style estimators only one column per stage present
    # in the training fold. Without this, classes[np.argmax(proba)] silently
    # maps to the wrong stage and stage-wise metrics are incomparable.
    proba = canonicalize_proba(raw_proba, model_classes,
                               n_classes=CANONICAL_N_CLASSES)
    # The canonical stage axis is the label space of every model.
    classes = np.arange(CANONICAL_N_CLASSES)
    # Single epoch-level decision rule for all models: the prediction is the
    # argmax of the model's own probability vector. This matches production
    # for the deep models and for SCA-FBTS (whose published path also takes
    # argmax over probabilities), whereas the native SVC decision-function
    # argmax disagrees with proba-argmax for ~3% of epochs -- which would
    # otherwise leak into the smoothing-gain deltas computed downstream.
    y_pred = classes[np.argmax(proba, axis=1)]

    meta_test = meta.iloc[test_idx].reset_index(drop=True)
    fold_metrics = compute_metrics(y[test_idx], y_pred, n_classes=5)
    subj_df = per_subject_metrics(meta_test, y[test_idx], y_pred, n_classes=5)

    npz_path = None
    if not args.no_save_proba:
        pred_dir = os.path.join(args.out_dir, 'predictions')
        os.makedirs(pred_dir, exist_ok=True)
        npz_path = os.path.join(pred_dir, f'{algo}_seed{seed}.npz')
        existing = np.load(npz_path) if os.path.exists(npz_path) else None
        save_fold_predictions(npz_path, existing, meta_test, y[test_idx], y_pred,
                              proba, classes, fold_id, algo, seed)

    return fold_metrics, subj_df


def save_fold_predictions(npz_path, existing, meta_test, y_true, y_pred, proba,
                          classes, fold, algo, seed):
    """Accumulate folds of the same (algo, seed) into one npz file."""
    fold_data = {
        'y_true': y_true.astype(np.int16),
        'y_pred': y_pred.astype(np.int16),
        'proba': proba.astype(np.float32),
        'subject': np.asarray(meta_test['subject'].tolist()),
        'record_id': (np.asarray(meta_test['record_id'].tolist())
                      if 'record_id' in meta_test
                      else np.zeros(len(y_true), dtype=int)),
    }
    from phase2_common import save_predictions_npz
    if existing is None:
        save_predictions_npz(npz_path, meta_test, y_true, y_pred, proba, classes,
                             fold, algo, seed)
        return
    data = {k: existing[k] for k in existing.files}
    existing.close()
    for k, v in fold_data.items():
        data[k] = np.concatenate([data[k], v]) if k in data else v
    # 'fold' is stored per epoch (see save_predictions_npz), so the existing
    # value is an array of the same length as the accumulated predictions.
    data['fold'] = np.concatenate([data['fold'],
                                   np.full(len(y_true), fold, dtype=np.int16)])
    data['classes'] = classes.astype(np.int16)
    data['algo'] = np.str_(algo)
    data['seed'] = np.int16(seed)
    np.savez_compressed(npz_path, **data)


def main():
    args = parse_args()
    if args.quick:
        args.subjects = 3
        args.n_splits = min(args.n_splits, 3)
        args.deep_seeds = [42]
        args.n_boot = 200
    args.out_dir = args.output_dir or os.path.join(
        phase2_output_dir('fair_baseline', args.dataset), timestamp())
    os.makedirs(args.out_dir, exist_ok=True)

    print(f'== Phase 2 fair baseline == dataset={args.dataset} '
          f'class_weight={args.class_weight} quick={args.quick}')
    X, y, meta = load_dataset(args.dataset, data_path=args.data_path,
                              subjects=args.subjects)
    print(f'loaded {len(y)} epochs, {meta["subject"].nunique()} subjects, '
          f'X {X.shape}')

    splits = build_cv_splits(meta, args.n_splits)
    print(f'{len(splits)} subject-wise folds')

    fold_rows, subj_rows = [], []
    for algo in args.algorithms:
        for seed in seeds_for(algo, args.deep_seeds, args.class_weight):
            for fold_id, (train_idx, test_idx) in enumerate(splits):
                print(f'[{algo} seed={seed} fold={fold_id}] '
                      f'train={len(train_idx)} test={len(test_idx)}')
                fm, sdf = run_fold(algo, seed, fold_id, train_idx, test_idx,
                                   X, y, meta, args)
                fm.update({'algo': algo, 'display_name': FAIR_DISPLAY_NAMES.get(algo, algo),
                           'seed': seed, 'fold': fold_id})
                sdf.insert(0, 'algo', algo)
                sdf.insert(1, 'seed', seed)
                sdf.insert(2, 'fold', fold_id)
                fold_rows.append(fm)
                subj_rows.append(sdf)

    fold_df = pd.DataFrame(fold_rows)
    subj_df = pd.concat(subj_rows, ignore_index=True)

    fold_df.to_csv(os.path.join(args.out_dir, 'per_fold_metrics.csv'), index=False)
    subj_df.to_csv(os.path.join(args.out_dir, 'per_subject_metrics.csv'), index=False)

    metric_cols = [c for c in CORE_METRIC_COLS if c in fold_df.columns]
    summary = mean_std_summary(fold_df, metric_cols, ['algo', 'display_name'])
    summary['display_name'] = summary['algo'].map(lambda a: FAIR_DISPLAY_NAMES.get(a, a))
    summary.to_csv(os.path.join(args.out_dir, 'summary_mean_std.csv'), index=False)

    # Subject-level bootstrap CI: average out-of-fold metrics over seeds first,
    # so each subject contributes exactly one value per algo (plan §3.4/§3.9).
    ci = {}
    for algo in subj_df['algo'].unique():
        sub = subj_df[subj_df['algo'] == algo]
        ci[algo] = {
            'display_name': FAIR_DISPLAY_NAMES.get(algo, algo),
            'macro_f1': subject_ci_table(sub, 'macro_f1', group_col='seed',
                                         n_boot=args.n_boot),
            'accuracy': subject_ci_table(sub, 'accuracy', group_col='seed',
                                         n_boot=args.n_boot),
            'n1_f1': subject_ci_table(sub, 'stage_N1_f1', group_col='seed',
                                      n_boot=args.n_boot),
            'rem_f1': subject_ci_table(sub, 'stage_REM_f1', group_col='seed',
                                       n_boot=args.n_boot),
        }
    save_json(ci, os.path.join(args.out_dir, 'subject_ci.json'))

    save_json({
        'dataset': args.dataset,
        'class_weight': args.class_weight,
        'algorithms': args.algorithms,
        'deep_seeds': args.deep_seeds,
        'classical_seed': CLASSICAL_SEED,
        'n_splits': len(splits),
        'subjects': int(meta['subject'].nunique()),
        'n_epochs': int(len(y)),
        'k_features': args.k_features,
        'protocol': 'epoch-level, no temporal smoothing (plan §3.3A)',
        'decision_rule': 'argmax over the model probability vector, '
                         're-indexed onto the canonical 0..4 stage axis',
        'published_config_reference_algos': sorted(PUBLISHED_CONFIG_ALGOS),
        'n_boot': args.n_boot,
        'quick': bool(args.quick),
    }, os.path.join(args.out_dir, 'run_config.json'))

    print(f'done -> {args.out_dir}')


if __name__ == '__main__':
    main()
