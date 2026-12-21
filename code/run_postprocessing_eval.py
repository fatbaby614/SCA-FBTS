"""Phase 2: separate evaluation of sequence-level post-processing (plan §3.3B).

Reads the epoch-level predictions saved by run_fair_baseline.py
(predictions/<algo>_seed<k>.npz) and applies, per recording:

  raw                epoch-level argmax (fair baseline, reference)
  smooth_generic     identical centered moving average (window w) for every model
  smooth_n1protected generic smoothing + the production N1-protection rule

so the gain of generic smoothing and of the N1-specific rule is reported
separately per model, instead of being bundled into SCA-FBTS only.

Usage:
  python code/run_postprocessing_eval.py \
      --run-dir results/phase2/fair_baseline/sleep_edf/<run_id>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from phase2_common import (FAIR_DISPLAY_NAMES, PUBLISHED_CONFIG_ALGOS,
                           compute_metrics, n1_protected_predictions,
                           per_subject_metrics, phase2_output_dir, record_segments,
                           save_json, smooth_proba_per_record, subject_ci_table,
                           timestamp)

CONDITIONS = ['raw', 'smooth_generic', 'smooth_n1protected']

CORE_METRIC_COLS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1',
                    'cohen_kappa'] + [f'stage_{s}_f1' for s in
                                      ('W', 'N1', 'N2', 'N3', 'REM')]


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 post-processing evaluation')
    p.add_argument('--run-dir', required=True,
                   help='fair-baseline run dir containing predictions/*.npz')
    p.add_argument('--smoothing-window', type=int, default=3)
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def fold_frame(z, fold):
    mask = z['fold'] == fold
    meta = pd.DataFrame({
        'subject': z['subject'][mask],
        'record_id': z['record_id'][mask],
    })
    return meta, z['y_true'][mask].astype(int), z['y_pred'][mask].astype(int), \
        z['proba'][mask].astype(float), z['classes'].astype(int)


def main():
    args = parse_args()
    cfg_path = os.path.join(args.run_dir, 'run_config.json')
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f'{cfg_path} not found; --run-dir must be a '
                                'fair-baseline run directory')
    import json
    with open(cfg_path, encoding='utf-8') as f:
        run_cfg = json.load(f)

    args.out_dir = args.output_dir or os.path.join(
        phase2_output_dir('postprocessing', run_cfg['dataset']), timestamp())
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'== Phase 2 post-processing == run_dir={args.run_dir} '
          f'window={args.smoothing_window}')

    npz_files = sorted(glob.glob(os.path.join(args.run_dir, 'predictions', '*.npz')))
    if not npz_files:
        raise FileNotFoundError('no prediction files found under '
                                f'{args.run_dir}/predictions')

    fold_rows, subj_rows = [], []
    for npz_path in npz_files:
        z = np.load(npz_path, allow_pickle=False)
        algo = str(z['algo'])
        seed = int(z['seed'])
        if algo in PUBLISHED_CONFIG_ALGOS:
            # This row already contains the published post-processing; the
            # conditions below would smooth it a second time.
            z.close()
            continue
        folds = sorted(set(z['fold'].tolist()))
        for fold in folds:
            meta, y_true, y_pred_raw, proba, classes = fold_frame(z, fold)
            proba_s = smooth_proba_per_record(proba, meta,
                                              window=args.smoothing_window)
            preds = {
                'raw': y_pred_raw,
                'smooth_generic': classes[np.argmax(proba_s, axis=1)],
                'smooth_n1protected': n1_protected_predictions(proba, proba_s, classes),
            }
            for cond in CONDITIONS:
                y_pred = preds[cond]
                fm = compute_metrics(y_true, y_pred, n_classes=len(classes))
                fm.update({'algo': algo, 'seed': seed, 'fold': int(fold),
                           'condition': cond,
                           'display_name': FAIR_DISPLAY_NAMES.get(algo, algo)})
                sdf = per_subject_metrics(meta, y_true, y_pred, n_classes=len(classes))
                sdf.insert(0, 'algo', algo)
                sdf.insert(1, 'seed', seed)
                sdf.insert(2, 'fold', int(fold))
                sdf.insert(3, 'condition', cond)
                fold_rows.append(fm)
                subj_rows.append(sdf)
        z.close()

    fold_df = pd.DataFrame(fold_rows)
    subj_df = pd.concat(subj_rows, ignore_index=True)
    fold_df.to_csv(os.path.join(args.out_dir, 'per_fold_metrics.csv'), index=False)
    subj_df.to_csv(os.path.join(args.out_dir, 'per_subject_metrics.csv'), index=False)

    metric_cols = [c for c in CORE_METRIC_COLS if c in fold_df.columns]
    summary = fold_df.groupby(['algo', 'condition'])[metric_cols].mean()
    summary['display_name'] = summary.index.get_level_values('algo').map(
        lambda a: FAIR_DISPLAY_NAMES.get(a, a))
    summary = summary.reset_index()

    # Deltas vs raw, mean over seeds/folds (generic smoothing vs N1 rule split).
    piv = {}
    for metric in ('accuracy', 'macro_f1', 'balanced_accuracy', 'stage_N1_f1',
                   'stage_REM_f1', 'stage_N2_f1', 'stage_N3_f1'):
        if metric not in fold_df.columns:
            continue
        wide = fold_df.pivot_table(index=['algo', 'seed', 'fold'], columns='condition',
                                   values=metric)
        for cond in ('smooth_generic', 'smooth_n1protected'):
            if cond in wide.columns and 'raw' in wide.columns:
                piv[f'delta_{metric}_{cond}'] = (wide[cond] - wide['raw']).groupby('algo').mean()
    delta_df = pd.DataFrame(piv).reset_index()
    delta_df.to_csv(os.path.join(args.out_dir, 'summary_deltas.csv'), index=False)
    summary.to_csv(os.path.join(args.out_dir, 'summary_mean_by_condition.csv'),
                   index=False)

    ci = {}
    for algo in subj_df['algo'].unique():
        ci[algo] = {}
        for cond in CONDITIONS:
            sub = subj_df[(subj_df['algo'] == algo) & (subj_df['condition'] == cond)]
            ci[algo][cond] = {
                'macro_f1': subject_ci_table(sub, 'macro_f1', group_col='seed',
                                             n_boot=args.n_boot),
                'accuracy': subject_ci_table(sub, 'accuracy', group_col='seed',
                                             n_boot=args.n_boot),
                'n1_f1': subject_ci_table(sub, 'stage_N1_f1', group_col='seed',
                                          n_boot=args.n_boot),
            }
    save_json(ci, os.path.join(args.out_dir, 'subject_ci.json'))

    save_json({
        'source_run_dir': args.run_dir,
        'smoothing_window': args.smoothing_window,
        'conditions': CONDITIONS,
        'n_boot': args.n_boot,
        'note': 'smoothing applied strictly within recordings; SCA-FBTS published '
                'config reference is available in the fair-baseline run itself',
    }, os.path.join(args.out_dir, 'run_config.json'))

    print(f'done -> {args.out_dir}')


if __name__ == '__main__':
    main()
