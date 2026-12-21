#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Subject-paired ablation contrasts D-B and D-C (BRB pre-submission check #2).

The manuscript's ablation table reports fold-mean differences between arm D
(eight-band tangent space) and arms B (per-band covariance, Euclidean) /
C (per-band band power). The reviewer checklist requires the subject-paired
view as well:

  * per-recording metrics are merged across the two nights of a subject with
    an n_epochs-weighted mean (for accuracy this equals pooling all held-out
    epochs of that subject; the rule is recorded in the JSON output);
  * paired difference delta = metric_D - metric_B (and D - C) per subject,
    with a percentile bootstrap 95% CI (10000 resamples of subjects,
    seed 12345 -- the same procedure as phase2_common.subject_ci_table);
  * the fold-mean difference from per_fold_metrics.csv is reported alongside
    so the two estimands (subject-paired vs fold-mean) stay explicitly
    distinct.

Reads : <run-dir>/per_subject_metrics.csv, <run-dir>/per_fold_metrics.csv
Writes: <run-dir>/paired_contrasts_BC_to_D.csv
        <run-dir>/paired_contrasts_BC_to_D_per_subject.csv
        <run-dir>/paired_contrasts_BC_to_D.json

Usage:
  python paired_ablation_contrasts.py --run-dir \
      results/phase2/ablation_matrix/sleep_edf/20261123_093953
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from phase2_common import subject_bootstrap_ci

METRICS = ['accuracy', 'macro_f1', 'cohen_kappa']
CONTRASTS = [('D', 'B'), ('D', 'C')]
N_BOOT = 10000
BOOT_SEED = 12345


def merge_nights(per_subject):
    """One row per (variant, subject) via n_epochs-weighted mean over records."""
    rows = []
    for (variant, subj), g in per_subject.groupby(['variant', 'subject'], sort=True):
        w = g['n_epochs'].to_numpy(dtype=float)
        row = {
            'variant': variant,
            'subject': subj,
            'n_records': int(len(g)),
            'n_epochs': int(w.sum()),
        }
        for m in METRICS:
            row[m] = float(np.average(g[m].to_numpy(dtype=float), weights=w))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    args = ap.parse_args()

    ps_path = os.path.join(args.run_dir, 'per_subject_metrics.csv')
    pf_path = os.path.join(args.run_dir, 'per_fold_metrics.csv')
    ps = pd.read_csv(ps_path)
    pf = pd.read_csv(pf_path)

    subj = merge_nights(ps)
    records_per_subject = subj[subj['variant'] == 'D']['n_records']
    print(f"subjects={subj['subject'].nunique()}  "
          f"records/subject: 1 night={int((records_per_subject == 1).sum())}, "
          f"2 nights={int((records_per_subject == 2).sum())}")

    summary_rows, per_subject_rows = [], []
    for hi, lo in CONTRASTS:
        for m in METRICS:
            piv = subj.pivot(index='subject', columns='variant', values=m)
            piv = piv.dropna(subset=[hi, lo])
            d = (piv[hi] - piv[lo]).to_numpy(dtype=float)
            point, ci_lo, ci_hi = subject_bootstrap_ci(
                d, n_boot=N_BOOT, seed=BOOT_SEED)
            summary_rows.append({
                'contrast': f'{hi}-{lo}',
                'estimand': 'subject_paired',
                'metric': m,
                'n': int(len(d)),
                'delta_mean': point,
                'ci_low': ci_lo,
                'ci_high': ci_hi,
                'delta_median': float(np.median(d)),
                'n_positive': int((d > 0).sum()),
                'n_negative': int((d < 0).sum()),
            })
            for s, v_hi, v_lo in zip(piv.index, piv[hi], piv[lo]):
                per_subject_rows.append({
                    'contrast': f'{hi}-{lo}', 'metric': m, 'subject': s,
                    f'metric_{hi}': v_hi, f'metric_{lo}': v_lo,
                    'delta': v_hi - v_lo,
                })

            # fold-mean estimand (what the manuscript table reports)
            fm = pf.groupby('variant')[m].mean()
            summary_rows.append({
                'contrast': f'{hi}-{lo}',
                'estimand': 'fold_mean',
                'metric': m,
                'n': int(pf['fold'].nunique()),
                'delta_mean': float(fm[hi] - fm[lo]),
                'ci_low': np.nan,
                'ci_high': np.nan,
                'delta_median': np.nan,
                'n_positive': np.nan,
                'n_negative': np.nan,
            })

    out = pd.DataFrame(summary_rows)
    out['delta_mean_pp'] = out['delta_mean'] * 100.0
    out['ci_low_pp'] = out['ci_low'] * 100.0
    out['ci_high_pp'] = out['ci_high'] * 100.0

    csv_path = os.path.join(args.run_dir, 'paired_contrasts_BC_to_D.csv')
    out.to_csv(csv_path, index=False)
    ps_csv = os.path.join(args.run_dir, 'paired_contrasts_BC_to_D_per_subject.csv')
    pd.DataFrame(per_subject_rows).to_csv(ps_csv, index=False)

    meta = {
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'source_per_subject': os.path.abspath(ps_path),
        'source_per_fold': os.path.abspath(pf_path),
        'contrasts': [f'{h}-{l}' for h, l in CONTRASTS],
        'metrics': METRICS,
        'night_merge_rule': (
            'n_epochs-weighted mean over the recordings of a subject; '
            'for accuracy this equals pooling all held-out epochs of the '
            'subject. A subject with one night simply contributes that '
            'recording.'),
        'subject_ci': f'percentile bootstrap, n_boot={N_BOOT}, seed={BOOT_SEED} '
                      '(phase2_common.subject_bootstrap_ci)',
        'estimands': {
            'subject_paired': 'mean over subjects of per-subject delta (D - B/C)',
            'fold_mean': 'mean over folds of variant metric, then D - B/C '
                         '(the estimand of the manuscript ablation table)',
        },
        'n_subjects': int(subj['subject'].nunique()),
    }
    json_path = os.path.join(args.run_dir, 'paired_contrasts_BC_to_D.json')
    with open(json_path, 'w') as f:
        json.dump(meta, f, indent=1)

    print()
    print(out[['contrast', 'estimand', 'metric', 'n', 'delta_mean_pp',
               'ci_low_pp', 'ci_high_pp', 'n_positive', 'n_negative']]
          .to_string(index=False))
    print(f"\nwritten: {csv_path}\nwritten: {ps_csv}\nwritten: {json_path}")


if __name__ == '__main__':
    main()
