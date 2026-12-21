#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Realised-SNR measurement for the composite-noise injection (BRB check #3).

run_noise_robustness_experiment.py scales each noise component against the
signal power of its *current* input (add_noise_at_snr is applied three times
in sequence), so after the first two components are added the third is scaled
relative to clean+noise rather than to the clean signal alone; the realised
composite SNR therefore deviates from the nominal value.

This script reproduces the exact injection of that experiment (same loader,
same subject-wise GroupKFold splits and fold order, the very same
add_combined_noise_at_snr code, seeds RANDOM_STATE..+2 = 42/43/44 with
n_repeats=3) and measures the realised SNR per epoch and channel:

  signal = clean held-out epoch, noise = noisy - clean,
  SNR    = 10 * log10( mean(signal^2) / mean(noise^2) )

Outputs (into --out-dir, default results/common):
  noise_snr_measured_<timestamp>.csv   summary stats per (nominal SNR, seed)
                                       and pooled over seeds
  noise_snr_measured_<timestamp>.json  run metadata

Usage:
  python measure_noise_snr.py [--dataset sleep_edf] [--folds 5] \
      [--out-dir results/common]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config.algorithms_config import RANDOM_STATE, FS
import data_loader_sleep as data_loader
from run_noise_robustness_experiment import add_combined_noise_at_snr

# snr_map of the noise experiment: low/medium/high -> 20/10/5 dB
NOMINAL_SNRS = [20.0, 10.0, 5.0]
# n_repeats=3 in the original run (n_observations=15 = 5 folds x 3 repeats),
# seed = RANDOM_STATE + repeat_idx
SEEDS = [RANDOM_STATE + i for i in range(3)]


def distribution_stats(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {k: np.nan for k in
                ('mean', 'std', 'median', 'p05', 'p25', 'p75', 'p95',
                 'min', 'max')} | {'n': 0}
    return {
        'n': int(a.size),
        'mean': float(np.mean(a)),
        'std': float(np.std(a)),
        'median': float(np.median(a)),
        'p05': float(np.percentile(a, 5)),
        'p25': float(np.percentile(a, 25)),
        'p75': float(np.percentile(a, 75)),
        'p95': float(np.percentile(a, 95)),
        'min': float(np.min(a)),
        'max': float(np.max(a)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sleep_edf')
    ap.add_argument('--data-path',
                    default='/mnt/data1/home/tanhuang/datasets/'
                            'sleep-edf-database-expanded-1.0.0')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--out-dir', default='results/common')
    args = ap.parse_args()

    print('Loading dataset ...', flush=True)
    X, y, meta = data_loader.load_sleep_dataset(
        args.dataset, data_path=args.data_path)
    n_samples, n_channels, n_times = X.shape
    print(f'  samples={n_samples} channels={n_channels} times={n_times} '
          f'fs={FS}', flush=True)

    groups = meta['subject'].astype(str).to_numpy()
    splits = list(GroupKFold(n_splits=args.folds).split(X, y, groups))
    print(f'  subject-wise GroupKFold: {len(splits)} folds, '
          f'{len(np.unique(groups))} subjects', flush=True)

    # (nominal_snr, seed) -> list of per-epoch/channel SNR arrays (dB)
    collected = {}
    t0 = time.time()
    for fold_idx, (_train_idx, test_idx) in enumerate(splits):
        X_test = np.asarray(X[test_idx])
        ps = np.mean(X_test ** 2, axis=-1)          # clean signal power
        for snr in NOMINAL_SNRS:
            for seed in SEEDS:
                X_noisy = add_combined_noise_at_snr(X_test, FS, snr, seed=seed)
                noise = X_noisy - X_test
                pn = np.mean(noise ** 2, axis=-1)    # injected noise power
                with np.errstate(divide='ignore', invalid='ignore'):
                    snr_db = 10.0 * np.log10(ps / pn)
                collected.setdefault((snr, seed), []).append(
                    snr_db.ravel())
                del X_noisy, noise, snr_db
        print(f'  fold {fold_idx + 1}/{len(splits)} done '
              f'({time.time() - t0:.0f}s)', flush=True)
    del X

    rows = []
    for snr in NOMINAL_SNRS:
        pooled_parts = []
        for seed in SEEDS:
            a = np.concatenate(collected[(snr, seed)])
            rows.append({'snr_nominal_db': snr, 'seed': seed,
                         **distribution_stats(a)})
            pooled_parts.append(a)
        rows.append({'snr_nominal_db': snr, 'seed': 'pooled',
                     **distribution_stats(np.concatenate(pooled_parts))})

    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(args.out_dir, f'noise_snr_measured_{ts}.csv')
    df.to_csv(csv_path, index=False)

    meta_out = {
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': args.dataset,
        'data_path': args.data_path,
        'n_epochs_total': int(n_samples),
        'n_channels': int(n_channels),
        'n_times': int(n_times),
        'fs': int(FS),
        'folds': args.folds,
        'cv': 'subject-wise GroupKFold (same splits/order as '
              'run_noise_robustness_experiment.py)',
        'nominal_snrs_db': NOMINAL_SNRS,
        'seeds': SEEDS,
        'definition': 'signal = clean epoch, noise = noisy - clean, '
                      'SNR = 10*log10(mean(signal^2)/mean(noise^2)) '
                      'per epoch and channel',
        'injection': 'run_noise_robustness_experiment.add_combined_noise_at_snr '
                     '(powerline@SNR+3, emg@SNR+3, electrode@SNR; each scaled '
                     'against the current input power)',
    }
    json_path = os.path.join(args.out_dir, f'noise_snr_measured_{ts}.json')
    with open(json_path, 'w') as f:
        json.dump(meta_out, f, indent=1)

    print()
    print(df.to_string(index=False))
    print(f'\nwritten: {csv_path}\nwritten: {json_path}')


if __name__ == '__main__':
    main()
