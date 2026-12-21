"""Phase 2: clinical sleep metrics as exploratory repeated-measures analysis
(plan §3.8).

Reads fair-baseline predictions and computes per-recording clinical metrics for
the true and predicted hypnograms (epoch duration 30 s):

  TST (h), SE (%), %N1..%REM (of TST), WASO (min), SOL (min)

then reports per algorithm and metric:

  * bias (predicted - true), 95% limits of agreement (mean +/- 1.96 SD);
  * Lin's concordance correlation coefficient (CCC), including WASO;
  * 95% CIs for bias, LoA bounds and CCC via a SUBJECT-CLUSTER bootstrap
    (all recordings of one subject are resampled together, so repeated nights
    of the same subject are never treated as independent observations);
  * per-recording values and per-subject means (averaged over seeds).

Usage:
  python code/run_clinical_repeated_measures.py \
      --run-dir results/phase2/fair_baseline/sleep_edf/<run_id> [--condition raw]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from phase2_common import (FAIR_DISPLAY_NAMES, PUBLISHED_CONFIG_ALGOS,
                           n1_protected_predictions, phase2_output_dir, save_json,
                           smooth_proba_per_record, timestamp)

EPOCH_S = 30.0
METRIC_KEYS = ['TST_h', 'SE_pct', 'N1_pct', 'N2_pct', 'N3_pct', 'REM_pct',
               'WASO_min', 'SOL_min']
SLEEP_LABELS = (1, 2, 3, 4)  # N1 N2 N3 REM (0 = W)


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 clinical metrics (exploratory)')
    p.add_argument('--run-dir', required=True,
                   help='fair-baseline run dir containing predictions/*.npz')
    p.add_argument('--condition', default='raw',
                   choices=['raw', 'smooth_generic', 'smooth_n1protected'])
    p.add_argument('--smoothing-window', type=int, default=3)
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=12345)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def hypnogram_metrics(seq):
    """Clinical metrics of a single 30 s-epoch hypnogram (int labels 0..4)."""
    seq = np.asarray(seq, dtype=int)
    n = len(seq)
    trt = n * EPOCH_S
    sleep_mask = np.isin(seq, SLEEP_LABELS)
    n_sleep = int(sleep_mask.sum())
    tst = n_sleep * EPOCH_S
    out = {
        'TST_h': tst / 3600.0,
        'SE_pct': 100.0 * tst / trt if trt > 0 else np.nan,
        'WASO_min': np.nan,
        'SOL_min': np.nan,
    }
    for i, stage in enumerate(['N1', 'N2', 'N3', 'REM']):
        out[f'{stage}_pct'] = (100.0 * np.sum(seq == i + 1) / n_sleep
                               if n_sleep > 0 else np.nan)
    if n_sleep > 0:
        idx = np.where(sleep_mask)[0]
        onset, last = idx[0], idx[-1]
        spt = (last - onset + 1) * EPOCH_S
        waso = spt - tst
        out['WASO_min'] = waso / 60.0
        out['SOL_min'] = onset * EPOCH_S / 60.0
    return out


def concordance_ccc(x, y):
    """Lin's CCC for paired vectors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return np.nan
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    cov = np.cov(x, y, ddof=1)[0, 1]
    denom = vx + vy + (mx - my) ** 2
    if denom == 0:
        return np.nan
    return float(2.0 * cov / denom)


def cluster_bootstrap(values_by_subject, n_boot, rng):
    """Bootstrap mean/LoA bounds over subjects (recordings stay clustered).

    values_by_subject: dict subject -> 1-D array of recording-level differences.
    Returns dict of bootstrap distributions: bias, loa_low, loa_high, sd.
    """
    subjects = list(values_by_subject.keys())
    biases, lows, highs, sds = [], [], [], []
    for _ in range(n_boot):
        pick = rng.choice(len(subjects), size=len(subjects), replace=True)
        pooled = np.concatenate([values_by_subject[subjects[i]] for i in pick])
        b = float(np.mean(pooled))
        s = float(np.std(pooled, ddof=1)) if len(pooled) > 1 else np.nan
        biases.append(b)
        sds.append(s)
        lows.append(b - 1.96 * s)
        highs.append(b + 1.96 * s)
    return {'bias': np.array(biases), 'loa_low': np.array(lows),
            'loa_high': np.array(highs), 'sd': np.array(sds)}


def main():
    args = parse_args()
    cfg_path = os.path.join(args.run_dir, 'run_config.json')
    with open(cfg_path, encoding='utf-8') as f:
        run_cfg = json.load(f)
    out_dir = args.output_dir or os.path.join(
        phase2_output_dir('clinical_repeated_measures', run_cfg['dataset']),
        timestamp())
    os.makedirs(out_dir, exist_ok=True)
    print(f'== Phase 2 clinical metrics == run_dir={args.run_dir} '
          f'condition={args.condition}')

    rng = np.random.default_rng(args.seed)
    npz_files = sorted(glob.glob(os.path.join(args.run_dir, 'predictions', '*.npz')))
    if not npz_files:
        raise FileNotFoundError('no prediction files found under '
                                f'{args.run_dir}/predictions')

    # rows: algo, seed, subject, record_id, metric, true, pred, diff
    rows = []
    for npz_path in npz_files:
        z = np.load(npz_path, allow_pickle=False)
        algo = str(z['algo'])
        seed = int(z['seed'])
        if algo in PUBLISHED_CONFIG_ALGOS:
            # The published configuration already contains the production
            # N1-protected smoother, so it has no epoch-level 'raw' condition
            # and must not be smoothed a second time.
            z.close()
            continue
        classes = z['classes'].astype(int)
        folds = sorted(set(z['fold'].tolist()))
        for fold in folds:
            mask = z['fold'] == fold
            meta = pd.DataFrame({'subject': z['subject'][mask],
                                 'record_id': z['record_id'][mask]})
            y_true = z['y_true'][mask].astype(int)
            if args.condition == 'raw':
                y_pred = z['y_pred'][mask].astype(int)
            else:
                proba = z['proba'][mask].astype(float)
                proba_s = smooth_proba_per_record(proba, meta,
                                                  window=args.smoothing_window)
                if args.condition == 'smooth_generic':
                    y_pred = classes[np.argmax(proba_s, axis=1)]
                else:
                    y_pred = n1_protected_predictions(proba, proba_s, classes)
            keys = list(zip(meta['subject'].tolist(), meta['record_id'].tolist()))
            starts = [0] + [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]] + [len(keys)]
            for si in range(len(starts) - 1):
                s, e = starts[si], starts[si + 1]
                subj, rec = keys[s]
                mt = hypnogram_metrics(y_true[s:e])
                mp = hypnogram_metrics(y_pred[s:e])
                for mkey in METRIC_KEYS:
                    rows.append({'algo': algo, 'seed': seed, 'subject': subj,
                                 'record_id': rec, 'metric': mkey,
                                 'true': mt[mkey], 'pred': mp[mkey],
                                 'diff': (mp[mkey] - mt[mkey])
                                 if not (np.isnan(mt[mkey]) or np.isnan(mp[mkey]))
                                 else np.nan})
        z.close()

    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(os.path.join(out_dir, 'clinical_per_recording.csv'), index=False)

    summary_rows = []
    for algo in rec_df['algo'].unique():
        for mkey in METRIC_KEYS:
            sub = rec_df[(rec_df['algo'] == algo) & (rec_df['metric'] == mkey)]
            # subject-level mean over seeds (recordings of a subject stay together)
            by_subject = {}
            for subj, g in sub.dropna(subset=['diff']).groupby('subject'):
                by_subject[subj] = g['diff'].to_numpy(dtype=float)
            if not by_subject:
                continue
            boot = cluster_bootstrap(by_subject, args.n_boot, rng)
            pooled = np.concatenate(list(by_subject.values()))
            # CCC on recording-level (true, pred), averaging pred over seeds
            cc = sub.dropna(subset=['true', 'pred']).groupby(['subject', 'record_id'])[
                ['true', 'pred']].mean()
            ccc_point = concordance_ccc(cc['true'].to_numpy(), cc['pred'].to_numpy())
            # bootstrap CCC: resample subjects, recompute CCC on their recordings
            rec_meta = sub.dropna(subset=['true', 'pred']).copy()
            subj_list = rec_meta['subject'].unique()
            ccc_boot = []
            for _ in range(args.n_boot):
                pick = rng.choice(len(subj_list), size=len(subj_list), replace=True)
                frames = [rec_meta[rec_meta['subject'] == subj_list[i]]
                          .groupby(['subject', 'record_id'])[['true', 'pred']].mean()
                          for i in pick]
                b = pd.concat(frames)
                ccc_boot.append(concordance_ccc(b['true'].to_numpy(),
                                                b['pred'].to_numpy()))
            ccc_boot = np.array(ccc_boot, dtype=float)
            ccc_boot = ccc_boot[~np.isnan(ccc_boot)]
            summary_rows.append({
                'algo': algo,
                'display_name': FAIR_DISPLAY_NAMES.get(algo, algo),
                'metric': mkey,
                'n_recordings': int(sub.dropna(subset=['diff'])
                                    .groupby(['subject', 'record_id']).ngroups),
                'n_subjects': len(by_subject),
                'true_mean': float(np.nanmean(sub['true'])),
                'pred_mean': float(np.nanmean(sub['pred'])),
                'bias': float(np.nanmean(pooled)),
                'bias_ci_low': float(np.percentile(boot['bias'], 2.5)),
                'bias_ci_high': float(np.percentile(boot['bias'], 97.5)),
                'loa_low': float(np.nanmean(boot['loa_low'])),
                'loa_low_ci_low': float(np.percentile(boot['loa_low'], 2.5)),
                'loa_low_ci_high': float(np.percentile(boot['loa_low'], 97.5)),
                'loa_high': float(np.nanmean(boot['loa_high'])),
                'loa_high_ci_low': float(np.percentile(boot['loa_high'], 2.5)),
                'loa_high_ci_high': float(np.percentile(boot['loa_high'], 97.5)),
                'ccc': ccc_point,
                'ccc_ci_low': float(np.percentile(ccc_boot, 2.5)) if len(ccc_boot) else np.nan,
                'ccc_ci_high': float(np.percentile(ccc_boot, 97.5)) if len(ccc_boot) else np.nan,
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, 'clinical_summary.csv'), index=False)

    save_json({
        'source_run_dir': args.run_dir,
        'condition': args.condition,
        'epoch_seconds': EPOCH_S,
        'metric_keys': METRIC_KEYS,
        'n_boot': args.n_boot,
        'bootstrap_seed': args.seed,
        'bootstrap_unit': 'subject (recordings of the same subject clustered)',
        'note': 'exploratory secondary analysis; small bias or high CCC does not '
                'imply individual-level agreement (plan §3.8); recordings with '
                'undefined metrics (e.g. zero predicted sleep) are excluded per '
                'metric and counted in n_recordings.',
    }, os.path.join(out_dir, 'run_config.json'))

    print(f'done -> {out_dir}')


if __name__ == '__main__':
    main()
