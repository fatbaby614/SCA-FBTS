#!/usr/bin/env python
"""
Clinical sleep metrics from out-of-fold hypnograms.

The OOF predictions saved by generate_hypnogram_oof.py are held-out by
construction, so hypnogram-level metrics derived from them carry the same
protocol as the epoch-level results in the manuscript.

Metrics follow the AASM conventions:
  TST  total sleep time, i.e. N1 + N2 + N3 + REM
  SE   sleep efficiency = TST / TRT, where TRT is the analysed recording time
  WASO wake after sleep onset; sleep onset is the first scored sleep epoch
  %N1..%REM  stage share of TST

Because the Sleep-EDF loader trims long wake stretches from both ends of every
recording, TRT here is the analysed (trimmed) recording time, not the full
lights-off-to-lights-on interval. Absolute SE and WASO are therefore not
directly comparable with values reported for full-night clinical PSG; the
model-versus-manual comparison is unaffected because both sides use the same
epochs.

Usage:
    python clinical_metrics_oof.py --results-dir ../results \
        --night-splits night_epoch_counts.csv \
        --output-dir ../results/clinical_metrics
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Display names must match the manuscript tables.
ALGO_DISPLAY_NAMES = {
    'SCA-FBTS': 'SCA-FBTS',
    'TinySleepNet': 'TinySleepNet',
    'DeepSleepNet': 'DeepSleepNet',
    'SSC-SleepNet': 'SSC-SleepNet',
}

STAGE_LABELS = ['N1', 'N2', 'N3', 'REM']
EPOCH_SECONDS = 30
METRIC_ORDER = ['TST', 'SE', 'WASO', 'N1', 'N2', 'N3', 'REM']
METRIC_AXES = ['TST (h)', 'SE (%)', 'WASO (h)',
               'N1 (% of TST)', 'N2 (% of TST)', 'N3 (% of TST)', 'REM (% of TST)']


def load_night_splits(path):
    """subject -> {night: n_epochs}. The file must come from the real loader."""
    df = pd.read_csv(path)
    splits = {}
    for sub, grp in df.groupby('subject'):
        splits[sub] = dict(zip(grp['night'].astype(int), grp['n_epochs'].astype(int)))
    return splits


def night_bounds(total, splits):
    """Split a subject's concatenated epochs into nights.

    Returns a list of (night_label, start, stop). Falls back to a single block
    when the split does not account for the epoch count exactly, so a stale CSV
    degrades loudly instead of silently mis-attributing epochs.
    """
    if not splits:
        return [('1+2', 0, total)]
    bounds, start = [], 0
    for night in sorted(splits):
        n = splits[night]
        bounds.append((str(night), start, start + n))
        start += n
    if start != total:
        raise ValueError(f'night splits sum to {start} but the subject has {total} epochs')
    return bounds


def hypnogram_metrics(labels):
    """AASM-style metrics for one continuous scored recording."""
    n = len(labels)
    trt_h = n * EPOCH_SECONDS / 3600.0
    is_sleep = labels > 0
    tst_h = is_sleep.sum() * EPOCH_SECONDS / 3600.0

    if is_sleep.any():
        onset = int(np.argmax(is_sleep))
        waso_h = (labels[onset:] == 0).sum() * EPOCH_SECONDS / 3600.0
    else:
        waso_h = trt_h

    out = {'TST': tst_h, 'SE': 100.0 * tst_h / trt_h if trt_h else np.nan,
           'WASO': waso_h}
    for k in range(1, 5):
        share = 100.0 * (labels == k).sum() / is_sleep.sum() if is_sleep.any() else np.nan
        out[STAGE_LABELS[k - 1]] = share
    return out


def bland_altman(manual, pred):
    """Paired agreement: bias, 95% limits of agreement, and CCC."""
    diff = np.asarray(pred, float) - np.asarray(manual, float)
    bias = diff.mean()
    sd = diff.std(ddof=1)
    loa = (bias - 1.96 * sd, bias + 1.96 * sd)

    m, p = np.asarray(manual, float), np.asarray(pred, float)
    var_m, var_p = m.var(ddof=1), p.var(ddof=1)
    sdiff = np.sqrt((var_m + var_p + (m - p) ** 2).mean())
    ccc = 2 * m.mean() * p.mean() / (m.mean() ** 2 + p.mean() ** 2 + sdiff ** 2)
    return {'bias': bias, 'loa_low': loa[0], 'loa_high': loa[1], 'ccc': ccc}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results-dir', default='../results')
    ap.add_argument('--night-splits', default=None,
                    help='CSV with subject,night,n_epochs from dump_night_epoch_counts.py')
    ap.add_argument('--algorithms', nargs='+', default=None)
    ap.add_argument('--plot-algo', nargs='+', default=['SCA-FBTS'],
                   help='Algorithms shown in the figure (default: SCA-FBTS only). '
                        'All algorithms always appear in the agreement CSV.')
    ap.add_argument('--output-dir', default='../results/clinical_metrics')
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    npz_files = sorted(glob.glob(os.path.join(args.results_dir,
                                             'oof_predictions_sleep_edf_*.npz')))
    if not npz_files:
        raise SystemExit(f'no OOF npz files under {args.results_dir}')

    splits = load_night_splits(args.night_splits) if args.night_splits else None
    if splits is None:
        print('[warn] no --night-splits given: nights are concatenated, so the '
              'units are subjects rather than nights')

    per_night, agreement = [], []
    for path in npz_files:
        algo = os.path.basename(path).split('sleep_edf_')[1].rsplit('_', 2)[0]
        if args.algorithms and algo not in args.algorithms:
            continue

        d = np.load(path, allow_pickle=True)
        true, pred, subj = d['oof_true'], d['oof_pred'], d['subject']

        rows = []
        for s in np.unique(subj):
            mask = subj == s
            ys, ps = true[mask], pred[mask]
            for night, lo, hi in night_bounds(len(ys), (splits or {}).get(s)):
                rows.append(dict(algorithm=algo, subject=s, night=night,
                                 manual=hypnogram_metrics(ys[lo:hi]),
                                 pred=hypnogram_metrics(ps[lo:hi])))
        per_night.extend(rows)

        # Bland-Altman needs paired units; one night is the AASM convention.
        for metric in METRIC_ORDER:
            m = [r['manual'][metric] for r in rows]
            p = [r['pred'][metric] for r in rows]
            agreement.append(dict(algorithm=algo, metric=metric, n_units=len(rows), **bland_altman(m, p)))

    long_df = pd.DataFrame([dict(algorithm=r['algorithm'], subject=r['subject'],
                                 night=r['night'], source=src, **r[src])
                            for r in per_night for src in ('manual', 'pred')])
    long_path = os.path.join(args.output_dir, 'clinical_metrics_per_night.csv')
    long_df.to_csv(long_path, index=False)

    agree_df = pd.DataFrame(agreement)
    agree_path = os.path.join(args.output_dir, 'clinical_metrics_agreement.csv')
    agree_df.to_csv(agree_path, index=False)

    print(f'wrote {long_path}')
    print(f'wrote {agree_path}')
    print()
    print('group means (pred vs manual):')
    for metric in METRIC_ORDER:
        g = long_df.groupby(['algorithm', 'source'])[metric].mean().unstack()
        for algo in g.index:
            print('  %-14s %-8s pred %7.2f  manual %7.2f' %
                  (algo, metric, g.loc[algo, 'pred'], g.loc[algo, 'manual']))
    print()
    print('agreement:')
    print(agree_df.round(3).to_string(index=False))

    plot_bland_altman(per_night,
                      os.path.join(args.output_dir, 'bland_altman_clinical_metrics.png'),
                      only=args.plot_algo)


def plot_bland_altman(per_night, save_path, only=None):
    """One row per algorithm, one column per metric.

    `only` restricts the figure to a single algorithm. A four-by-seven grid is
    unreadable once scaled to the journal text width, so the default figure
    shows the proposed method alone and the remaining algorithms are carried by
    the agreement table.
    """
    algos = [a for a in ALGO_DISPLAY_NAMES
             if any(r['algorithm'] == a for r in per_night)]
    if only:
        if isinstance(only, str):
            only = [only]
        missing = [a for a in only if a not in algos]
        if missing:
            raise SystemExit(f'--plot-algo not present in the predictions: {missing}')
        algos = [a for a in only if a in algos]
    # A single row of seven panels is unreadable once scaled to the 137 mm text
    # width of the journal, so the panels are wrapped into a 4-column grid.
    n_rows, n_cols = len(algos), 4
    n_panels = n_rows * len(METRIC_ORDER)
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.75 * n_cols, 2.75 * n_rows), squeeze=False)
    flat = [axes[i][j] for i in range(n_rows) for j in range(n_cols)]

    for i, algo in enumerate(algos):
        rows = [r for r in per_night if r['algorithm'] == algo]
        for j, metric in enumerate(METRIC_ORDER):
            ax = flat[i * len(METRIC_ORDER) + j]
            m = np.array([r['manual'][metric] for r in rows], float)
            p = np.array([r['pred'][metric] for r in rows], float)
            stats = bland_altman(m, p)

            ax.scatter(m, p - m, s=14, alpha=0.55,
                       color='#3B7DD8', edgecolors='none')
            ax.axhline(stats['bias'], color='#2C3E50', lw=1.2)
            ax.axhline(stats['loa_low'], color='#E8735A', lw=1.0, ls='--')
            ax.axhline(stats['loa_high'], color='#E8735A', lw=1.0, ls='--')
            ax.axhline(0, color='#999999', lw=0.7, ls=':')

            span = max(m.max() - m.min(), 1e-6)
            pad = 0.06 * span
            ax.set_xlim(m.min() - pad, m.max() + pad)
            lim = max(abs(stats['loa_low']), abs(stats['loa_high'])) * 1.15
            ax.set_ylim(-lim, lim)
            # The agreement statistics sit above the axes rather than inside
            # them: an in-axes annotation box is taller than the head room the
            # limits of agreement leave, so it covered the uppermost points.
            ax.set_title(METRIC_AXES[j], fontsize=9.5, pad=19)
            ax.text(0.5, 1.012,
                    'bias %.2f  |  LoA %.2f, %.2f  |  CCC %.3f' % (
                        stats['bias'], stats['loa_low'], stats['loa_high'], stats['ccc']),
                    transform=ax.transAxes, va='bottom', ha='center',
                    fontsize=8, color='#444444')
            ax.tick_params(labelsize=8)
            k = i * len(METRIC_ORDER) + j
            if k >= (n_rows - 1) * n_cols:
                ax.set_xlabel('manual scoring', fontsize=9)
            if k % n_cols == 0:
                ax.set_ylabel('prediction - manual', fontsize=9)

    for ax in flat[len(algos) * len(METRIC_ORDER):]:
        ax.set_visible(False)

    fig.suptitle('Bland-Altman agreement of clinical sleep metrics for '
                 + ', '.join(ALGO_DISPLAY_NAMES[a] for a in algos)
                 + '\nheld-out predictions versus manual scoring '
                   '(Sleep-EDF, subject-wise 5-fold CV)',
                 fontsize=11)
    fig.legend(handles=[
        Line2D([], [], color='#2C3E50', lw=1.2, label='mean bias'),
        Line2D([], [], color='#E8735A', lw=1.0, ls='--',
               label='95% limits of agreement'),
        Line2D([], [], color='#999999', lw=0.7, ls=':', label='no difference'),
        Line2D([], [], color='#3B7DD8', marker='o', ls='none', markersize=4,
               alpha=0.75, label='one night'),
    ], loc='upper center', bbox_to_anchor=(0.5, 0.935), ncol=4,
        frameon=False, fontsize=8.5, handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'wrote {save_path}')


if __name__ == '__main__':
    main()