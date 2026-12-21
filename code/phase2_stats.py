"""Phase 2: subject-level statistics for model comparisons (plan §3.9).

Consumes a per_subject_metrics.csv produced by run_fair_baseline.py,
run_ablation_matrix.py or run_postprocessing_eval.py and computes:

* Friedman test across algorithms on the subject-level metric
  (each subject averaged over seeds first; subjects missing the stage are
  dropped from the specific stage analysis and counted);
* pairwise Wilcoxon signed-rank post-hoc tests with Holm-Bonferroni
  correction, paired Cohen's d_z effect size, and median differences;
* subject-level bootstrap 95% CIs per algorithm (mean over seeds per subject).

Non-significant differences are reported as such -- the wording "statistically
equivalent" is reserved for pre-registered TOST analyses and is NOT produced
here.

Usage:
  python code/phase2_stats.py --run-dir results/phase2/fair_baseline/sleep_edf/<run_id> \
      --metric macro_f1
  python code/phase2_stats.py --run-dir results/phase2/ablation_matrix/sleep_edf/<run_id> \
      --metric stage_N1_f1 --column variant
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from phase2_common import save_json, subject_bootstrap_ci, timestamp


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values (order preserved)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(m)
    running = 0.0
    for i, pv in enumerate(ranked):
        val = (m - i) * pv
        running = max(running, val)
        adjusted[i] = min(running, 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out


def align_subject_table(df, algos, metric, id_col):
    """Subjects x algos wide table; per-subject mean over seeds first."""
    sub = df[[id_col, 'subject', 'seed', metric]].copy()
    wide = (sub.groupby([id_col, 'subject'])[metric].mean()
            .unstack(id_col))
    wide = wide.dropna()  # subjects undefined in any algo for this metric
    return wide


def friedman_test(wide):
    cols = [wide[c].to_numpy() for c in wide.columns]
    stat, p = stats.friedmanchisquare(*cols)
    return {'chi2': float(stat), 'p_value': float(p), 'n_subjects': int(len(wide)),
            'n_algorithms': int(wide.shape[1])}


def pairwise_wilcoxon_holm(wide):
    """All pairs; returns list of dicts with Holm-adjusted p and d_z."""
    names = list(wide.columns)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = wide[names[i]].to_numpy()
            b = wide[names[j]].to_numpy()
            diff = a - b
            if np.allclose(diff, 0):
                res_p = 1.0
                w_stat = float('nan')
            else:
                res = stats.wilcoxon(a, b, zero_method='wilcox')
                res_p = float(res.pvalue)
                w_stat = float(res.statistic)
            sd = np.std(diff, ddof=1)
            dz = float(np.mean(diff) / sd) if sd > 0 else float('nan')
            rows.append({'algo_a': names[i], 'algo_b': names[j],
                         'n': int(len(diff)), 'mean_diff_a_minus_b': float(np.mean(diff)),
                         'median_diff': float(np.median(diff)), 'cohen_dz': dz,
                         'wilcoxon_W': w_stat, 'p_raw': res_p})
    p_adj = holm_adjust([r['p_raw'] for r in rows]) if rows else []
    for r, p_h in zip(rows, p_adj):
        r['p_holm'] = float(p_h)
        r['significant_holm_0.05'] = bool(p_h < 0.05)
    return rows


def per_algo_ci(df, algos, metric, id_col, n_boot):
    out = {}
    for algo in algos:
        sub = df[df[id_col] == algo]
        per_subject = sub.groupby('subject')[metric].mean().dropna()
        point, lo, hi = subject_bootstrap_ci(per_subject.to_numpy(), n_boot=n_boot)
        out[str(algo)] = {'point': point, 'ci_low': lo, 'ci_high': hi,
                          'n_subjects': int(len(per_subject))}
    return out


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 subject-level statistics')
    p.add_argument('--run-dir', required=True,
                   help='run dir containing per_subject_metrics.csv')
    p.add_argument('--metric', default='macro_f1')
    p.add_argument('--column', default=None,
                   help='algorithm/variant column (default: auto-detect '
                        '"algo" or "variant")')
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = os.path.join(args.run_dir, 'per_subject_metrics.csv')
    df = pd.read_csv(csv_path)
    id_col = args.column or ('algo' if 'algo' in df.columns else 'variant')
    if id_col not in df.columns:
        raise KeyError(f'neither "algo" nor "variant" found in {csv_path}; '
                       'use --column')

    out_dir = args.output_dir or os.path.join(args.run_dir, 'stats')
    os.makedirs(out_dir, exist_ok=True)

    algos = sorted(df[id_col].unique())
    n_total_subjects = df['subject'].nunique()
    wide = align_subject_table(df, algos, args.metric, id_col)

    result = {
        'run_dir': args.run_dir,
        'metric': args.metric,
        'id_column': id_col,
        'algorithms': [str(a) for a in algos],
        'n_total_subjects': int(n_total_subjects),
        'n_subjects_used': int(len(wide)),
        'note': 'subjects with undefined metric values (e.g. stage absent from '
                'their recordings) are excluded from this specific analysis; '
                'per-subject values are means over seeds and out-of-fold '
                'predictions; statistical unit = subject.',
    }
    if len(wide) >= 3 and wide.shape[1] >= 3:
        result['friedman'] = friedman_test(wide)
        result['posthoc_wilcoxon_holm'] = pairwise_wilcoxon_holm(wide)
    else:
        result['friedman'] = None
        result['posthoc_wilcoxon_holm'] = None
        result['note'] += ' (insufficient subjects/algorithms for tests)'
    result['subject_ci'] = per_algo_ci(df, algos, args.metric, id_col, args.n_boot)

    tag = f"stats_{args.metric.replace('/', '_')}_{timestamp()}"
    save_json(result, os.path.join(out_dir, f'{tag}.json'))
    pd.DataFrame(result.get('posthoc_wilcoxon_holm') or []).to_csv(
        os.path.join(out_dir, f'{tag}_posthoc.csv'), index=False)
    print(f'done -> {out_dir}')


if __name__ == '__main__':
    main()
