"""Fold-mean +- sample SD (ddof=1) for every band / channel attribution run.

The attribution pipeline (code/run_band_contribution_fast.py) writes fold SDs with
ddof=0, whereas the main-run summary CSVs use ddof=1.  This script recomputes
mean +- SD over the five folds from fold_accuracies.csv so that Tables 5-6 of the
BRB manuscript use the same convention as Table 2.  Also carries the pooled
out-of-fold macro-F1 and per-stage F1 (per_stage_f1.csv).

Usage:
  python attribution_fold_stats.py --out results/common/brb_recheck/attribution_per_subject/fold_stats.csv <run_dir> [...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fold_stats(run_dir: Path) -> pd.DataFrame:
    cfg = json.load(open(run_dir / 'run_config.json'))
    fa = pd.read_csv(run_dir / 'fold_accuracies.csv')
    ps = pd.read_csv(run_dir / 'per_stage_f1.csv')
    col = 'accuracy' if 'accuracy' in fa.columns else fa.columns[-1]
    g = fa.groupby('config')[col]
    out = pd.DataFrame({'accuracy_mean': g.mean() * 100, 'accuracy_sd': g.std(ddof=1) * 100,
                        'n_folds': g.count()})
    out['macro_f1'] = ps.pivot(index='config', columns='stage', values='f1').mul(100).mean(axis=1)
    out = out.join(ps.pivot(index='config', columns='stage', values='f1').mul(100).add_prefix('F1_'))
    out['dataset'] = cfg['dataset']
    out['analysis'] = 'band' if 'bands' in cfg else f"channel{cfg.get('select_n_channels') or cfg.get('n_channels', '')}ch"
    out['run_dir'] = str(run_dir)
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dirs', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    df = pd.concat([fold_stats(Path(d)) for d in a.run_dirs], ignore_index=True)
    df = df[['dataset', 'analysis', 'config', 'n_folds', 'accuracy_mean', 'accuracy_sd', 'macro_f1']
             + [c for c in df.columns if c.startswith('F1_')] + ['run_dir']]
    df.to_csv(a.out, index=False)
    pd.set_option('display.width', 220)
    for (d, an), g in df.groupby(['dataset', 'analysis'], sort=False):
        print(f"== {d} {an}\n{g.drop(columns=['dataset', 'analysis', 'run_dir']).round(2).to_string(index=False)}")


if __name__ == '__main__':
    main()
