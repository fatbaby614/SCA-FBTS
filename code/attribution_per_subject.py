"""Per-subject metrics for the band / channel attribution runs (BRB revision).

Reads the out-of-fold predictions (<run>/oof/<config>.npz with y_true, y_pred,
subject, fold) written by code/run_band_contribution_fast.py and writes one tidy
CSV per run directory: dataset, analysis, config, subject, n_epochs, accuracy,
macro_f1, F1_<stage>.  Subject-level macro-F1 follows the main-text convention
(stages present in the reference or the predictions of that subject).

Usage:
  python attribution_per_subject.py --out results/common/brb_recheck/attribution_per_subject \
      results/common/band_analysis_oof/sleep_edf/20261218_fast [...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']


def per_subject(run_dir: Path, out_dir: Path) -> Path:
    cfg = json.load(open(run_dir / 'run_config.json'))
    rows = []
    for f in sorted((run_dir / 'oof').glob('*.npz')):
        z = np.load(f, allow_pickle=True)
        yt, yp, subj = z['y_true'], z['y_pred'], z['subject']
        for s in pd.unique(subj):
            m = subj == s
            a, p = yt[m], yp[m]
            present = np.unique(np.concatenate([a, p]))
            f1s = f1_score(a, p, labels=list(range(5)), average=None, zero_division=0)
            row = {'dataset': cfg['dataset'], 'config': f.stem, 'subject': str(s),
                   'n_epochs': int(m.sum()), 'accuracy': float((a == p).mean()),
                   'macro_f1': float(f1s[present].mean())}
            row.update({f'F1_{st}': float(f1s[i]) if i in present else np.nan for i, st in enumerate(STAGES)})
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(['config', 'subject'])
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = 'band' if 'bands' in cfg else f"channel{cfg.get('select_n_channels') or cfg.get('n_channels', '')}ch"
    out = out_dir / f"{cfg['dataset']}_{analysis}_per_subject.csv"
    df.to_csv(out, index=False)
    agg = df.groupby('config').agg(acc=('accuracy', 'mean'), acc_sd=('accuracy', 'std'),
                                   mf1=('macro_f1', 'mean'), mf1_sd=('macro_f1', 'std'), n=('subject', 'count'))
    print(f"== {out}\n{agg.round(4).to_string()}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dirs', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    for d in args.run_dirs:
        per_subject(Path(d), Path(args.out))


if __name__ == '__main__':
    main()
