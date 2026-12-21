#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Summarise the OOF band-contribution runs (run_band_contribution_oof.py) across
the three databases: leave-one-band-out (LOBO) and single-band accuracy,
macro-F1 and per-stage F1, written as CSV and LaTeX bodies.

Usage:
    python summarize_band_stage_f1.py \
        --edf     results/common/band_analysis_oof/sleep_edf/<ts> \
        --isruc   results/common/band_analysis_oof/isruc/<ts> \
        --dreams  results/common/band_analysis_oof/dreams/<ts> \
        --out     results/common/brb_recheck/band_stage_summary
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
BAND_TEX = {'delta': 'delta 0.5--4', 'low_theta': 'low theta 4--6', 'high_theta': 'high theta 6--8',
            'low_alpha': 'low alpha 8--10', 'high_alpha': 'high alpha 10--12', 'sigma': 'sigma 12--14',
            'low_beta': 'low beta 14--20', 'high_beta': 'high beta 20--30'}
BAND_ORDER = list(BAND_TEX)


def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg = pd.read_json(run_dir / 'run_config.json', typ='series')
    res = pd.read_csv(run_dir / 'band_contribution_results.csv')
    stage = pd.read_csv(run_dir / 'per_stage_f1.csv')
    piv = stage.pivot(index='config', columns='stage', values='f1').reset_index()
    sup = stage[stage['stage'] != 'macro'].groupby('config')['support'].sum().rename('n_test')
    res = res.merge(piv, on='config', how='left').merge(sup, left_on='config', right_index=True, how='left')
    res['dataset'] = cfg['dataset']
    res['n_subjects'] = int(cfg['n_subjects'])
    res['n_epochs'] = int(cfg['n_epochs'])
    res['run_dir'] = str(run_dir)
    res['git_hash'] = cfg['git_hash']
    return res


def wide_table(lobo, col, label, fmt='{:+.2f}'):
    """rows = bands, columns = datasets, values = LOBO change relative to all_bands."""
    out = []
    for band in BAND_ORDER:
        row = {'band': band}
        for ds in lobo['dataset'].unique():
            sub = lobo[(lobo['dataset'] == ds) & (lobo['band_removed'] == band)]
            row[ds] = float(sub[col].iloc[0]) if len(sub) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--edf', required=True)
    ap.add_argument('--isruc', required=True)
    ap.add_argument('--dreams', required=True)
    ap.add_argument('--out', default='results/common/brb_recheck/band_stage_summary')
    args = ap.parse_args()

    ts = time.strftime('%Y%m%d_%H%M%S')
    out = Path(args.out) / ts
    out.mkdir(parents=True, exist_ok=True)

    allres = pd.concat([load_run(d) for d in (args.edf, args.isruc, args.dreams)], ignore_index=True)
    allres.to_csv(out / 'all_band_results_long.csv', index=False)

    base = allres[allres['config'] == 'all_bands'].set_index('dataset')
    lobo = allres[allres['config'].str.startswith('no_')].copy()
    lobo['band_removed'] = lobo['band_removed'].str.strip()
    single = allres[allres['config'].str.startswith('only_')].copy()
    single['band'] = single['config'].str.replace('only_', '', regex=False)

    ds_list = ['sleep_edf', 'isruc', 'dreams']
    ds_tex = {'sleep_edf': 'Sleep-EDF', 'isruc': 'ISRUC', 'dreams': 'DREAMS'}

    # ---- LOBO: change vs. all_bands --------------------------------------
    for ds in ds_list:
        b = base.loc[ds]
        m = lobo['dataset'] == ds
        lobo.loc[m, 'd_acc_pp'] = (lobo.loc[m, 'accuracy_mean'] - b['accuracy_mean']) * 100
        lobo.loc[m, 'd_mf1_pp'] = (lobo.loc[m, 'macro_f1_mean'] - b['macro_f1_mean']) * 100
        for st in STAGES:
            lobo.loc[m, f'dF1_{st}_pp'] = (lobo.loc[m, st] - b[st]) * 100
    lobo_cols = ['dataset', 'band_removed', 'accuracy_mean', 'd_acc_pp', 'macro_f1_mean', 'd_mf1_pp'] + \
                [f'dF1_{s}_pp' for s in STAGES] + ['n_subjects', 'n_epochs']
    lobo.sort_values(['dataset', 'band_removed'])[lobo_cols].to_csv(out / 'lobo_vs_full.csv', index=False)
    base.reset_index()[['dataset', 'accuracy_mean', 'accuracy_std', 'macro_f1_mean', 'kappa_mean'] + STAGES +
                       ['n_subjects', 'n_epochs']].to_csv(out / 'full_model_stage_f1.csv', index=False)

    # ---- single band: absolute per-stage F1 -------------------------------
    single_cols = ['dataset', 'band', 'accuracy_mean', 'accuracy_std', 'macro_f1_mean'] + STAGES
    single.sort_values(['dataset', 'band'])[single_cols].to_csv(out / 'single_band_stage_f1.csv', index=False)

    # ---- compact cross-database tables ------------------------------------
    rows = []
    for ds in ds_list:
        b = base.loc[ds]
        rows.append({'dataset': ds, 'band': 'full (8 bands)', 'acc': b['accuracy_mean'] * 100,
                     'mf1': b['macro_f1_mean'] * 100,
                     **{f'F1_{s}': b[s] * 100 for s in STAGES}})
        for band in BAND_ORDER:
            r = lobo[(lobo['dataset'] == ds) & (lobo['band_removed'] == band)].iloc[0]
            rows.append({'dataset': ds, 'band': f'no {band}', 'acc': r['accuracy_mean'] * 100,
                         'mf1': r['macro_f1_mean'] * 100,
                         **{f'F1_{s}': r[s] * 100 for s in STAGES}})
    wide = pd.DataFrame(rows)
    wide.to_csv(out / 'lobo_wide_percent.csv', index=False)

    # LaTeX: LOBO per database, dAcc / dMF1 / F1_N1 / F1_REM (pp; stage F1 = change vs full)
    tex = []
    for ds in ds_list:
        tex.append(f"% {ds_tex[ds]}: full model acc {base.loc[ds, 'accuracy_mean']*100:.2f}, "
                   f"mF1 {base.loc[ds, 'macro_f1_mean']*100:.2f} "
                   f"(n={int(base.loc[ds, 'n_subjects'])} subjects, {int(base.loc[ds, 'n_epochs'])} epochs)")
        tex.append("\\begin{tabular}{@{}lccccccc@{}}")
        tex.append("\\toprule")
        tex.append("Band removed & $\\Delta$acc & $\\Delta$mF1 & $\\Delta$F1$_{W}$ & $\\Delta$F1$_{N1}$ & "
                   "$\\Delta$F1$_{N2}$ & $\\Delta$F1$_{N3}$ & $\\Delta$F1$_{REM}$ \\\\")
        tex.append("\\midrule")
        for band in BAND_ORDER:
            r = lobo[(lobo['dataset'] == ds) & (lobo['band_removed'] == band)].iloc[0]
            vals = [f"{r['d_acc_pp']:+.2f}", f"{r['d_mf1_pp']:+.2f}"] + \
                   [f"{r[f'dF1_{s}_pp']:+.1f}" for s in STAGES]
            tex.append(f"{BAND_TEX[band]} & " + " & ".join(vals) + " \\\\")
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}\n")
    (out / 'table_lobo_stage.tex').write_text("\n".join(tex))

    tex = []
    for ds in ds_list:
        b = base.loc[ds]
        tex.append(f"% {ds_tex[ds]} single-band models: acc / mF1 / per-stage F1 (\\%)")
        tex.append("\\begin{tabular}{@{}lccccccc@{}}")
        tex.append("\\toprule")
        tex.append("Band & Acc & mF1 & " + " & ".join(f"F1$_{{{s}}}$" for s in STAGES) + " \\\\")
        tex.append("\\midrule")
        tex.append("all 8 bands & " + f"{b['accuracy_mean']*100:.2f} & {b['macro_f1_mean']*100:.2f} & " +
                   " & ".join(f"{b[s]*100:.1f}" for s in STAGES) + " \\\\")
        tex.append("\\midrule")
        for band in BAND_ORDER:
            r = single[(single['dataset'] == ds) & (single['band'] == band)].iloc[0]
            tex.append(f"{BAND_TEX[band]} & {r['accuracy_mean']*100:.2f} & {r['macro_f1_mean']*100:.2f} & " +
                       " & ".join(f"{r[s]*100:.1f}" for s in STAGES) + " \\\\")
        tex.append("\\bottomrule")
        tex.append("\\end{tabular}\n")
    (out / 'table_single_stage.tex').write_text("\n".join(tex))

    # console summary
    print(f"saved to {out}")
    for ds in ds_list:
        b = base.loc[ds]
        print(f"\n[{ds_tex[ds]}] full: acc={b['accuracy_mean']*100:.2f} mF1={b['macro_f1_mean']*100:.2f} "
              + " ".join(f"{s}={b[s]*100:.1f}" for s in STAGES))
        sub = lobo[lobo['dataset'] == ds].set_index('band_removed').loc[BAND_ORDER]
        print(sub[['d_acc_pp', 'd_mf1_pp', 'dF1_N1_pp', 'dF1_REM_pp']].round(2).to_string())
        sg = single[single['dataset'] == ds].set_index('band').loc[BAND_ORDER]
        print("single-band acc: " + ", ".join(f"{b_}={v*100:.1f}" for b_, v in sg['accuracy_mean'].items()))


if __name__ == '__main__':
    main()
