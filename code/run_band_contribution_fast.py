"""Band / channel contribution analysis with cached per-epoch covariances.

Numerically equivalent to run_band_contribution_oof.py and
run_channel_importance_oof.py: same loader arguments, same subject-wise
GroupKFold splits, and the unmodified SCA_FBTS fit/predict steps (Riemannian
tangent space, ANOVA selection, RBF-SVM, 3-epoch smoothing with N1
protection).  The only fold-independent part of the pipeline -- band-pass
filtering plus OAS covariance of each single epoch -- is computed once per
database and cached on disk, so that every configuration runs in its own
process instead of recomputing the filter bank for every fold.  The SVM kernel
cache is larger than the sklearn default; cache_size does not change the
libsvm solution.

Stages (all take --cache PATH.npz)
  cov      load one database and cache covariances for the channel subsets needed
  verify   one fold: cached path against the unmodified raw-epoch path (asserts equality)
  config   one configuration (all folds) from the cache -> <run-dir>/oof, <run-dir>/per_config
  merge    assemble the four output files of the serial scripts in <run-dir>
"""

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support
from sklearn.svm import SVC

import sca_fbts
from sca_fbts import SCA_FBTS
from config.algorithms_config import RANDOM_STATE
from run_band_contribution_analysis import SCA_FBTS_BANDS, SCAFBTSBandAnalysis
from run_channel_importance_analysis import SCAFBTSChannelAnalysis
from run_channel_importance_oof import CHANNEL_NAMES, LABELS, STAGES, parse_subjects, load_data

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ("E:/datasets/Sleep/sleep-edf-database-expanded-1.0.0" if sys.platform == 'win32'
                else "/mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0")
BAND_NAMES = [name for _, _, name in SCA_FBTS_BANDS]
N_BANDS = len(SCA_FBTS_BANDS)
FS = 100  # fs used by SCAFBTSBandAnalysis / SCAFBTSChannelAnalysis (both default to 100 Hz)


def configuration(analysis, name, n_channels):
    """(channel subset, active bands or None) for a configuration name."""
    full = tuple(range(n_channels))
    if analysis == 'band':
        if name == 'all_bands':
            return full, None
        if name.startswith('no_'):
            b = BAND_NAMES.index(name[3:])
            return full, [i for i in range(N_BANDS) if i != b]
        if name.startswith('only_'):
            return full, [BAND_NAMES.index(name[5:])]
    else:
        if name == 'all_channels':
            return full, None
        if name.startswith('no_'):
            c = int(name[3:])
            return tuple(i for i in full if i != c), None
        if name.startswith('only_'):
            return (int(name[5:]),), None
    raise ValueError(f"unknown {analysis} configuration: {name}")


def all_config_names(analysis, n_channels):
    if analysis == 'band':
        return (['all_bands'] + [f'no_{n}' for n in BAND_NAMES]
                + [f'only_{n}' for n in BAND_NAMES])
    return (['all_channels'] + [f'no_{c}' for c in range(n_channels)]
            + [f'only_{c}' for c in range(n_channels)])


def git_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT.parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def load_cache(path):
    cache = np.load(path)
    info = json.load(open(Path(path).with_suffix('.json')))
    y = cache['y'].astype(np.int64)
    groups = cache['subject'].astype(str)
    subsets = [tuple(s) for s in info['channel_subsets']]
    return cache, info, y, groups, subsets


def covariances_for(cache, subsets, subset, bands):
    si = subsets.index(tuple(subset))
    return [cache[f'cov_{si}_{b}'] for b in bands]


# ----------------------------------------------------------------------------- cov stage
_X = None  # set before forking so that the band workers share the epoch array


def _covariance_job(task):
    subset, b = task
    low, high, _ = SCA_FBTS_BANDS[b]
    est = Covariances(estimator='oas')
    out = np.empty((_X.shape[0], len(subset), len(subset)))
    for s in range(0, _X.shape[0], 2000):
        part = _X[s:s + 2000]
        if len(subset) != part.shape[1]:
            part = part[:, list(subset), :]
        filtered = np.array([sca_fbts.apply_bandpass_filter(t, low, high, FS) for t in part])
        if s == 0:
            np.testing.assert_array_equal(filtered[0], sca_fbts.apply_bandpass_filter(part[0], low, high, FS))
        out[s:s + 2000] = est.transform(filtered)
    return task, out


def stage_cov(args):
    n_ch = args.n_channels or 2
    subjects = parse_subjects(args.subjects)
    X, y, meta = load_data(args.dataset, args.data_path, subjects, n_ch)
    y = np.asarray(y).astype(np.int64)
    groups = np.asarray(meta['subject'].astype(str).to_numpy(), dtype=str)
    channel_names = list(CHANNEL_NAMES[args.dataset])[:X.shape[1]]
    if 'channel' in meta.columns:
        try:
            picked = list(meta['channel'].unique())
            if len(picked) == X.shape[1]:
                channel_names = picked
        except Exception:
            pass
    print(f"Data loaded: {X.shape[0]} epochs, {X.shape[1]} channels {channel_names}, {X.shape[2]} samples, "
          f"{len(np.unique(groups))} subjects, classes={np.unique(y)}", flush=True)

    full = tuple(range(X.shape[1]))
    subsets = [full]
    if args.analysis in ('channel', 'both'):
        subsets += [tuple(i for i in full if i != c) for c in full] + [(c,) for c in full]
    global _X
    _X = X
    tasks = [(s, b) for s in subsets for b in range(N_BANDS)]
    arrays = {}
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        for (subset, b), out in pool.imap_unordered(_covariance_job, tasks):
            arrays[(subset, b)] = out
            print(f"  cov ready: channels={list(subset)} band={BAND_NAMES[b]} "
                  f"({time.time() - t0:.0f} s elapsed)", flush=True)
    del _X

    cache = Path(args.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, y=y, subject=groups,
             **{f'cov_{si}_{b}': arrays[(s, b)] for si, s in enumerate(subsets) for b in range(N_BANDS)})
    ts = time.strftime("%Y%m%d_%H%M%S")
    info = {'dataset': args.dataset, 'data_path': args.data_path, 'subjects': args.subjects,
            'select_n_channels': n_ch, 'channel_subsets': [list(s) for s in subsets],
            'channel_names': [str(n) for n in channel_names], 'n_channels': int(X.shape[1]),
            'n_times': int(X.shape[2]), 'n_epochs': int(len(y)),
            'n_subjects': int(len(np.unique(groups))),
            'class_counts': {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            'bands': [list(b) for b in SCA_FBTS_BANDS], 'git_hash': git_hash(), 'timestamp': ts}
    json.dump(info, open(cache.with_suffix('.json'), 'w'), indent=2)
    print(f"Covariance cache written to {cache} ({len(tasks)} blocks)", flush=True)


# ----------------------------------------------------------------------------- cached model path
class _CovView:
    """Stands in for a fitted Covariances estimator and returns cached matrices."""

    def __init__(self, cov):
        self.cov = cov

    def transform(self, _):
        return self.cov


def build_model(active_bands):
    """Same SCA_FBTS settings as SCAFBTSBandAnalysis / SCAFBTSChannelAnalysis."""
    bands = None if active_bands is None else [(SCA_FBTS_BANDS[i][0], SCA_FBTS_BANDS[i][1]) for i in active_bands]
    return SCA_FBTS(fs=FS, freq_bands=bands, temporal_smoothing=True, smoothing_window=3)


def fit_from_cov(model, covs, y, cache_mib):
    """SCA_FBTS.fit with Steps 1-2 (filter bank, covariance) supplied from the cache."""
    features_list, model.ts_transformers = [], []
    for cov in covs:
        ts = TangentSpace(metric=model.metric)
        features_list.append(ts.fit_transform(cov, y))
        model.ts_transformers.append(ts)
    X_combined = np.hstack(features_list)
    model.feature_selector = SelectKBest(f_classif, k=min(model.n_features, X_combined.shape[1]))
    X_selected = model.feature_selector.fit_transform(X_combined, y)
    model.classifier = SVC(kernel='rbf', C=1.0, probability=True, class_weight='balanced',
                           random_state=RANDOM_STATE, cache_size=cache_mib)
    model.classifier.fit(X_selected, y)
    model.classes_ = model.classifier.classes_
    return model


def predict_from_cov(model, covs):
    """Unmodified SCA_FBTS.predict run on cached covariances: the module-level
    band-pass filter is replaced by the identity for the duration of the call,
    so the smoothing / N1-protection code executes unchanged."""
    model.cov_estimators = [_CovView(c) for c in covs]
    original = sca_fbts.apply_bandpass_filter
    sca_fbts.apply_bandpass_filter = lambda data, low, high, fs: data
    try:
        return model.predict(np.zeros((len(covs[0]), 1, 1), dtype=np.float32))
    finally:
        sca_fbts.apply_bandpass_filter = original


# ----------------------------------------------------------------------------- verify stage
def stage_verify(args):
    cache, info, y_c, groups_c, subsets = load_cache(args.cache)
    X, y, meta = load_data(args.dataset, args.data_path, parse_subjects(args.subjects), info['select_n_channels'])
    y = np.asarray(y).astype(np.int64)
    groups = np.asarray(meta['subject'].astype(str).to_numpy(), dtype=str)
    assert X.shape[0] == info['n_epochs'] and np.array_equal(y, y_c) and np.array_equal(groups, groups_c), \
        "cache does not describe this data"
    tr, te = next(iter(GroupKFold(n_splits=args.n_folds).split(X, y, groups)))
    full = tuple(range(X.shape[1]))
    for name in args.configs.split(','):
        analysis = 'band' if name in all_config_names('band', X.shape[1]) else 'channel'
        subset, active = configuration(analysis, name, X.shape[1])
        covs = covariances_for(cache, subsets, subset, list(range(N_BANDS)) if active is None else active)
        # unmodified raw-epoch path
        if analysis == 'band':
            real = SCAFBTSBandAnalysis(active_bands=active)
        else:
            real = SCAFBTSChannelAnalysis(active_channels=None if subset == full else list(subset))
        real.fit(X[tr], y[tr])
        p_real = real.predict(X[te])
        # cached path
        model = build_model(active)
        fit_from_cov(model, [c[tr] for c in covs], y[tr], args.cache_mib)
        p_fast = predict_from_cov(model, [c[te] for c in covs])
        assert np.array_equal(p_real, p_fast), f"{name}: predictions differ"
        # the cached matrices are exactly what the pipeline computes
        Xs = X[te] if subset == full else X[te][:, list(subset), :]
        low, high, _ = SCA_FBTS_BANDS[0 if active is None else active[0]]
        X_band = np.array([sca_fbts.apply_bandpass_filter(t, low, high, FS) for t in Xs])
        assert np.array_equal(Covariances(estimator='oas').fit_transform(X_band), covs[0][te]), \
            f"{name}: cached covariance differs"
        print(f"  [{analysis}/{name}] identical predictions on {len(te)} test epochs, "
              f"acc={accuracy_score(y[te], p_real):.4f}", flush=True)
    print("verify: OK", flush=True)


# ----------------------------------------------------------------------------- config stage
def stage_config(args):
    cache, info, y, groups, subsets = load_cache(args.cache)
    subset, active = configuration(args.analysis, args.config, info['n_channels'])
    bands = list(range(N_BANDS)) if active is None else active
    covs = covariances_for(cache, subsets, subset, bands)
    n = len(y)
    splits = list(GroupKFold(n_splits=args.n_folds).split(np.zeros((n, 1)), y, groups))

    y_true = np.full(n, -1, dtype=np.int64)
    y_pred = np.full(n, -1, dtype=np.int64)
    fold_id = np.full(n, -1, dtype=np.int64)
    accs, f1s, kappas, fold_rows = [], [], [], []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        t0 = time.time()
        model = build_model(active)
        fit_from_cov(model, [c[train_idx] for c in covs], y[train_idx], args.cache_mib)
        pred = predict_from_cov(model, [c[test_idx] for c in covs])
        acc = accuracy_score(y[test_idx], pred)
        accs.append(acc)
        f1s.append(f1_score(y[test_idx], pred, labels=LABELS, average='macro', zero_division=0))
        kappas.append(cohen_kappa_score(y[test_idx], pred))
        y_true[test_idx] = y[test_idx]
        y_pred[test_idx] = pred
        fold_id[test_idx] = fold_idx
        fold_rows.append({'config': args.config, 'fold': fold_idx, 'accuracy': acc, 'macro_f1': f1s[-1],
                          'n_test': len(test_idx), 'seconds': time.time() - t0})
        print(f"  [{args.config}] fold {fold_idx}: acc={acc:.4f} mf1={f1s[-1]:.4f} n={len(test_idx)} "
              f"({time.time() - t0:.0f} s)", flush=True)
    assert (y_true >= 0).all(), "some epochs never fell in a test fold"

    out = Path(args.run_dir)
    (out / 'oof').mkdir(parents=True, exist_ok=True)
    (out / 'per_config').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'oof' / f'{args.config}.npz', y_true=y_true, y_pred=y_pred,
                        subject=groups, fold=fold_id)
    result = {'config': args.config, 'accuracy_mean': float(np.mean(accs)), 'accuracy_std': float(np.std(accs)),
              'macro_f1_mean': float(np.mean(f1s)), 'macro_f1_std': float(np.std(f1s)),
              'kappa_mean': float(np.mean(kappas))}
    json.dump({'config': args.config, 'results': result, 'fold_rows': fold_rows,
               'cache': args.cache, 'cache_mib': args.cache_mib}, open(out / 'per_config' / f'{args.config}.json', 'w'),
              indent=2)
    print(f"{args.config}: acc={result['accuracy_mean']:.4f}±{result['accuracy_std']:.4f} "
          f"mf1={result['macro_f1_mean']:.4f} saved to {out}", flush=True)


# ----------------------------------------------------------------------------- merge stage
def stage_merge(args):
    out = Path(args.run_dir)
    _, info, y, groups, _ = load_cache(args.cache)
    names = all_config_names(args.analysis, info['n_channels'])
    per = {p['config']: p for p in (json.load(open(f)) for f in (out / 'per_config').glob('*.json'))}
    missing = [n for n in names if n not in per]
    assert not missing, f"missing configurations: {missing}"
    results = [per[n]['results'] for n in names]
    fold_rows = [r for n in names for r in per[n]['fold_rows']]
    baseline_acc = results[0]['accuracy_mean']
    ts = time.strftime("%Y%m%d_%H%M%S")
    common = {'dataset': info['dataset'], 'data_path': info['data_path'], 'subjects': info['subjects'],
              'n_folds': len({r['fold'] for r in fold_rows}), 'n_subjects': info['n_subjects'],
              'n_epochs': info['n_epochs'], 'class_counts': info['class_counts'], 'classifier': 'svm',
              'temporal_smoothing': True, 'smoothing_window': 3, 'git_hash': info['git_hash'], 'timestamp': ts,
              'runner': 'run_band_contribution_fast.py', 'cov_cache': args.cache}

    res = pd.DataFrame(results)
    if args.analysis == 'band':
        res['accuracy_drop'] = baseline_acc - res['accuracy_mean']
        res['contribution_percent'] = res['accuracy_drop'] / baseline_acc * 100
        res['band_removed'] = res['config'].str.replace('^no_', '', regex=True).where(
            res['config'].str.startswith('no_'), None)
        res['band_index'] = res['band_removed'].map({n: i for i, n in enumerate(BAND_NAMES)})
        res.loc[res['config'].str.startswith('only_'), 'band_removed'] = (
            res.loc[res['config'].str.startswith('only_'), 'config'].str.replace('only_', '', regex=False)
            + ' (only)')
        res.loc[res['config'].str.startswith('only_'), 'band_index'] = (
            res.loc[res['config'].str.startswith('only_'), 'config'].str.replace('only_', '', regex=False)
            .map({n: i for i, n in enumerate(BAND_NAMES)}))
        res['baseline_accuracy'] = baseline_acc
        cols = ['band_removed', 'band_index', 'accuracy_mean', 'accuracy_std', 'baseline_accuracy',
                'accuracy_drop', 'contribution_percent', 'macro_f1_mean', 'macro_f1_std', 'kappa_mean', 'config']
        res[cols].to_csv(out / 'band_contribution_results.csv', index=False)
        common.update({'n_channels': info['n_channels'], 'n_times': info['n_times'], 'bands': info['bands']})
    else:
        channel_names = info['channel_names']
        res['channel_removed'] = res['config'].str.replace('^no_', '', regex=True).where(
            res['config'].str.startswith('no_'), None)
        res['channel_index'] = pd.to_numeric(res['channel_removed'], errors='coerce')
        res['channel_removed'] = res['channel_index'].apply(lambda i: channel_names[int(i)] if pd.notna(i) else None)
        only_mask = res['config'].str.startswith('only_')
        res.loc[only_mask, 'channel_index'] = res.loc[only_mask, 'config'].str.replace('only_', '', regex=False).astype(int)
        res.loc[only_mask, 'channel_removed'] = res.loc[only_mask, 'channel_index'].apply(
            lambda i: channel_names[int(i)] + ' (only)')
        res['baseline_accuracy'] = baseline_acc
        res['accuracy_drop'] = baseline_acc - res['accuracy_mean']
        res['importance_percent'] = res['accuracy_drop'] / baseline_acc * 100
        cols = ['channel_removed', 'channel_index', 'accuracy_mean', 'accuracy_std', 'baseline_accuracy',
                'accuracy_drop', 'importance_percent', 'macro_f1_mean', 'macro_f1_std', 'kappa_mean', 'config']
        res[cols].to_csv(out / 'channel_importance_results.csv', index=False)
        common.update({'select_n_channels': info['select_n_channels'], 'channel_names': info['channel_names']})
    pd.DataFrame(fold_rows).to_csv(out / 'fold_accuracies.csv', index=False)

    stage_rows = []
    for r in results:
        oof = np.load(out / 'oof' / f"{r['config']}.npz")
        yt, yp = oof['y_true'], oof['y_pred']
        p, rec, f1, sup = precision_recall_fscore_support(yt, yp, labels=LABELS, zero_division=0)
        for i, st in enumerate(STAGES):
            stage_rows.append({'config': r['config'], 'stage': st, 'precision': p[i], 'recall': rec[i],
                               'f1': f1[i], 'support': int(sup[i])})
        stage_rows.append({'config': r['config'], 'stage': 'macro', 'precision': p.mean(), 'recall': rec.mean(),
                           'f1': f1.mean(), 'support': int(sup.sum())})
    pd.DataFrame(stage_rows).to_csv(out / 'per_stage_f1.csv', index=False)
    json.dump(common, open(out / 'run_config.json', 'w'), indent=2)

    print("\nSummary (fold-mean accuracy):")
    for _, row in res.iterrows():
        print(f"  {row['config']:<18s} acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f} "
              f"drop={row['accuracy_drop']:+.4f} mf1={row['macro_f1_mean']:.4f}")
    print(f"\nResults saved to: {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['cov', 'verify', 'config', 'merge'])
    ap.add_argument('--analysis', choices=['band', 'channel', 'both'], default='band',
                    help="configurations produced by cov (channel subsets) / config / merge")
    ap.add_argument('--dataset', type=str, choices=['sleep_edf', 'isruc', 'dreams'])
    ap.add_argument('--data-path', type=str, default=DEFAULT_DATA)
    ap.add_argument('--n-folds', type=int, default=5)
    ap.add_argument('--subjects', type=str, default='all')
    ap.add_argument('--n-channels', type=int, default=None, help="select_n_channels passed to the loader (default 2)")
    ap.add_argument('--cache', type=str, required=True, help='covariance cache (.npz)')
    ap.add_argument('--workers', type=int, default=8, help='cov stage: parallel band workers')
    ap.add_argument('--configs', type=str, default='all_bands,no_delta,only_sigma,only_0,no_1',
                    help='verify stage: comma-separated configurations')
    ap.add_argument('--config', type=str, help='config stage: one configuration name')
    ap.add_argument('--run-dir', type=str, help='config / merge stage: output run directory')
    ap.add_argument('--cache-mib', type=int, default=512, help='SVC cache_size in MiB')
    args = ap.parse_args()
    if args.analysis == 'both' and args.stage != 'cov':
        ap.error("--analysis both is only valid for the cov stage")

    {'cov': stage_cov, 'verify': stage_verify, 'config': stage_config, 'merge': stage_merge}[args.stage](args)


if __name__ == '__main__':
    main()
