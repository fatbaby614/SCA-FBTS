"""Phase 2: dimension-controlled ablation matrix A-G (plan §3.5).

Variants (identical SVC: RBF, C=1.0, probability, fixed seed; identical
SelectKBest(f_classif, k) budget; feature sets differ as follows):

  A  broadband (0.5-30 Hz) covariance -> tangent space            [wideband baseline]
  B  per-band covariance, Euclidean upper-tri vectorization       [multiband itself]
  C  per-band log band-power                                      [power control]
  D  per-band covariance -> Riemannian tangent space              [geometry]
  E  = D + SVC class_weight='balanced'                            [weighting]
  F  = E + generic per-recording smoothing                        [smoothing]
  G  = F + N1 protection                                          [N1-specific rule]

Differences D vs B isolate the tangent-space mapping; A vs D isolates the
filter bank; C vs D isolates power vs covariance/geometry; E/F/G add the
decision-layer components step by step (never removed jointly).

Dimensional control: raw feature dims differ by construction (documented in
the output); SelectKBest caps every variant at --k-features (default 100).
When raw dims < k the full feature set is used and recorded (k_used_).

Per fold, the 8-band filtering is computed ONCE and shared by B/C/D, and the
per-band covariance matrices are shared between B and D.
"""
import argparse
import os

import numpy as np
import pandas as pd

from config.algorithms_config import FS, RANDOM_STATE
from phase2_common import (PHASE2_BANDS, build_cv_splits, canonicalize_proba,
                           compute_metrics, load_dataset, mean_std_summary,
                           n1_protected_predictions, per_subject_metrics,
                           phase2_output_dir, save_json,
                           smooth_proba_per_record, subject_ci_table, timestamp)
from algorithms_collection import apply_bandpass_filter

VARIANT_TABLE = {
    'A': dict(features='broadband_tangent', class_weight=None, smoothing=False, n1=False),
    'B': dict(features='band_cov_euclid', class_weight=None, smoothing=False, n1=False),
    'C': dict(features='band_power', class_weight=None, smoothing=False, n1=False),
    'D': dict(features='band_tangent', class_weight=None, smoothing=False, n1=False),
    'E': dict(features='band_tangent', class_weight='balanced', smoothing=False, n1=False),
    'F': dict(features='band_tangent', class_weight='balanced', smoothing=True, n1=False),
    'G': dict(features='band_tangent', class_weight='balanced', smoothing=True, n1=True),
}

CORE_METRIC_COLS = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1',
                    'cohen_kappa'] + [f'stage_{s}_f1' for s in
                                      ('W', 'N1', 'N2', 'N3', 'REM')]


def parse_args():
    p = argparse.ArgumentParser(description='Phase 2 ablation matrix A-G')
    p.add_argument('--dataset', required=True, choices=['sleep_edf', 'isruc', 'dreams'])
    p.add_argument('--data-path', default=None)
    p.add_argument('--subjects', type=int, default=None)
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--variants', nargs='*', default=list(VARIANT_TABLE),
                   choices=list(VARIANT_TABLE))
    p.add_argument('--k-features', type=int, default=100)
    p.add_argument('--smoothing-window', type=int, default=3)
    p.add_argument('--n-boot', type=int, default=10000)
    p.add_argument('--seed', type=int, default=RANDOM_STATE)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Feature extraction (per fold, shared across variants)
# ---------------------------------------------------------------------------

def extract_fold_features(X_train, y_train, X_test, bands, fs):
    """Return dict feature matrices {name: (F_train, F_test, raw_dim)}.

    Band filtering runs once; per-band covariance matrices feed both the
    Euclidean variant (B) and the tangent-space variant (D).
    """
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    feats = {}

    # --- A: broadband tangent ---------------------------------------------
    cov_a = Covariances(estimator='oas')
    ts_a = TangentSpace(metric='riemann')
    F_tr = ts_a.fit_transform(cov_a.fit_transform(X_train), y_train)
    F_te = ts_a.transform(cov_a.transform(X_test))
    feats['broadband_tangent'] = (F_tr, F_te, F_tr.shape[1])

    # --- B/C/D: shared per-band pipeline -----------------------------------
    n_bands = len(bands)
    B_tr = []; B_te = []   # Euclidean covariance vectorization
    C_tr = []; C_te = []   # log band-power
    D_tr = []; D_te = []   # tangent space per band
    eps = 1e-12
    for bi, (lo, hi) in enumerate(bands):
        print(f'    band {bi + 1}/{n_bands}: {lo}-{hi} Hz')
        Xb_tr = np.stack([apply_bandpass_filter(t, lo, hi, fs) for t in X_train])
        Xb_te = np.stack([apply_bandpass_filter(t, lo, hi, fs) for t in X_test])

        cov = Covariances(estimator='oas')
        cov_tr = cov.fit_transform(Xb_tr, y_train)
        cov_te = cov.transform(Xb_te)

        iu = np.triu_indices(cov_tr.shape[1], k=0)
        B_tr.append(np.stack([c[iu] for c in cov_tr]))
        B_te.append(np.stack([c[iu] for c in cov_te]))

        C_tr.append(np.log(np.var(Xb_tr, axis=2) + eps))
        C_te.append(np.log(np.var(Xb_te, axis=2) + eps))

        ts = TangentSpace(metric='riemann')
        D_tr.append(ts.fit_transform(cov_tr, y_train))
        D_te.append(ts.transform(cov_te))

    feats['band_cov_euclid'] = (np.hstack(B_tr), np.hstack(B_te),
                                int(sum(b.shape[1] for b in B_tr)))
    feats['band_power'] = (np.hstack(C_tr), np.hstack(C_te),
                           int(sum(b.shape[1] for b in C_tr)))
    feats['band_tangent'] = (np.hstack(D_tr), np.hstack(D_te),
                             int(sum(b.shape[1] for b in D_tr)))
    return feats


def fit_variant_classifier(F_tr, y_tr, class_weight, k, seed, standardize):
    """(StandardScaler) -> SelectKBest(k) -> same SVC, fitted on training fold."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.svm import SVC

    scaler = StandardScaler().fit(F_tr) if standardize else None
    Fs_tr = scaler.transform(F_tr) if scaler else F_tr
    k_used = int(min(k, Fs_tr.shape[1]))
    selector = SelectKBest(f_classif, k=k_used).fit(Fs_tr, y_tr)
    X_sel = selector.transform(Fs_tr)
    clf = SVC(kernel='rbf', C=1.0, probability=True, class_weight=class_weight,
              random_state=seed)
    clf.fit(X_sel, y_tr)
    return scaler, selector, clf, k_used


def apply_variant_classifier(scaler, selector, clf, F_te):
    Fs_te = scaler.transform(F_te) if scaler else F_te
    return clf.predict_proba(selector.transform(Fs_te))


STANDARDIZE = {'band_cov_euclid': True, 'band_power': True,
               'band_tangent': False, 'broadband_tangent': False}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    if args.quick:
        args.subjects = 3
        args.n_splits = min(args.n_splits, 3)
        args.n_boot = 200
    args.out_dir = args.output_dir or os.path.join(
        phase2_output_dir('ablation_matrix', args.dataset), timestamp())
    os.makedirs(args.out_dir, exist_ok=True)

    print(f'== Phase 2 ablation A-G == dataset={args.dataset} k={args.k_features} '
          f'variants={args.variants} quick={args.quick}')
    X, y, meta = load_dataset(args.dataset, data_path=args.data_path,
                              subjects=args.subjects)
    print(f'loaded {len(y)} epochs, {meta["subject"].nunique()} subjects, X {X.shape}')
    n_classes = 5

    splits = build_cv_splits(meta, args.n_splits)
    print(f'{len(splits)} subject-wise folds')

    fold_rows, subj_rows = [], []
    for fold_id, (train_idx, test_idx) in enumerate(splits):
        print(f'-- fold {fold_id}: train={len(train_idx)} test={len(test_idx)}')
        y_tr = y[train_idx]
        feats = extract_fold_features(X[train_idx], y_tr, X[test_idx], PHASE2_BANDS, FS)

        meta_test = meta.iloc[test_idx].reset_index(drop=True)
        y_te = y[test_idx]

        # Feature pipelines of every requested variant are fitted on the same
        # training fold; D/E/F/G share one extraction (band_tangent).
        fitted = {}
        for variant in args.variants:
            cfg = VARIANT_TABLE[variant]
            feat_key = cfg['features']
            if feat_key not in fitted:
                F_tr, F_te, dim = feats[feat_key]
                fitted[feat_key] = (F_tr, F_te, dim)
            F_tr, F_te, dim = fitted[feat_key]
            scaler, selector, clf, k_used = fit_variant_classifier(
                F_tr, y_tr, cfg['class_weight'], args.k_features, args.seed,
                STANDARDIZE[feat_key])
            proba = apply_variant_classifier(scaler, selector, clf, F_te)
            # Canonical stage axis: the SVC only emits a column per stage
            # present in the training fold, so re-index before any argmax
            # mapping (otherwise the recovered stage can be the wrong one).
            proba = canonicalize_proba(proba, clf.classes_, n_classes=n_classes)
            canonical_classes = np.arange(n_classes)
            raw_pred = canonical_classes[np.argmax(proba, axis=1)]

            if cfg['smoothing']:
                proba_s = smooth_proba_per_record(proba, meta_test,
                                                  window=args.smoothing_window)
            else:
                proba_s = proba
            if cfg['n1']:
                y_pred = n1_protected_predictions(proba, proba_s, canonical_classes)
            else:
                y_pred = canonical_classes[np.argmax(proba_s, axis=1)]

            fm = compute_metrics(y_te, y_pred, n_classes)
            fm.update({'variant': variant, 'fold': fold_id,
                       'raw_dim': int(dim), 'k_used': int(k_used),
                       'n_predict_N1': int(np.sum(y_pred == 1)),
                       'n_true_N1': int(np.sum(y_te == 1))})
            sdf = per_subject_metrics(meta_test, y_te, y_pred, n_classes)
            sdf.insert(0, 'variant', variant)
            sdf.insert(1, 'fold', fold_id)
            fold_rows.append(fm)
            subj_rows.append(sdf)
            print(f'    [{variant}] macro_f1={fm["macro_f1"]:.4f} '
                  f'acc={fm["accuracy"]:.4f} dim={dim} k={k_used}')

    fold_df = pd.DataFrame(fold_rows)
    subj_df = pd.concat(subj_rows, ignore_index=True)
    fold_df.to_csv(os.path.join(args.out_dir, 'per_fold_metrics.csv'), index=False)
    subj_df.to_csv(os.path.join(args.out_dir, 'per_subject_metrics.csv'), index=False)

    metric_cols = [c for c in CORE_METRIC_COLS if c in fold_df.columns]
    summary = mean_std_summary(fold_df, metric_cols, ['variant'])
    summary.to_csv(os.path.join(args.out_dir, 'summary_mean_std.csv'), index=False)

    ci = {}
    for variant in subj_df['variant'].unique():
        sub = subj_df[subj_df['variant'] == variant]
        ci[variant] = {
            'macro_f1': subject_ci_table(sub, 'macro_f1', n_boot=args.n_boot),
            'accuracy': subject_ci_table(sub, 'accuracy', n_boot=args.n_boot),
            'n1_f1': subject_ci_table(sub, 'stage_N1_f1', n_boot=args.n_boot),
            'rem_f1': subject_ci_table(sub, 'stage_REM_f1', n_boot=args.n_boot),
        }
    save_json(ci, os.path.join(args.out_dir, 'subject_ci.json'))

    save_json({
        'dataset': args.dataset,
        'variants': {v: VARIANT_TABLE[v] for v in args.variants},
        'k_features': args.k_features,
        'smoothing_window': args.smoothing_window,
        'seed': args.seed,
        'n_splits': len(splits),
        'subjects': int(meta['subject'].nunique()),
        'n_epochs': int(len(y)),
        'frequency_bands': PHASE2_BANDS,
        'protocol': 'dimension-controlled ablation, plan §3.5; band filtering '
                    'computed once per fold and shared by B/C/D',
        'dimension_note': 'raw dims differ by construction and are recorded per '
                          'fold; SelectKBest caps all variants at k_features; '
                          'sensitivity analysis over k recommended when raw '
                          'dims < k (report k_used).',
        'quick': bool(args.quick),
    }, os.path.join(args.out_dir, 'run_config.json'))

    print(f'done -> {args.out_dir}')


if __name__ == '__main__':
    main()
