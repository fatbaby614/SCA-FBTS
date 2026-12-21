"""Phase 2 shared utilities.

Implements the shared protocol required by the BRB revision plan (§3.3-§3.5, §3.9):

* subject-wise GroupKFold CV identical to the production pipeline (evaluate_sleep);
* epoch-level metrics incl. stage-wise precision/recall/F1;
* per-(subject, recording) aggregation -> subject-level statistics;
* subject-level bootstrap 95% CIs (epochs are NEVER used as independent samples);
* generic temporal smoothing vs. the production N1-protected smoother, applied
  strictly within single recordings (no smoothing across subject boundaries).

All experimental numbers must come from results/ written by the run_* scripts.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from config.algorithms_config import RESULTS_PATH, RANDOM_STATE, FS

SLEEP_STAGES = ['W', 'N1', 'N2', 'N3', 'REM']

# 8-band configuration of the production SCA-FBTS pipeline. Must stay identical
# to FilterBankTangentSpace's default bands so ablation variants share the same
# prior as the published model.
PHASE2_BANDS = [
    (0.5, 4),    # Delta
    (4, 6),      # Low theta
    (6, 8),      # High theta
    (8, 10),     # Low alpha
    (10, 12),    # High alpha
    (12, 14),    # Sigma
    (14, 20),    # Low beta
    (20, 30),    # High beta
]

# Pre-registered fixed seeds (plan §3.3: >= 5 seeds for deep models, no cherry
# picking; classical models use a single fixed seed).
DEEP_SEEDS = [42, 43, 44, 45, 46]
CLASSICAL_SEED = RANDOM_STATE

DEEP_MODEL_KEYS = ['DeepSleepNet', 'TinySleepNet', 'SSC-SleepNet']

# Plan §3.3: simplified deep baselines must be explicitly renamed in reporting.
FAIR_DISPLAY_NAMES = {
    'DeepSleepNet': 'DeepSleepNet-inspired CNN baseline',
    'TinySleepNet': 'TinySleepNet-inspired CNN baseline',
    'SSC-SleepNet': 'CNN-Transformer baseline (this study)',
    'HandcraftedFeatures': 'Handcrafted features + RF baseline',
    'RiemannBroadband': 'Broadband covariance + tangent space, SVM',
    'MDM': 'MDM (minimum distance to mean, Riemannian)',
    'SCA-FBTS-epoch': 'SCA-FBTS features, epoch level, SVM',
    'SCA-FBTS-full': 'SCA-FBTS (published config)',
}


# ---------------------------------------------------------------------------
# Data loading / CV
# ---------------------------------------------------------------------------

def load_dataset(dataset_name, data_path=None, subjects=None):
    """Load a sleep dataset exactly like the production pipeline.

    `subjects` follows each production loader's convention (list); a bare int
    n is normalized to "the first n subjects" of that dataset
    (sleep_edf/dreams: 0-based indices; isruc: 1-indexed IDs).
    """
    from data_loader_sleep import load_sleep_dataset
    if isinstance(subjects, (int, np.integer)):
        n = int(subjects)
        subjects = list(range(1, n + 1)) if dataset_name == 'isruc' else list(range(n))
    X, y, meta = load_sleep_dataset(dataset_name, data_path=data_path, subjects=subjects)
    return X, y, meta


def build_cv_splits(meta, n_splits=5):
    """Subject-wise GroupKFold splits, deterministic, ascending test indices.

    Replicates the production subject-wise CV protocol: every subject appears
    in exactly one test fold; folds are deterministic (no shuffling).
    """
    from sklearn.model_selection import GroupKFold
    groups = np.asarray(meta['subject'].tolist())
    n_subjects = len(np.unique(groups))
    n_splits = int(min(n_splits, n_subjects))
    gkf = GroupKFold(n_splits=n_splits)
    splits = []
    for train_idx, test_idx in gkf.split(np.zeros(len(meta)), groups=groups):
        splits.append((np.sort(train_idx), np.sort(test_idx)))
    return splits


# ---------------------------------------------------------------------------
# Canonical stage axis
# ---------------------------------------------------------------------------

# Every model family exposes the probability axis differently:
#   * sklearn-style estimators (SVC, RF, MDM) return one column per class
#     PRESENT in the training fold (classes_ = sorted unique training labels);
#   * the deep nets always return one column per stage (0..n_classes-1),
#     because CrossEntropyLoss consumes the integer label as the target index.
# Both must be re-indexed onto the canonical 0..4 stage axis, otherwise
# `classes[np.argmax(proba, axis=1)]` silently returns the WRONG stage and
# stage-wise metrics become incomparable across models.
CANONICAL_N_CLASSES = len(SLEEP_STAGES)

# Algorithms whose stored predictions already include post-processing and are
# therefore NOT epoch-level baselines:
#   SCA-FBTS-full = the published configuration (class weighting + the
#   production N1-protected smoother). It is reported in the fair-baseline
#   table as the published reference row, but it must be excluded from the
#   post-processing evaluation (whose conditions would smooth it a second
#   time) and from the clinical analysis.
PUBLISHED_CONFIG_ALGOS = {'SCA-FBTS-full'}


def canonicalize_proba(proba, model_classes, n_classes=CANONICAL_N_CLASSES):
    """Re-index a model's probability columns onto the canonical stage axis.

    `model_classes[j]` is the stage label of probability column j. The result
    always has `n_classes` columns, where column c is the probability of
    canonical stage c (zeros for stages the model never saw).
    """
    proba = np.asarray(proba, dtype=float)
    model_classes = np.asarray(model_classes)
    if (proba.shape[1] == n_classes and len(model_classes) == n_classes
            and np.array_equal(model_classes, np.arange(n_classes))):
        return proba
    out = np.zeros((proba.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model_classes):
        out[:, int(c)] = proba[:, j]
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, n_classes=5):
    """Epoch-level metrics: overall + stage-wise (stage indices 0..n_classes-1)."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_score, recall_score, cohen_kappa_score)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'cohen_kappa': float(cohen_kappa_score(y_true, y_pred)),
    }
    labels = list(range(n_classes))
    prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for c in labels:
        out[f'stage_{SLEEP_STAGES[c]}_precision'] = float(prec[c])
        out[f'stage_{SLEEP_STAGES[c]}_recall'] = float(rec[c])
        out[f'stage_{SLEEP_STAGES[c]}_f1'] = float(f1s[c])
        out[f'stage_{SLEEP_STAGES[c]}_support'] = int(np.sum(y_true == c))
    return out


def per_subject_metrics(meta, y_true, y_pred, n_classes=5):
    """Aggregate epoch-level predictions per (subject, record_id).

    Returns a DataFrame with one row per recording. Metrics that are undefined
    for a recording (e.g. stage not present in the true hypnogram) are NaN so
    that dataset-level statistics later average only over defined values.
    """
    df = pd.DataFrame({
        'subject': np.asarray(meta['subject'].tolist()),
        'record_id': np.asarray(meta['record_id'].tolist()) if 'record_id' in meta else 0,
        'y_true': np.asarray(y_true),
        'y_pred': np.asarray(y_pred),
    })
    rows = []
    for (subj, rec), g in df.groupby(['subject', 'record_id'], sort=True):
        m = compute_metrics(g['y_true'].to_numpy(), g['y_pred'].to_numpy(), n_classes)
        # Stage-wise metrics are only meaningful when the stage is present in
        # the true hypnogram of this recording.
        for stage in SLEEP_STAGES[:n_classes]:
            if m[f'stage_{stage}_support'] == 0:
                m[f'stage_{stage}_precision'] = np.nan
                m[f'stage_{stage}_recall'] = np.nan
                m[f'stage_{stage}_f1'] = np.nan
        m['subject'] = subj
        m['record_id'] = rec
        m['n_epochs'] = len(g)
        rows.append(m)
    cols = ['subject', 'record_id', 'n_epochs'] + [c for c in rows[0] if c not in
            ('subject', 'record_id', 'n_epochs')]
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------------------
# Subject-level bootstrap statistics (plan §3.4/§3.9)
# ---------------------------------------------------------------------------

def subject_bootstrap_ci(values, n_boot=10000, seed=12345, statistic=np.mean):
    """Percentile bootstrap 95% CI over subject-level values.

    The resampling unit is the subject (recording), never the epoch.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float('nan'), float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(int(n_boot), len(v)))
    stats = statistic(v[idx], axis=1)
    point = float(statistic(v))
    return point, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def subject_ci_table(per_subject_df, metric_col='macro_f1', group_col=None,
                     n_boot=10000, seed=12345):
    """Bootstrap CI for a subject-level metric column, optionally per group.

    If group_col (e.g. 'seed') is given, values are first averaged over groups
    per subject so that each subject contributes exactly one value.
    """
    df = per_subject_df.copy()
    if group_col is not None and group_col in df.columns:
        df = df.groupby('subject', sort=True)[metric_col].mean().reset_index()
    values = df[metric_col].to_numpy(dtype=float)
    point, lo, hi = subject_bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return {'metric': metric_col, 'n_subjects': int(len(values)), 'point': point,
            'ci_low': lo, 'ci_high': hi}


# ---------------------------------------------------------------------------
# Per-recording temporal smoothing (plan §3.3 B / §3.5 F–G)
# ---------------------------------------------------------------------------

def record_segments(meta):
    """Contiguous (start, end) slices per (subject, record_id).

    Assumes epochs are stored in recording order (as produced by the loaders)
    and test indices are ascending. Asserts contiguity so smoothing never
    crosses recording boundaries silently.
    """
    subj = np.asarray(meta['subject'].tolist())
    rec = np.asarray(meta['record_id'].tolist()) if 'record_id' in meta else np.zeros(len(subj))
    keys = list(zip(subj.tolist(), rec.tolist()))
    n = len(keys)
    bounds = [0] + [i for i in range(1, n) if keys[i] != keys[i - 1]] + [n]
    segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    if len(segments) != len(set(keys)):
        raise ValueError('recordings are not contiguous in the test set; '
                         'per-recording smoothing would be invalid')
    return segments


def smooth_proba_per_record(y_proba, meta, window=3, causal=False):
    """Moving-average smoothing of class probabilities within each recording.

    Mirrors the production FilterBankTangentSpace convention:
    centered window -> origin=0, mode='reflect';
    causal window   -> origin=(window-1)//2, mode='nearest'.
    """
    y_proba = np.asarray(y_proba, dtype=float)
    out = y_proba.copy()
    origin = (window - 1) // 2 if causal else 0
    mode = 'nearest' if causal else 'reflect'
    for s, e in record_segments(meta):
        out[s:e] = uniform_filter1d(y_proba[s:e], size=window, axis=0,
                                    origin=origin, mode=mode)
    return out


def n1_protected_predictions(y_proba_raw, y_proba_smoothed, classes):
    """Production N1-protection rule on top of any smoothed probabilities.

    Epochs whose *raw* argmax is N1 keep their raw vote; all other epochs use
    the smoothed probabilities. This replicates the adaptive rescue rule of
    FilterBankTangentSpace.predict.
    """
    classes = np.asarray(classes)
    n1_idx = None
    for i, c in enumerate(classes):
        if int(c) == SLEEP_STAGES.index('N1'):
            n1_idx = i
            break
    if n1_idx is None:  # N1 not among training classes
        raw_votes = classes[np.argmax(y_proba_raw, axis=1)]
        return raw_votes
    raw_votes = classes[np.argmax(y_proba_raw, axis=1)]
    sm_votes = classes[np.argmax(y_proba_smoothed, axis=1)]
    is_n1_raw = raw_votes == classes[n1_idx]
    return np.where(is_n1_raw, raw_votes, sm_votes)


# ---------------------------------------------------------------------------
# Prediction persistence (used by post-processing / clinical analyses)
# ---------------------------------------------------------------------------

def save_predictions_npz(path, meta, y_true, y_pred, proba, classes, fold, algo, seed):
    np.savez_compressed(
        path,
        y_true=np.asarray(y_true, dtype=np.int16),
        y_pred=np.asarray(y_pred, dtype=np.int16),
        # float32 (not float16): float16 quantization can flip the argmax for
        # near-ties, so the persisted probabilities would disagree with the
        # persisted labels and pollute the smoothing-gain attribution.
        proba=np.asarray(proba, dtype=np.float32),
        classes=np.asarray(classes, dtype=np.int16),
        subject=np.asarray(meta['subject'].tolist()),
        record_id=np.asarray(meta['record_id'].tolist()) if 'record_id' in meta else np.zeros(len(y_true), dtype=int),
        # Stored per epoch (not as a 0-dim scalar) so that folds of the same
        # (algo, seed) can be concatenated and so that readers can mask by
        # fold: z['fold'] == fold.
        fold=np.full(len(y_true), int(fold), dtype=np.int16),
        algo=np.str_(algo),
        seed=np.int16(seed),
    )


def load_predictions_npz(path):
    z = np.load(path, allow_pickle=False)
    return z


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def phase2_output_dir(experiment, dataset=None, base=None):
    """results/phase2/<experiment>/<dataset>/[<timestamp>_...]"""
    root = base if base is not None else os.path.join(RESULTS_PATH, 'phase2', experiment)
    if dataset is not None:
        root = os.path.join(root, dataset)
    os.makedirs(root, exist_ok=True)
    return root


def save_json(obj, path):
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, default=_default)
    return path


def aggregate_over_seeds(per_subject_df, metric_cols, seed_col='seed'):
    """Mean over seeds per subject (so each subject contributes one value)."""
    df = per_subject_df.copy()
    if seed_col in df.columns:
        return df.groupby('subject', sort=True)[list(metric_cols)].mean().reset_index()
    return df.groupby('subject', sort=True)[list(metric_cols)].mean().reset_index()


def mean_std_summary(fold_df, metric_cols, group_cols):
    """Mean/SD across seeds and folds for the given metric columns."""
    g = fold_df.groupby(group_cols)[list(metric_cols)]
    mean = g.mean().add_suffix('_mean')
    std = g.std(ddof=1).fillna(0.0).add_suffix('_std')
    return pd.concat([mean, std], axis=1).reset_index()


def timestamp():
    return time.strftime('%Y%m%d_%H%M%S')
