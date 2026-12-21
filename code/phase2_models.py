"""Fair-baseline model constructors and controlled ablation feature pipelines.

Phase 2 of the BRB revision plan (§3.3 fair baselines, §3.5 ablation matrix A-G).

Fair protocol (epoch level):
  * no temporal smoothing anywhere in training/evaluation -- post-processing is
    evaluated separately (run_postprocessing_eval.py / ablation variants F-G);
  * class weighting is explicit per run (--class-weight {none, balanced});
  * deep models accept pre-registered seeds; SVM/RF models use CLASSICAL_SEED;
  * every SVM in Phase 2 uses the same kernel/C/probability configuration.

Ablation variants (same SVC + same SelectKBest budget everywhere):
  A  BroadbandRiemannSVM   -- single broadband covariance -> tangent space
  B  MultiBandCovEuclidSVM -- per-band covariance, Euclidean vectorization
  C  MultiBandPowerSVM     -- per-band log band-power
  D  MultiBandTangentSVM   -- per-band covariance -> Riemannian tangent space
  E  = D with class_weight='balanced'
  F  = E + generic smoothing (evaluated in run_ablation_matrix.py)
  G  = F + N1 protection   (evaluated in run_ablation_matrix.py)
"""
import numpy as np

from algorithms_collection import (
    apply_bandpass_filter,
    DeepSleepNetClassifier,
    TinySleepNetClassifier,
    SSCSleepNet,
    FilterBankTangentSpace,
    HandcraftedFeaturesRF,
    MDM,
    get_algorithm,
)
from config.algorithms_config import FS, RANDOM_STATE
from phase2_common import PHASE2_BANDS, CLASSICAL_SEED, DEEP_MODEL_KEYS

N_CLASSES_DEFAULT = 5


# ---------------------------------------------------------------------------
# Shared feature pipeline pieces (ablation A-D)
# ---------------------------------------------------------------------------

class _BandFeatureSVMBase:
    """Common structure: band features -> (scaler) -> SelectKBest -> same SVC."""

    def __init__(self, freq_bands=None, fs=FS, k_features=100, class_weight=None,
                 seed=CLASSICAL_SEED, standardize=False):
        from sklearn.svm import SVC
        from sklearn.feature_selection import SelectKBest, f_classif
        self.freq_bands = list(freq_bands) if freq_bands is not None else list(PHASE2_BANDS)
        self.fs = fs
        self.k_features = k_features
        self.class_weight = class_weight
        self.seed = seed
        self.standardize = standardize
        self.clf = SVC(kernel='rbf', C=1.0, probability=True,
                       class_weight=class_weight, random_state=seed)
        self.k_used_ = None
        self.dims_raw_ = None
        self.classes_ = None
        self._selector = None
        self._scaler = None

    # --- feature extraction to be provided by subclasses -------------------
    def _extract_fit(self, X, y):
        raise NotImplementedError

    def _extract_transform(self, X):
        raise NotImplementedError

    # --- sklearn-like interface --------------------------------------------
    def fit(self, X, y):
        F = self._extract_fit(X, y)
        self.dims_raw_ = int(F.shape[1])
        if self.standardize:
            from sklearn.preprocessing import StandardScaler
            self._scaler = StandardScaler().fit(F)
            F = self._scaler.transform(F)
        k = int(min(self.k_features, F.shape[1]))
        self.k_used_ = k
        from sklearn.feature_selection import SelectKBest, f_classif
        self._selector = SelectKBest(f_classif, k=k).fit(F, y)
        F_sel = self._selector.transform(F)
        self.clf.fit(F_sel, y)
        self.classes_ = np.asarray(self.clf.classes_)
        return self

    def _prepare(self, X):
        F = self._extract_transform(X)
        if self._scaler is not None:
            F = self._scaler.transform(F)
        return self._selector.transform(F)

    def predict(self, X):
        return self.clf.predict(self._prepare(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(self._prepare(X))


class BroadbandRiemannSVM(_BandFeatureSVMBase):
    """Variant A: single broadband covariance -> tangent space -> same SVC."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        self._cov = Covariances(estimator='oas')
        self._ts = TangentSpace(metric='riemann')

    def _extract_fit(self, X, y):
        cov = self._cov.fit_transform(X, y)
        return self._ts.fit_transform(cov, y)

    def _extract_transform(self, X):
        cov = self._cov.transform(X)
        return self._ts.transform(cov)


class MultiBandTangentSVM(_BandFeatureSVMBase):
    """Variants D/E: per-band covariance -> Riemannian tangent space -> same SVC."""

    def __init__(self, estimator='oas', metric='riemann', **kwargs):
        super().__init__(**kwargs)
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        self.estimator = estimator
        self.metric = metric
        self._covs = [Covariances(estimator=estimator) for _ in self.freq_bands]
        self._tss = [TangentSpace(metric=metric) for _ in self.freq_bands]

    def _extract_fit(self, X, y):
        feats = []
        for (lo, hi), cov, ts in zip(self.freq_bands, self._covs, self._tss):
            X_band = np.stack([apply_bandpass_filter(t, lo, hi, self.fs) for t in X])
            cov_b = cov.fit_transform(X_band, y)
            feats.append(ts.fit_transform(cov_b, y))
        return np.hstack(feats)

    def _extract_transform(self, X):
        feats = []
        for (lo, hi), cov, ts in zip(self.freq_bands, self._covs, self._tss):
            X_band = np.stack([apply_bandpass_filter(t, lo, hi, self.fs) for t in X])
            cov_b = cov.transform(X_band)
            feats.append(ts.transform(cov_b))
        return np.hstack(feats)


class MultiBandCovEuclidSVM(_BandFeatureSVMBase):
    """Variant B: per-band covariance, Euclidean upper-triangular vectorization.

    Same multiband information as D but WITHOUT the Riemannian mapping.
    Standardized before SelectKBest because raw covariance entries are small.
    """

    def __init__(self, estimator='oas', **kwargs):
        kwargs.setdefault('standardize', True)
        super().__init__(**kwargs)
        from pyriemann.estimation import Covariances
        self.estimator = estimator
        self._covs = [Covariances(estimator=estimator) for _ in self.freq_bands]

    def _vectorize(self, covs):
        n_ch = covs.shape[1]
        iu = np.triu_indices(n_ch, k=0)
        return np.stack([c[iu] for c in covs])

    def _covs_for(self, X):
        feats = []
        for (lo, hi), cov in zip(self.freq_bands, self._covs):
            X_band = np.stack([apply_bandpass_filter(t, lo, hi, self.fs) for t in X])
            feats.append(self._vectorize(cov.transform(X_band)))
        return np.hstack(feats)

    def _extract_fit(self, X, y):
        feats = []
        for (lo, hi), cov in zip(self.freq_bands, self._covs):
            X_band = np.stack([apply_bandpass_filter(t, lo, hi, self.fs) for t in X])
            cov_b = cov.fit_transform(X_band, y)
            feats.append(self._vectorize(cov_b))
        return np.hstack(feats)

    def _extract_transform(self, X):
        return self._covs_for(X)


class MultiBandPowerSVM(_BandFeatureSVMBase):
    """Variant C: per-band log band-power (log variance), standardized, same SVC."""

    def __init__(self, eps=1e-12, **kwargs):
        kwargs.setdefault('standardize', True)
        super().__init__(**kwargs)
        self.eps = eps

    def _power_for(self, X):
        feats = []
        for lo, hi in self.freq_bands:
            X_band = np.stack([apply_bandpass_filter(t, lo, hi, self.fs) for t in X])
            var = np.var(X_band, axis=2)  # (n, n_channels)
            feats.append(np.log(var + self.eps))
        return np.hstack(feats)

    def _extract_fit(self, X, y):
        return self._power_for(X)  # y unused; variance is unsupervised

    def _extract_transform(self, X):
        return self._power_for(X)


# ---------------------------------------------------------------------------
# Fair-protocol constructors
# ---------------------------------------------------------------------------

def make_fair_model(key, n_channels, n_times, n_classes=N_CLASSES_DEFAULT, fs=FS,
                    class_weight='none', seed=None, k_features=100):
    """Build an epoch-level model under the fair protocol.

    class_weight: 'none' (default fair protocol) or 'balanced' (uniform rule
    applied to every model that supports it; MDM has no weighting mechanism).
    seed: pre-registered seed; deep models cycle DEEP_SEEDS, classical models
    use CLASSICAL_SEED regardless (single fixed seed, documented in output).
    """
    cw = 'balanced' if class_weight == 'balanced' else None
    if key in DEEP_MODEL_KEYS:
        if key == 'DeepSleepNet':
            return DeepSleepNetClassifier(n_channels, n_times, n_classes=n_classes,
                                          seed=seed or CLASSICAL_SEED, class_weight=cw)
        if key == 'TinySleepNet':
            return TinySleepNetClassifier(n_channels, n_times, n_classes=n_classes,
                                          seed=seed or CLASSICAL_SEED, class_weight=cw)
        if key == 'SSC-SleepNet':
            return SSCSleepNet(n_channels, n_times, n_classes=n_classes,
                               seed=seed or CLASSICAL_SEED, class_weight=cw)
    if key == 'SCA-FBTS-epoch':
        # Published feature pipeline (8 bands, oas, riemann tangent, k=100),
        # epoch level: smoothing disabled, weighting controlled.
        return FilterBankTangentSpace(fs=fs, temporal_smoothing=False, class_weight=cw)
    if key == 'SCA-FBTS-full':
        # Published configuration for reference (balanced weighting + smoothing).
        return get_algorithm('SCA-FBTS', n_channels=n_channels, n_times=n_times,
                             n_classes=n_classes)
    if key == 'HandcraftedFeatures':
        return HandcraftedFeaturesRF(fs=fs,
                                     class_weight='balanced_subsample' if cw else None)
    if key == 'RiemannBroadband':
        return BroadbandRiemannSVM(k_features=k_features, class_weight=cw)
    if key == 'MDM':
        return MDM(estimator='oas', metric='riemann')
    raise ValueError(f'unknown fair-baseline model key: {key}')
