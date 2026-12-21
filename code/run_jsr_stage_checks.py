"""Paired offline smoothing checks and a source-only refit of the transfer model.

Run one dataset at a time. PYTHONPATH can point to the original experiment code
when this file is run from a separate results directory.
"""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC

import algorithms_collection as algorithms
import data_loader_sleep as loader
from phase2_common import n1_protected_predictions, smooth_proba_per_record

STAGES = ("W", "N1", "N2", "N3", "REM")
ARCHIVES = {"isruc": "oof_predictions_isruc_SCA-FBTS_20261201_035905.npz",
            "dreams": "oof_predictions_dreams_SCA-FBTS_20261201_041947.npz"}


def covariances(epochs, model):
    """Filtering and OAS act on single epochs and use no cohort parameters."""
    result = []
    for low, high in model.freq_bands:
        blocks = []
        for start in range(0, len(epochs), 128):
            part = epochs[start:start+128]
            filtered = algorithms.apply_bandpass_filter(part, low, high, model.fs)
            if start == 0:
                independently = algorithms.apply_bandpass_filter(part[0], low, high, model.fs)
                np.testing.assert_array_equal(filtered[0], independently)
            blocks.append(Covariances(estimator=model.estimator).transform(filtered))
        result.append(np.concatenate(blocks))
        print(f"Prepared {low}--{high} Hz covariance for {len(epochs)} epochs", flush=True)
    return result


def train_predict(train_cov, test_cov, train, test, truth, model, cache_mib):
    train_bands, test_bands = [], []
    for train_band, test_band in zip(train_cov, test_cov):
        mapper = TangentSpace(metric=model.metric)
        train_bands.append(mapper.fit_transform(train_band[train], truth))
        test_bands.append(mapper.transform(test_band[test]))
    xtrain, xtest = np.hstack(train_bands), np.hstack(test_bands)
    selector = SelectKBest(f_classif, k=min(xtrain.shape[1], model.n_features))
    classifier = SVC(kernel="rbf", C=1, class_weight=model.class_weight,
                     probability=True, random_state=42, cache_size=cache_mib)
    print(f"Fitting source/training SVM on {len(truth)} epochs", flush=True)
    classifier.fit(selector.fit_transform(xtrain, truth), truth)
    np.testing.assert_array_equal(classifier.classes_, np.arange(5))
    return classifier.predict_proba(selector.transform(xtest))


def score_fold(data, protected, ordinary, truth):
    """One row per held-out participant and arm, with sufficient integer counts."""
    rows = []
    for who, indices in data.groupby("subject", sort=False).indices.items():
        for arm, pred in [("F", ordinary), ("G", protected)]:
            y, p = truth[indices], pred[indices]
            rows.append(dict(person=str(who), arm=arm, epochs=len(y), correct=int((p == y).sum()),
                             reference_N1=int((y == 1).sum()), predicted_N1=int((p == 1).sum()),
                             correct_N1=int(((p == 1) & (y == 1)).sum())))
    return rows


def within(args, report):
    is_isruc = args.dataset == "isruc"
    folder = args.data_root / ("ISRUC-SLEEP" if is_isruc else "DREAMS/DatabasePatients")
    subjects = list(range(1, 41)) if is_isruc else list(range(27))
    x, y, meta = loader.load_sleep_dataset(args.dataset, data_path=str(folder), subjects=subjects)
    people = meta.subject.astype(str).to_numpy()
    archive = args.results_root / ARCHIVES[args.dataset]
    if not archive.is_file():
        archive = args.results_root / "jsr/scoring_followup_20261203" / args.dataset / "fold_check.npz"
    with np.load(archive, allow_pickle=archive.name != "fold_check.npz") as old:
        if "oof_true" in old:
            np.testing.assert_array_equal(y, old["oof_true"])
        else:
            # The release leaves reference scores with the original PSG providers.
            digest = hashlib.sha256(np.asarray(y, dtype=np.uint8).tobytes()).hexdigest()
            assert digest == old["reference_sha256"].item()
        np.testing.assert_array_equal(people, old["subject"].astype(str))
        folds, archived = old["fold"].copy(), old["oof_pred"].copy()
    model = algorithms.get_algorithm("SCA-FBTS", x.shape[1], x.shape[2], n_classes=5, fs=100)
    cov = covariances(x, model)
    del x
    ordinary = np.full(len(y), -1, dtype=np.int8)
    protected = np.full_like(ordinary, -1)
    archived_rule = np.full_like(ordinary, -1)
    raw_top = np.full_like(ordinary, -1)
    rows = []
    for fold in sorted(np.unique(folds)):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        assert set(people[train]).isdisjoint(people[test])
        raw = train_predict(cov, cov, train, test, y[train], model, args.cache_mib)
        current = meta.iloc[test].reset_index(drop=True)
        smoothed = smooth_proba_per_record(raw, current, window=3)
        ordinary[test] = smoothed.argmax(axis=1)
        protected[test] = n1_protected_predictions(raw, smoothed, np.arange(5))
        raw_top[test] = raw.argmax(axis=1)
        archived_rule[test] = n1_protected_predictions(
            raw, uniform_filter1d(raw, 3, axis=0, mode="reflect"), np.arange(5))
        assert np.all(protected[test][ordinary[test] == 1] == 1)
        rows.extend(dict(dataset=args.dataset, fold=int(fold), **row)
                    for row in score_fold(current, protected[test], ordinary[test], y[test]))
        print(f"Completed fold {fold}, archived-convention differences "
              f"{int((archived_rule[test] != archived[test]).sum())}", flush=True)
    report.update(n_people=len(set(people)), n_epochs=len(y),
                  historical_fold_rule_mismatches=int((archived_rule != archived).sum()),
                  recording_boundary_changes=int((protected != archived_rule).sum()))
    np.savez_compressed(args.output / "held_out.npz", reference=y.astype(np.int8),
                        person=people.astype(str), fold=folds, raw_top=raw_top,
                        ordinary=ordinary, protected=protected, historical_rule=archived_rule)
    pd.DataFrame(rows).to_csv(args.output / "participant_counts.csv", index=False)


def transfer(args, report):
    source = args.data_root / "sleep-edf-database-expanded-1.0.0"
    x, y, meta = loader.load_sleep_dataset("sleep_edf", data_path=str(source), subjects=None,
                                         select_channels=["EEG Fpz-Cz", "EEG Pz-Oz"])
    assert x.shape == (166513, 2, 3000) and meta.subject.nunique() == 72
    sd_source = x.std(axis=(0, 2))
    np.testing.assert_allclose(sd_source, [18.467, 10.380], rtol=0, atol=.00051)
    model = algorithms.get_algorithm("SCA-FBTS", 2, 3000, n_classes=5, fs=100)
    source_cov = covariances(x, model)
    del x
    # The November transfer log used native filtered 200-Hz target epochs,
    # then resampled each epoch. Within-ISRUC validation resampled whole records.
    with patch.object(loader, "FS", 200):
        target, ref, meta = loader.load_sleep_dataset(
            "isruc", data_path=str(args.data_root / "ISRUC-SLEEP"), subjects=list(range(1, 20)),
            select_channels=["F3", "O1"])
    assert target.shape == (16248, 2, 6000) and meta.subject.nunique() == 18
    sd_target = target.std(axis=(0, 2))
    np.testing.assert_allclose(sd_target, [17.938, 18.683], rtol=0, atol=.00051)
    target_100 = resample_poly(target, 1, 2, axis=2)
    del target
    target_cov = covariances(target_100, model)
    del target_100
    raw = train_predict(source_cov, target_cov, slice(None), slice(None), y, model, args.cache_mib)
    pred = n1_protected_predictions(raw, uniform_filter1d(raw, 3, axis=0, mode="reflect"), np.arange(5))
    rows = []
    for who, idx in meta.groupby("subject", sort=False).indices.items():
        cm = np.bincount(5 * ref[idx] + pred[idx], minlength=25).reshape(5, 5)
        for i, stage in enumerate(STAGES):
            rows.append(dict(person=str(who), reference=stage, **dict(zip(STAGES, cm[i]))))
    frame = pd.DataFrame(rows)
    pooled = frame.groupby("reference")[list(STAGES)].sum().loc[list(STAGES)].to_numpy()
    original = pd.read_csv(args.results_root / "common/cross_dataset_confusion_SCA-FBTS.csv",
                           index_col=0).to_numpy()
    np.testing.assert_array_equal(pooled.sum(axis=1), original.sum(axis=1))
    report.update(n_people=meta.subject.nunique(), n_epochs=len(ref),
                  source_sd_uV=sd_source.tolist(), target_native_sd_uV=sd_target.tolist(),
                  archived_cells_equal=int((pooled == original).sum()), refit_matrix=pooled.tolist(),
                  archived_matrix=original.tolist())
    frame.to_csv(args.output / "participant_confusions.csv", index=False)
    np.savez_compressed(args.output / "target_calls.npz", reference=ref.astype(np.int8),
                        predicted=pred.astype(np.int8), person=meta.subject.astype(str).to_numpy(dtype=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["transfer", "isruc", "dreams"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-mib", type=int, default=2048)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    script_files = [Path(__file__), Path(algorithms.__file__), Path(loader.__file__)]
    report = dict(dataset=args.dataset, seed=42, smoothing_window=3,
                  versions={pkg: version(pkg) for pkg in ["numpy", "scipy", "scikit-learn", "pyriemann", "mne", "pyEDFlib"]},
                  scripts_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in script_files})
    if args.dataset == "transfer":
        transfer(args, report)
    else:
        within(args, report)
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Finished", args.dataset, flush=True)


if __name__ == "__main__":
    main()
