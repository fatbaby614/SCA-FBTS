"""Rebuild the numerical checks for Tables S12/S13 and the two influence examples.

With no arguments, read only the public results. To prepare a fresh release from
summarize_brb_followup.py use --summary PRIVATE_SUMMARY --tables NEW_DIRECTORY.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMMON = Path(__file__).resolve().parents[1] / "results/common"
PUBLIC = COMMON / "brb_recheck/posthoc"
STAGES = ["W", "N1", "N2", "N3", "REM"]
SCORES = ["accuracy", "macro_f1"] + [stage + "_f1" for stage in STAGES]
MODELS = ["sca", "rf", "deep"]


def export(summary, dest):
    """Keep only aggregate results and matched scores without IDs or timestamps."""
    dest.mkdir(parents=True, exist_ok=True)
    for stem in ["continuity_folds", "continuity_contrasts", "continuity_summary",
                 "matched_contrasts", "matched_summary", "matched_folds"]:
        frame = pd.read_csv(summary / (stem + ".csv"))
        if stem == "matched_folds":
            grid = pd.read_csv(summary / "isruc_folds.csv")
            sizes = grid[grid.rule == "historical"].set_index("fold").epochs
            frame["epochs"] = frame.fold.map(sizes)
        assert not set(frame.columns) & {"record", "record_id", "subject", "onset_s"}
        frame.to_csv(dest / (stem + ".csv"), index=False, float_format="%.12g")
    paired = pd.read_csv(summary / "matched_paired.csv")
    # Keep the original within-model row order for the seeded resampling.
    cols = ["model", "within_acc", "frozen_acc", "within_mf1", "frozen_mf1"]
    paired[cols].to_csv(dest / "paired_scores.csv", index=False, float_format="%.12g")
    rows = []
    for tag in MODELS:
        with np.load(summary / f"matched_{tag}_paired.npz") as z:
            for method in ["within_F3O1", "frozen"]:
                cm = np.bincount(z["y_true"].astype(int)*5 + z[method], minlength=25).reshape(5, 5)
                for stage, counts in zip(STAGES, cm):
                    rows.append(dict(model=tag, method=method, reference=stage, **dict(zip(STAGES, counts))))
    pd.DataFrame(rows).to_csv(dest / "matched_confusion.csv", index=False)


def continuity(path):
    folds = pd.read_csv(path / "continuity_folds.csv")
    contrasts = pd.read_csv(path / "continuity_contrasts.csv")
    summary = pd.read_csv(path / "continuity_summary.csv")
    metrics = folds.columns[4:].tolist()
    assert len(contrasts) == 9 and len(folds) == 45
    means = folds.groupby(["db", "rule"])[metrics].mean()
    target = summary[summary.summary == "fold_mean"].set_index(["db", "rule"])
    np.testing.assert_allclose(means, target.loc[means.index, metrics], atol=1e-8)
    for c in contrasts.itertuples():
        assert c.changed == c.corrected + c.new_errors + c.wrong_to_wrong
        assert c.changed <= c.exposed
        delta = means.loc[c.db, c.current] - means.loc[c.db, c.previous]
        np.testing.assert_allclose(delta, [getattr(c, k) for k in metrics], atol=1e-8)
        block = summary[(summary.db == c.db) & (summary.summary == "pooled")].set_index("rule")
        net = (block.loc[c.current, "accuracy"] - block.loc[c.previous, "accuracy"]) * c.epochs/100
        np.testing.assert_allclose(net, c.corrected - c.new_errors, atol=1e-6)
        print(c.db, c.contrast, "changed", c.changed, "accuracy (pp)", round(delta.accuracy, 4))


def matched(path):
    scores = pd.read_csv(path / "paired_scores.csv")
    table = pd.read_csv(path / "matched_contrasts.csv").set_index(["model", "metric"])
    summary = pd.read_csv(path / "matched_summary.csv").set_index(["model", "method", "summary"])
    cms = pd.read_csv(path / "matched_confusion.csv").set_index(["model", "method", "reference"]).sort_index()
    folds = pd.read_csv(path / "matched_folds.csv")
    samples = np.random.default_rng(12345).integers(18, size=(10000, 18))
    for model in MODELS:
        s = scores[scores.model == model]
        f = folds[folds.model == model].sort_values("fold")
        assert len(s) == 18 and f.target_n.tolist() == [1, 3, 4, 6, 4]
        assert (f.train_n + f.test_n == 39).all() and f.test_n.sum() == 39
        assert f.epochs.sum() == 35366 and f.target_epochs.sum() == 16248
        for name, key in [("accuracy", "acc"), ("macro_f1", "mf1")]:
            x, y = s["within_" + key].to_numpy(), s["frozen_" + key].to_numpy()
            delta = x-y
            q = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5])
            r = table.loc[model, name]
            np.testing.assert_allclose([x.mean(), y.mean(), delta.mean(), *q],
                                       [r.within, r.frozen, r.within_minus_frozen, r.ci_low, r.ci_high], atol=1e-8)
            assert (sum(delta > 0), sum(delta == 0), sum(delta < 0)) == (r.within_better, r.equal, r.frozen_better)
            print(model, name, "within - frozen (pp)", round(delta.mean(), 2), np.round(q, 2))
        for method in ["within_F3O1", "frozen"]:
            m = cms.loc[(model, method)].loc[STAGES, STAGES].to_numpy()
            assert m.sum() == 16248
            f1 = 200*np.diag(m)/(m.sum(0)+m.sum(1))
            metrics = [100*m.trace()/m.sum(), f1.mean(), *f1, 100*m[:, 0].sum()/m.sum()]
            row = summary.loc[(model, method, "pooled"), SCORES + ["wake_share"]]
            np.testing.assert_allclose(row, metrics, atol=1e-8)


def influence():
    """Omit test scores, keeping the fitted models and five fold weights fixed."""
    bands = COMMON / "band_analysis_oof"
    channels = COMMON / "channel_analysis_oof/dreams/2ch/20261219_022329/oof"
    isruc = bands / "isruc/20261218_095827/oof"
    tests = [("ISRUC high beta vs delta", isruc, "only_high_beta", "only_delta"),
             ("DREAMS central vs pair", channels, "only_1", "all_channels")]
    for db, tag in [("sleep_edf", "20261218_fast"), ("isruc", "20261218_095827"),
                    ("dreams", "20261218_095827")]:
        tests.append((db + " delta removal loss", bands/db/tag/"oof", "all_bands", "no_delta"))
    for name, root, first, second in tests:
        with np.load(root/(first+".npz"), allow_pickle=True) as a, np.load(root/(second+".npz"), allow_pickle=True) as b:
            for k in ("y_true", "fold", "subject"):
                np.testing.assert_array_equal(a[k], b[k])
            fold, person = a["fold"], a["subject"].astype(str)
            d = 100*((a["y_pred"] == a["y_true"]).astype(int) - (b["y_pred"] == b["y_true"]))
        ids = np.unique(person)
        def estimate(keep):
            return np.mean([d[keep & (fold == f)].mean() for f in np.unique(fold)])
        individual = np.array([d[person == code].mean() for code in ids])
        estimates = [estimate(person != code) for code in ids]
        print(name, "full, median, higher, lower, omission range (pp)",
              round(estimate(np.ones(len(d), bool)), 4), round(np.median(individual), 4),
              sum(individual > 0), sum(individual < 0), np.round([min(estimates), max(estimates)], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--tables", type=Path, default=PUBLIC)
    args = parser.parse_args()
    if args.summary:
        export(args.summary, args.tables)
    continuity(args.tables)
    matched(args.tables)
    influence()
