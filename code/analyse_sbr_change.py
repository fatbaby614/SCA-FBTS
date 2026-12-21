"""Reconstruct the SBR paired comparisons from archived held-out calls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

def check_archives(root, saved):
    from analyse_scored_sleep_duration import analyse, paired_nights
    from build_jsr_tables import OOF

    for path in OOF.values():
        with np.load(path, allow_pickle=True) as archive:
            assignment = pd.DataFrame({"person": archive["subject"], "fold": archive["fold"]})
            assert assignment.fold.nunique() == 5
            assert assignment.groupby("person").fold.nunique().eq(1).all()
    nights, gaps = analyse(root)
    pairs = paired_nights(nights)
    for name, frame, keys in [
        ("per_recording", nights, ["dataset", "record", "model"]),
        ("internal_gaps", gaps, ["dataset", "record", "gap_start_s"]),
        ("paired_nights", pairs, ["subject", "model"]),
    ]:
        prior = pd.read_csv(saved / f"{name}.csv")
        for comparison in (frame, prior):
            if "record" in comparison:
                comparison["record"] = comparison.record.astype(str)
        pd.testing.assert_frame_equal(frame.sort_values(keys).reset_index(drop=True),
                                      prior.sort_values(keys).reset_index(drop=True),
                                      check_dtype=False)
    return pairs


def minutes(frame, model):
    return frame[["reference", model]].sum().to_numpy(dtype=float) / 2


def rebuild(root, saved):
    from analyse_lights_off_windows import load_records

    pairs = check_archives(root, saved)
    records, _ = load_records(root / "sleep-edf-database-expanded-1.0.0", range(42, 47))
    previous = pd.read_csv(saved / "window_pairs.csv").set_index(["subject", "model", "hours"])
    seeds = pd.read_csv(saved / "tiny_five_seed_6h.csv").set_index(["subject", "seed"])
    output = []
    for row in pairs[pairs.model == "SCA-FBTS"].itertuples():
        first, second = records[row.record_1], records[row.record_2]
        for hours in (4, 6, 8):
            slots = [f.loc[(f.index >= 0) & (f.index < hours * 3600)] for f in (first, second)]
            common = slots[0].index.intersection(slots[1].index)
            coverage = len(common) / (120 * hours)
            for model in first.columns.drop("reference"):
                if hours != 6 and model != row.model:
                    continue
                windows = {
                    "original": (first, second),
                    "within": slots,
                    "shared": (first.loc[common], second.loc[common]),
                }
                for name, (one, two) in windows.items():
                    ref, pred = minutes(two, model) - minutes(one, model)
                    error = pred - ref
                    if model == row.model:
                        if name == "original":
                            np.testing.assert_array_equal([ref, pred, error], [
                                row.change_reference_sleep_min, row.change_predicted_sleep_min, row.error_min])
                        elif name == "shared":
                            existing = previous.loc[(row.subject, model, hours)]
                            np.testing.assert_array_equal([len(common), ref, pred, error], [
                                existing.common_epochs, existing.reference_change_min,
                                existing.predicted_change_min, existing.error_min])
                    elif hours == 6 and coverage >= .95 and name != "within":
                        seed = int(model.rsplit(" ", 1)[-1])
                        field = "original_error" if name == "original" else "window_error"
                        assert error == seeds.loc[(row.subject, seed), field]
                    output.append(dict(subject=row.subject, model=model, hours=hours, interval=name,
                                       common_epochs=len(common), coverage=coverage, epochs_1=len(one),
                                       epochs_2=len(two), reference_change_min=ref,
                                       predicted_change_min=pred, error_min=error))
    return pd.DataFrame(output)


def mean_ci(values, draws):
    values = np.asarray(values, dtype=float)
    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(estimate=values.mean(), low=lo, high=hi)


def summarise(data):
    eligible = data[(data.model == "SCA-FBTS") & (data.coverage >= .95)]
    common_people = set(eligible.groupby("subject").hours.nunique().loc[lambda x: x == 3].index)
    rows = []
    for (model, hours), frame in data.groupby(["model", "hours"], sort=False):
        for cohort, mask in [
            ("all_pairs", frame.subject.notna()), ("95pct", frame.coverage >= .95),
            ("complete", frame.coverage == 1), ("fixed_95pct", frame.subject.isin(common_people)),
        ]:
            group = frame.loc[mask].sort_values(["subject", "interval"])
            signed = group.pivot(index="subject", columns="interval", values="error_min")
            reference = group.pivot(index="subject", columns="interval", values="reference_change_min")
            absolute = signed.abs()
            draws = np.random.default_rng(12345).integers(len(signed), size=(10000, len(signed)))
            for interval in ("original", "within", "shared"):
                measures = {
                    "bias": signed[interval], "mae": absolute[interval],
                    "no_change_mae": reference[interval].abs(),
                    "mae_minus_no_change": absolute[interval] - reference[interval].abs(),
                    "mae_minus_original": absolute[interval] - absolute.original,
                    "mae_minus_within": absolute[interval] - absolute.within,
                }
                for metric, values in measures.items():
                    rows.append(dict(model=model, hours=hours, cohort=cohort, interval=interval,
                                     metric=metric, n=len(signed), **mean_ci(values, draws)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-root", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results/scored_sleep_duration")
    args = parser.parse_args()
    results = rebuild(args.sleep_root, args.result_dir)
    summary = summarise(results)
    results.to_csv(args.result_dir / "change_intervals.csv", index=False)
    summary.to_csv(args.result_dir / "change_estimates.csv", index=False)
