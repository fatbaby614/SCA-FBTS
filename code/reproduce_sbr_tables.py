"""Verify the SBR tables and figures from the distributed derived observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyse_sbr_change import summarise
from plot_sbr_agreement import plot


def recording_summary(nights):
    rows = []
    for dataset, records in nights.groupby("dataset"):
        np.testing.assert_array_equal(records.error_min,
                                      records.wake_as_sleep_min - records.sleep_as_wake_min)
        np.testing.assert_array_equal(records.error_min,
                                      records.predicted_sleep_min - records.reference_sleep_min)
        by_person = records.assign(absolute=records.error_min.abs()).groupby("subject")
        counts = by_person.agg(n=("error_min", "size"), bias=("error_min", "sum"),
                               mae=("absolute", "sum")).to_numpy()
        draws = np.random.default_rng(12345).integers(len(counts), size=(10000, len(counts)))
        draws = counts[draws].sum(axis=1)
        for index, name in [(1, "bias"), (2, "MAE")]:
            lo, hi = np.quantile(draws[:, index] / draws[:, 0], [.025, .975])
            rows.append(dict(dataset=dataset, metric=name, estimate=counts[:, index].sum()/len(records),
                             ci_low=lo, ci_high=hi, n_units=len(records), n_subjects=len(counts),
                             n_over_30_min=int((records.error_min.abs() > 30).sum())))
    return pd.DataFrame(rows)


def reproduce(data_dir, figure_dir=None):
    nights = pd.read_csv(data_dir / "per_recording.csv")
    nights = nights[nights.model == "SCA-FBTS"]
    observed = recording_summary(nights)
    expected = pd.read_csv(data_dir / "cluster_summary.csv")
    expected = expected[(expected.model == "SCA-FBTS") & (expected.unit == "recording")
                        & expected.metric.isin(["bias", "MAE"])]
    def ordered(frame, keys):
        return frame.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(observed, ["dataset", "metric"]),
                                  ordered(expected[observed.columns], ["dataset", "metric"]),
                                  check_dtype=False, rtol=1e-10, atol=1e-10)

    pairs = pd.read_csv(data_dir / "change_intervals.csv")
    np.testing.assert_array_equal(pairs.error_min, pairs.predicted_change_min - pairs.reference_change_min)
    estimates = summarise(pairs)
    expected = pd.read_csv(data_dir / "change_estimates.csv")
    order = ["model", "hours", "cohort", "interval", "metric"]
    pd.testing.assert_frame_equal(ordered(estimates, order), ordered(expected, order), check_dtype=False,
                                  rtol=1e-10, atol=1e-10)
    print(observed.round(2).to_string(index=False))
    main = estimates[(estimates.model == "SCA-FBTS") & (estimates.cohort == "95pct") & (estimates.hours == 6)]
    print(main[["n", "interval", "metric", "estimate", "low", "high"]].round(2).to_string(index=False))
    group = pairs[(pairs.model == "SCA-FBTS") & (pairs.hours == 6) & (pairs.coverage >= .95)]
    wide = group.pivot(index="subject", columns="interval", values="error_min")
    shared = group[group.interval == "shared"]
    reversal = shared[shared.reference_change_min * shared.predicted_change_min < 0]
    print("Six-hour shared versus within, identical signed errors:", (wide.within == wide.shared).sum())
    print("Maximum signed-error difference in minutes:", (wide.within - wide.shared).abs().max())
    print("Opposite directions:", len(reversal), "of", len(shared))
    print("Absolute reference changes among reversals (min/median/max):",
          reversal.reference_change_min.abs().agg(["min", "median", "max"]).to_list())
    if figure_dir is not None:
        plot(data_dir, figure_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing the derived CSV files")
    parser.add_argument("--figures", type=Path, help="Optional output directory for regenerated figures")
    args = parser.parse_args()
    reproduce(args.data, args.figures)
