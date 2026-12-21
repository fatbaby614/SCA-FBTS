"""Refresh the five-seed Sleep-EDF check and draw the current SBR figures."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyse_lights_off_windows import load_records
from analyse_sbr_change import rebuild, summarise
from plot_sbr_agreement import ROOT, plot


def seed_check(sleep_root, result_dir):
    records, _ = load_records(sleep_root, range(42, 47))
    windows = pd.read_csv(result_dir / "window_pairs.csv")
    selected = windows[(windows.model == "SCA-FBTS") & (windows.hours == 6) & (windows.coverage >= .95)]
    rows = []
    for pair in selected.itertuples():
        first, second = records[pair.record_1], records[pair.record_2]
        shared = first.index.intersection(second.index)
        shared = shared[(shared >= 0) & (shared < 6 * 3600)]
        assert len(shared) == pair.common_epochs
        for seed in range(42, 47):
            key = f"TinySleepNet (CNN-only), seed {seed}"
            def error(frame):
                return (int(frame[key].sum()) - int(frame.reference.sum())) / 2
            rows.append(dict(subject=pair.subject, seed=seed,
                             original_error=error(second) - error(first),
                             window_error=error(second.loc[shared]) - error(first.loc[shared])))
    checks = pd.DataFrame(rows).sort_values(["seed", "subject"])
    checks.to_csv(result_dir / "tiny_five_seed_6h.csv", index=False)
    return checks.groupby("seed")[["original_error", "window_error"]].agg(lambda v: np.abs(v).mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-edf-root", type=Path, required=True)
    args = parser.parse_args()
    result_dir = ROOT / "results/scored_sleep_duration"
    print(seed_check(args.sleep_edf_root, result_dir).round(2))
    observations = rebuild(args.sleep_edf_root.parent, result_dir)
    observations.to_csv(result_dir / "change_intervals.csv", index=False)
    summarise(observations).to_csv(result_dir / "change_estimates.csv", index=False)
    plot(result_dir, ROOT / "paper/SleepAndBiologicalRhythms")
