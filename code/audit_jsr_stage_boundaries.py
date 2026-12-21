"""Locate held-out N1 errors on the original, within-recording reference grid."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_jsr_recordings import audit_dreams, audit_isruc, audit_sleep_edf, digest
from build_jsr_sleep_science_tables import CHECKS
from build_jsr_tables import AUDIT, OOF


def scan(dataset, root, counts):
    with np.load(CHECKS / dataset / "fold_check.npz", allow_pickle=False) as archive:
        ids, predictions = archive["record_id"], archive["oof_pred"]
        checks = dict(zip(archive["record_keys"], archive["record_sha256"], strict=True))
    rows = []

    def locate(record, starts, stages):
        idx = ids == record
        assert digest(stages) == checks[record] and len(stages) == idx.sum()
        p = predictions[idx][1:-1]
        y = stages[1:-1]
        adjacent = np.diff(starts) == 30
        eligible = adjacent[:-1] & adjacent[1:]
        change = (stages[:-2] != y) | (stages[2:] != y)
        for stratum, keep in [("change", eligible & change), ("interior", eligible & ~change)]:
            true_n1, called_n1 = y[keep] == 1, p[keep] == 1
            rows.append(dict(dataset=dataset, record=record, stratum=stratum,
                             reference_N1=int(true_n1.sum()), other_reference=int((~true_n1).sum()),
                             correct_N1=int((true_n1 & called_n1).sum()),
                             false_N1=int((~true_n1 & called_n1).sum())))

    if dataset == "sleep_edf":
        audit_sleep_edf(root / "sleep-edf-database-expanded-1.0.0/sleep-cassette", locate, checks)
    elif dataset == "isruc":
        audit_isruc(root / "ISRUC-SLEEP/subgroup1", counts, locate)
    else:
        audit_dreams(root / "DREAMS/DatabasePatients", counts, locate)
    frame = pd.DataFrame(rows)
    assert set(frame.record) == set(ids) and len(frame) == 2 * len(set(ids))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-root", type=Path, required=True)
    args = parser.parse_args()
    people = pd.read_csv(AUDIT / "participant_stage_support.csv", dtype={"person": str})
    frames = [scan(ds, args.sleep_root, people[people.dataset == ds].set_index("person")) for ds in OOF]
    result = pd.concat(frames, ignore_index=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    result.to_csv(AUDIT / "reference_boundary_counts.csv", index=False)
    print(result.groupby(["dataset", "stratum"]).sum(numeric_only=True))


if __name__ == "__main__":
    main()
