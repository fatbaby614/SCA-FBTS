"""Compare the original scoring grids with the JSR held-out references."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from build_jsr_tables import AUDIT, OOF, STAGES, matrix, stage_f1


def digest(labels):
    return hashlib.sha256(np.asarray(labels, dtype=np.uint8).tobytes()).hexdigest()


def reference_counts():
    rows = []
    for dataset, path in OOF.items():
        with np.load(path, allow_pickle=True) as data:
            y, pred = ((data["y_true"], data["y_pred"]) if dataset == "sleep_edf"
                       else (data["oof_true"], data["oof_pred"]))
            people = data["subject"].astype(str)
            for person in np.unique(people):
                selected = people == person
                cm = matrix(y[selected], pred[selected])
                available = cm.sum(axis=0) + cm.sum(axis=1) > 0
                row = dict(dataset=dataset, person=person, n=int(cm.sum()),
                           correct_N1=int(cm[1, 1]), predicted_N1=int(cm[:, 1].sum()),
                           reference_sha256=digest(y[selected]),
                           n_reference_stages=int((cm.sum(axis=1) > 0).sum()),
                           n_union_stages=int(available.sum()),
                           sca_union_f1=stage_f1(cm)[available].mean(),
                           sca_fixed_f1=stage_f1(cm).mean())
                row.update(zip(STAGES, cm.sum(axis=1)))
                rows.append(row)
    return pd.DataFrame(rows)


def gaps(onsets):
    edges = np.flatnonzero(np.diff(onsets) > 30)
    return len(edges), len(set(edges) | set(edges + 1))


def check_sequence(truth, expected):
    assert len(truth) == expected.n and digest(truth) == expected.reference_sha256


def audit_dreams(folder, counts, visit=None):
    import pyedflib

    mapping = {5: 0, 3: 1, 2: 2, 1: 3, 4: 4, 0: -1, -1: -1, -2: -1, -3: -1}
    rows = []
    for person in sorted(counts.index, key=lambda s: int(s[7:])):
        psg, = [p for p in folder.glob(person + ".*") if p.suffix.lower() in {".edf", ".rec"}]
        with pyedflib.EdfReader(str(psg)) as edf:
            seconds = int(edf.file_duration)
            assert seconds == edf.file_duration
        annotation = folder / f"HypnogramAASM_{person}.txt"
        title, *items = annotation.read_text(encoding="utf-8-sig").splitlines()
        assert "AASM" in title.upper()
        tokens = np.array([mapping[int(i)] for i in items if i.strip()])
        assert 5 * len(tokens) == seconds
        complete, tail = divmod(seconds, 30)
        chunks = tokens[:6 * complete].reshape(complete, 6)
        valid_counts = np.column_stack([(chunks == i).sum(axis=1) for i in range(5)])
        keep = valid_counts.sum(axis=1) > 0
        truth = valid_counts[keep].argmax(axis=1)
        check_sequence(truth, counts.loc[person])
        starts = 30 * np.flatnonzero(keep)
        if visit is not None:
            visit(person, starts, truth)
        internal, adjacent = gaps(starts)
        rows.append(dict(record=person, psg_s=seconds, raw_labels=len(tokens),
                         complete=complete, tail_s=tail, factor=len(tokens)//complete,
                         unknown=int((~keep).sum()), matched=len(truth),
                         internal_gaps=internal, adjacent_epochs=adjacent,
                         annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
                         reference_sha256=digest(truth)))
    return pd.DataFrame(rows)


def audit_isruc(folder, counts, visit=None):
    import pyedflib

    rows = []
    for person, expected in counts.iterrows():
        psg = folder / person / (person + ".rec")
        with pyedflib.EdfReader(str(psg)) as edf:
            duration = edf.file_duration
        tokens = (folder / person / (person + "_1.txt")).read_text().split()
        mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 3, "5": 4}
        labels = np.array([mapping.get(t, -1) for t in tokens[:int(duration // 30)]])
        kept = labels >= 0
        check_sequence(labels[kept], expected)
        starts = 30 * np.flatnonzero(kept)
        if visit is not None:
            visit(person, starts, labels[kept])
        internal, adjacent = gaps(starts)
        rows.append(dict(dataset="isruc", record=person, matched=int(kept.sum()),
                         internal_gaps=internal, adjacent_epochs=adjacent))
    return rows


def audit_sleep_edf(folder, visit=None, expected_records=None):
    import pyedflib

    if expected_records is None:
        with np.load(OOF["sleep_edf"], allow_pickle=True) as data:
            records, truth = data["record_id"].astype(str), data["y_true"]
        expected_records = {r: digest(truth[records == r]) for r in np.unique(records)}
    labels = {f"Sleep stage {k}": v for k, v in
              [("W", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 3), ("R", 4)]}
    rows = []
    for record, expected_sha in expected_records.items():
        annotation, = folder.glob(record[:6] + "*-Hypnogram.edf")
        content = annotation.read_bytes()
        header_size = int(content[184:192])
        assert b"EDF Annotations" in content[:header_size] and int(content[252:256]) == 1
        psg = folder / (record + "-PSG.edf")
        with psg.open("rb") as handle:
            assert content[168:184] == handle.read(184)[168:184]
        with pyedflib.EdfReader(str(psg)) as edf:
            duration = edf.file_duration
        # Sleep Cassette scoring files are EDF+ time-stamped annotation lists (TAL).
        events = []
        for block in content[header_size:].split(b"\x00"):
            fields = block.rstrip(b"\x14").split(b"\x14")
            if len(fields) == 1:
                continue
            stamp, span = map(float, fields[0].split(b"\x15"))
            for tag in fields[1:]:
                events.append((stamp, span, tag.decode("ascii")))
        first = max(0, events[1][0] - 1800)
        last = min(duration, events[-2][0] + 1800)
        starts, stages = [], []
        for stamp, span, tag in events:
            left, right = max(stamp, first), min(stamp + span, last)
            if tag not in labels or right - left < 30:
                continue
            count = int((right - left) // 30)
            starts.extend(left + 30 * np.arange(count))
            stages.extend([labels[tag]] * count)
        assert digest(stages) == expected_sha
        if visit is not None:
            visit(record, np.asarray(starts), np.asarray(stages))
        internal, adjacent = gaps(starts)
        rows.append(dict(dataset="sleep_edf", record=record, matched=len(stages),
                         internal_gaps=internal, adjacent_epochs=adjacent))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-root", type=Path, required=True,
                        help="Folder containing the Sleep-EDF, ISRUC-SLEEP and DREAMS releases")
    args = parser.parse_args()
    counts = reference_counts()
    dreams = audit_dreams(args.sleep_root / "DREAMS/DatabasePatients",
                          counts[counts.dataset == "dreams"].set_index("person"))
    boundaries = audit_isruc(args.sleep_root / "ISRUC-SLEEP/subgroup1",
                             counts[counts.dataset == "isruc"].set_index("person"))
    boundaries.extend(audit_sleep_edf(args.sleep_root / "sleep-edf-database-expanded-1.0.0/sleep-cassette"))
    boundaries = pd.concat([pd.DataFrame(boundaries), dreams.assign(dataset="dreams")], ignore_index=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(AUDIT / "participant_stage_support.csv", index=False)
    dreams.to_csv(AUDIT / "dreams_alignment.csv", index=False)
    boundaries[["dataset", "record", "matched", "internal_gaps", "adjacent_epochs"]].to_csv(
        AUDIT / "smoothing_boundaries.csv", index=False)
    print(boundaries.groupby("dataset")[["matched", "internal_gaps", "adjacent_epochs"]].sum())


if __name__ == "__main__":
    main()
