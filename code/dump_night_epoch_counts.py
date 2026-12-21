#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Report the per-night epoch count of each requested subject, using the real data
loader.

The OOF prediction files store `subject` but not `night`, so drawing a single
night needs to know where night 2 starts inside the subject's epoch block.

The count must come from `data_loader.load_sleep_dataset`, not from
`mne.read_annotations`: the loader converts annotations into 30-s chunks and then
crops the leading/trailing long wake periods, so the number of annotations per
night is not the number of epochs per night.

Sanity check: n_night1 + n_night2 must equal the subject's epoch count in the
OOF npz files (pass --results-dir to verify automatically).

Usage (workstation):
    python dump_night_epoch_counts.py \
        --data-path /mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0 \
        --subjects all \
        --results-dir ../results \
        --out night_epoch_counts.csv

'--subjects all' takes the cohort straight from the OOF prediction files, which
is the authoritative list. A range such as '0~81' is also accepted but the
Sleep-EDF subject numbering is not contiguous (the evaluated cohort runs from
SC-00 to SC-82), so a range can silently omit subjects.
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import data_loader_sleep as data_loader


def count_all_nights(subjects, nights, args):
    """Load every requested recording in one pass and count epochs per night.

    load_sleep_dataset rescans the dataset root on each call, so calling it per
    subject would repeat the directory scan 72 times. One call with all subjects
    is far cheaper; the per-night counts are recovered from the returned labels.
    """
    X, y, meta = data_loader.load_sleep_dataset(
        'sleep_edf',
        data_path=args.data_path,
        subjects=subjects,
        recording=nights,
        select_n_channels=args.select_n_channels,
    )
    if 'subject' not in meta.columns or 'night' not in meta.columns:
        raise SystemExit('loader metadata lacks subject/night columns')
    per_night = {}
    for subject, night in zip(meta['subject'], meta['night']):
        key = (str(subject), int(night))
        per_night[key] = per_night.get(key, 0) + 1
    return per_night


def oof_subjects(results_dir):
    """Subject ids actually present in the saved OOF predictions, in order."""
    for path in sorted(glob.glob(os.path.join(results_dir,
                                             "oof_predictions_sleep_edf_*.npz"))):
        subj = np.load(path, allow_pickle=True)['subject']
        seen = []
        for s in subj:
            if s not in seen:
                seen.append(s)
        return seen
    return []


def expand_subjects(spec, results_dir=None):
    """Turn 'all', '0~81', 'SC-81' or 'SC-4,SC-81' into a list of canonical ids.

    Sleep-EDF Expanded stores the cassette recordings of the 153 recordings under
    per-subject directories whose numbering neither starts at 0 nor forms a
    contiguous block, so a numeric range cannot be mapped onto subjects by
    arithmetic. When the OOF files are available they are the authority on which
    subjects were actually evaluated; 'all' then selects exactly those.
    """
    available = oof_subjects(results_dir) if results_dir else []

    if spec.strip().lower() == 'all':
        if not available:
            raise SystemExit('--subjects all needs --results-dir with the OOF npz files')
        return available

    if '~' in spec:
        lo, hi = (int(x) for x in spec.split('~', 1))
        wanted = {f'SC-{i:02d}' for i in range(lo, hi + 1)}
        if available:
            missing = wanted - set(available)
            if missing:
                print(f'[info] {len(missing)} ids in {spec} are absent from the '
                      f'OOF files and were skipped: {sorted(missing)}')
            selected = [s for s in available if s in wanted]
        else:
            selected = sorted(wanted)
        absent = [s for s in available if s not in selected]
        if absent:
            print(f'[warn] {len(absent)} evaluated subjects fall outside {spec} and '
                  f'will be missing from the CSV: {absent}')
        return selected
    return [s.strip() for s in spec.split(',') if s.strip()]


def oof_count(results_dir, subject):
    """Epoch count for this subject in the saved OOF predictions (if available)."""
    for path in sorted(glob.glob(os.path.join(results_dir,
                                             "oof_predictions_sleep_edf_*.npz"))):
        subj = np.load(path, allow_pickle=True)['subject']
        n = int((subj == subject).sum())
        if n:
            return n
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Per-night epoch count of each subject, from the real loader')
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to the Sleep-EDF Expanded root')
    parser.add_argument('--subjects', type=str, required=True,
                        help="Canonical subject ids or ranges, e.g. 'SC-81' or '0~81'")
    parser.add_argument('--night', type=int, nargs='+', default=[1, 2],
                        help='Nights to count (default: both)')
    parser.add_argument('--select-n-channels', type=int, default=2,
                        help='Must match the OOF run (default: 2)')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='Directory holding the OOF npz files; enables the '
                             'sum check against the saved predictions')
    parser.add_argument('--out', type=str, default=None,
                        help='Optional CSV output (subject,night,n_epochs)')
    args = parser.parse_args()

    # The cohort is exactly the set of subjects in the OOF files; Sleep-EDF
    # numbering is not contiguous, so a numeric range would miss subjects.
    subjects = expand_subjects(args.subjects, args.results_dir)

    rows = []
    counts = count_all_nights(subjects, args.night, args)
    for subject in subjects:
        for night in args.night:
            n = counts.get((subject, night))
            if n is None:
                print(f"  [warn] {subject} night {night}: no recording found")
                continue
            rows.append({'subject': subject, 'night': night, 'n_epochs': n})
    print(f"counted {len(rows)} recordings for {len(subjects)} subjects")

    if args.results_dir:
        bad = 0
        for subject in subjects:
            saved = oof_count(args.results_dir, subject)
            if saved is None:
                print(f"  [warn] {subject} not found in the OOF files")
                continue
            total = sum(r['n_epochs'] for r in rows if r['subject'] == subject)
            if saved != total:
                bad += 1
                print(f"  [warn] {subject} night total {total} != OOF count {saved}")
        if bad == 0:
            print(f"  [ok] all {len(subjects)} subjects match the OOF epoch counts")

    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"Wrote {args.out} ({len(rows)} rows)")


if __name__ == '__main__':
    main()