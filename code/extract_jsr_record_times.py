"""Read the figure record's annotation times from the original Sleep-EDF pair.

Run with the PSG and Hypnogram EDF paths, in that order. The JSON on stdout
contains contiguous runs [onset in seconds from PSG start, epoch count, stage].
It contains neither EEG waveforms nor identifying header fields.
"""
import hashlib
import json
import sys
from pathlib import Path

import mne
import numpy as np


def extract(psg, hypnogram):
    raw = mne.io.read_raw_edf(psg, preload=False, infer_types=True, verbose=False)
    annotations = mne.read_annotations(hypnogram)
    crop_start = float(annotations[1]["onset"]) - 1800
    crop_end = float(annotations[-2]["onset"]) + 1800
    annotations.crop(crop_start, crop_end)
    raw.set_annotations(annotations, emit_warning=False)
    stage_ids = {"Sleep stage W": 1, "Sleep stage 1": 2, "Sleep stage 2": 3,
                 "Sleep stage 3": 4, "Sleep stage 4": 4, "Sleep stage R": 5}
    events, _ = mne.events_from_annotations(raw, event_id=stage_ids,
                                            chunk_duration=30.0, verbose=False)
    fs = raw.info["sfreq"]
    samples = events[:, 0] - raw.first_samp
    keep = (samples >= 0) & (samples + round(fs * 30) <= raw.n_times)
    seconds = samples[keep] / fs
    if not np.allclose(seconds, seconds.round()):
        raise ValueError("Record has fractional-second epoch boundaries")
    runs = []
    for t, label in zip(seconds.round().astype(int), events[keep, 2] - 1):
        if runs and label == runs[-1][2] and t == runs[-1][0] + 30 * runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([int(t), 1, int(label)])
    return {"record_id": psg.name.split("-")[0], "psg": psg.name,
            "hypnogram": hypnogram.name,
            "hypnogram_sha256": hashlib.sha256(hypnogram.read_bytes()).hexdigest(),
            "psg_duration_s": raw.n_times / fs, "sampling_hz": fs,
            "crop_request_s": [crop_start, crop_end],
            "scored_epochs": int(keep.sum()), "runs": runs}


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1]), Path(sys.argv[2]))))
