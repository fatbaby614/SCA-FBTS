"""Sleep-EDF change in scored sleep time on matched lights-off-relative epochs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

from audit_jsr_recordings import audit_sleep_edf
from build_jsr_tables import FAIR, OOF, RESULTS


def load_records(root, tiny_seeds=(42,)):
    directory = root / "sleep-cassette"
    metadata = pd.read_csv(root / "SC-subjects.csv").set_index(["subject", "night"])
    assert metadata.index.is_unique
    with np.load(OOF["sleep_edf"], allow_pickle=True) as z:
        ids, truth, people, folds = (z[k] for k in ["record_id", "y_true", "subject", "fold"])
        pred = {"SCA-FBTS": z["y_pred"]}
    for seed in tiny_seeds:
        with np.load(FAIR / f"predictions/TinySleepNet_seed{seed}.npz", allow_pickle=True) as z:
            for key, expected in zip(["record_id","y_true","subject","fold"], [ids,truth,people,folds]):
                np.testing.assert_array_equal(z[key], expected)
            pred[f"TinySleepNet (CNN-only), seed {seed}"] = z["y_pred"]
    records, anchors = {}, []

    def visit(record, starts, stages):
        take = ids == record
        np.testing.assert_array_equal(truth[take], stages)
        who, night = int(record[3:5]), int(record[5])
        assert set(people[take]) == {f"SC-{who:02d}"}
        clock = metadata.loc[(who, night), "LightsOff"]
        h, m = map(int, clock.split(":"))
        assert 0 <= h < 24 and 0 <= m < 60
        with pyedflib.EdfReader(str(directory / (record+"-PSG.edf"))) as edf:
            t = edf.getStartdatetime()
            offset = (3600*h + 60*m - (t.hour*3600+t.minute*60+t.second)) % 86400
            assert t.microsecond == 0 and offset < edf.file_duration
            assert offset + 86400 >= edf.file_duration
        times = starts - offset
        assert np.all(times % 30 == 0) and np.all(np.diff(times) >= 30)
        data = pd.DataFrame({"reference": stages != 0}, index=times.astype(int))
        for model, calls in pred.items():
            data[model] = calls[take] != 0
        records[record] = data
        anchors.append(dict(record=record, subject=who, night=night, psg_start_clock=t.strftime("%H:%M:%S"),
                            lights_off_clock=clock, offset_seconds=offset, first_scored_relative_s=times[0],
                            last_scored_end_relative_s=times[-1]+30))
    audit_sleep_edf(directory, visit)
    return records, anchors


def estimate(group):
    x = group.error_min.to_numpy()
    original = group.original_error_min.to_numpy()
    measures = dict(bias=x, mae=np.abs(x), same_people_original_mae=np.abs(original),
                    paired_mae_difference=np.abs(x)-np.abs(original))
    draws = np.random.default_rng(12345).integers(len(x), size=(10000,len(x)))
    for name, values in measures.items():
        bounds = np.quantile(values[draws].mean(axis=1), [.025,.975])
        yield dict(metric=name, estimate=values.mean(), low=bounds[0], high=bounds[1],
                   n=len(x), over30=int((np.abs(x)>30).sum()))


def main(root):
    records, anchors = load_records(root)
    base = RESULTS / "scored_sleep_duration"
    original = pd.read_csv(base / "paired_nights.csv")
    rows = []
    for p in original.itertuples():
        a,b = records[p.record_1],records[p.record_2]
        def error(frame):
            return (float(frame[p.model].sum())-frame.reference.sum())/2
        assert error(b)-error(a) == p.error_min
        for hours in [4,6,8]:
            window = np.arange(0,hours*3600,30)
            common = np.intersect1d(window,a.index.intersection(b.index))
            paired = [frame.loc[common] for frame in (a,b)]
            ref, pred = [(paired[1][col].sum()-int(paired[0][col].sum()))/2
                         for col in ["reference",p.model]]
            assert pred-ref == error(paired[1])-error(paired[0])
            rows.append(dict(subject=p.subject, record_1=p.record_1,record_2=p.record_2,model=p.model,
                             hours=hours,common_epochs=len(common),coverage=len(common)/len(window),
                             epochs_1=len(a.index.intersection(window)),epochs_2=len(b.index.intersection(window)),
                             reference_change_min=ref,predicted_change_min=pred,error_min=pred-ref,
                             original_error_min=p.error_min))
    data = pd.DataFrame(rows)
    summary = []
    for (model,hours), grp in data.groupby(["model","hours"]):
        for threshold in [.95,1.0]:
            sub = grp[grp.coverage>=threshold]
            if len(sub):
                summary.extend(dict(model=model,hours=hours,min_coverage=threshold,**row)
                               for row in estimate(sub))
    for name, frame in [("lights_off_anchors",pd.DataFrame(anchors)),("window_pairs",data),
                        ("window_summary",pd.DataFrame(summary))]:
        frame.to_csv(base / (name+".csv"),index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-edf-root",type=Path,required=True)
    main(parser.parse_args().sleep_edf_root)
