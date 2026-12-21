"""Paired sleep duration on retained expert-scored grids (minutes). No training."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_jsr_recordings import audit_dreams, audit_isruc, audit_sleep_edf, reference_counts
from build_jsr_tables import FAIR, OOF, RESULTS


def analyse(root):
    support = reference_counts()
    nights, gaps = [], []
    for ds, source in OOF.items():
        sc = ds == "sleep_edf"
        with np.load(source, allow_pickle=True) as z:
            person = z["subject"].astype(str)
            ids = z["record_id"].astype(str) if sc else person
            y = z["y_true" if sc else "oof_true"]
            models = {"SCA-FBTS": z["y_pred" if sc else "oof_pred"]}
            folds = z["fold"]
        if sc:
            with np.load(FAIR / "predictions/TinySleepNet_seed42.npz", allow_pickle=True) as z:
                for key, expected in [("y_true", y), ("record_id", ids), ("subject", person), ("fold", folds)]:
                    np.testing.assert_array_equal(z[key], expected)
                models["TinySleepNet (CNN-only), seed 42"] = z["y_pred"]
        seen = set()

        def visit(record, starts, stages):
            idx = ids == record
            np.testing.assert_array_equal(y[idx], stages)
            assert record not in seen and len(set(person[idx])) == len(set(folds[idx])) == 1
            seen.add(record)
            spacing = np.diff(starts)
            assert (spacing >= 30).all() and np.isin(stages, range(5)).all()
            for j in np.flatnonzero(spacing > 30):
                gaps.append([ds, record, starts[j]+30, starts[j+1]])
            truth = stages != 0
            for model, labels in models.items():
                assert np.isin(labels[idx], range(5)).all()
                pred = labels[idx] != 0
                gain = np.count_nonzero(pred & ~truth) / 2
                loss = np.count_nonzero(~pred & truth) / 2
                reference, predicted = truth.sum()/2, pred.sum()/2
                assert predicted-reference == gain-loss
                nights.append(dict(dataset=ds, subject=person[idx][0], record=record,
                                  night=int(record[5]) if sc else None, model=model,
                                  start_s=starts[0], end_exclusive_s=starts[-1]+30,
                                  epochs=len(stages), scored_min=len(stages)/2,
                                  internal_gap_min=(spacing-30).sum()/60,
                                  reference_sleep_min=reference, predicted_sleep_min=predicted,
                                  wake_as_sleep_min=gain, sleep_as_wake_min=loss, error_min=gain-loss))

        counts = support[support.dataset == ds].set_index("person")
        if sc:
            audit_sleep_edf(root / "sleep-edf-database-expanded-1.0.0/sleep-cassette", visit)
        elif ds == "isruc":
            audit_isruc(root / "ISRUC-SLEEP/subgroup1", counts, visit)
        else:
            audit_dreams(root / "DREAMS/DatabasePatients", counts, visit)
        assert seen == set(ids)
    return pd.DataFrame(nights), pd.DataFrame(gaps, columns=["dataset","record","gap_start_s","gap_end_s"])


def paired_nights(nights):
    keys = ["dataset","model","subject"]
    sc = nights[nights.dataset == "sleep_edf"].set_index(keys + ["night"])
    assert sc.index.is_unique and set(sc.index.get_level_values("night")) == {1,2}
    pair = sc.xs(1,level="night").join(sc.xs(2,level="night"), how="inner", lsuffix="_1", rsuffix="_2")
    for col in ["reference_sleep_min","predicted_sleep_min","scored_min"]:
        pair["change_"+col] = pair[col+"_2"] - pair[col+"_1"]
    pair["error_min"] = pair.change_predicted_sleep_min - pair.change_reference_sleep_min
    np.testing.assert_array_equal(pair.error_min,pair.error_min_2-pair.error_min_1)
    return pair.reset_index()[keys+["record_1","record_2","change_scored_min","change_reference_sleep_min",
                                    "change_predicted_sleep_min","error_min"]]


def summarize(frame):
    # Record-weighted estimates; cluster resampling retains both nights of each person.
    groups = frame.assign(absolute=frame.error_min.abs(), squared=frame.error_min**2).groupby("subject")
    stats = groups.agg(n=("error_min","size"), total=("error_min","sum"),
                       absolute=("absolute","sum"), squared=("squared","sum")).to_numpy()
    draws = np.random.default_rng(12345).integers(len(stats),size=(10000,len(stats)))
    def metrics(total):
        n, s, a, sq = total.T
        bias = s/n
        sd = np.sqrt(np.maximum(0,(sq-s*s/n)/(n-1)))
        return np.column_stack([bias,a/n,bias-1.96*sd,bias+1.96*sd])
    point = metrics(stats.sum(axis=0,keepdims=True))[0]
    low, high = np.quantile(metrics(stats[draws].sum(axis=1)),[.025,.975],axis=0)
    return [dict(metric=m,estimate=v,ci_low=l,ci_high=h,n_units=len(frame),n_subjects=len(stats),
                 n_over_30_min=int((frame.error_min.abs()>30).sum()))
            for m,v,l,h in zip(["bias","MAE","marginal_LoA_low","marginal_LoA_high"],point,low,high)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-root", type=Path, required=True)
    nights, gaps = analyse(parser.parse_args().sleep_root)
    pairs = paired_nights(nights)
    rows = []
    for unit, frame in [("recording", nights), ("night2_minus_night1", pairs)]:
        for (ds, model), sub in frame.groupby(["dataset","model"]):
            rows.extend(dict(unit=unit,dataset=ds,model=model,**v) for v in summarize(sub))
    dest = RESULTS / "scored_sleep_duration"
    dest.mkdir(exist_ok=True)
    for name, data in [("per_recording",nights),("internal_gaps",gaps),("paired_nights",pairs),
                       ("cluster_summary",pd.DataFrame(rows))]:
        data.to_csv(dest / (name+".csv"),index=False)
