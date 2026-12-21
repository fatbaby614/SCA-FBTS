"""Render the JSR figures and tables from Supporting Data S1. No model training."""
import argparse
import json

import numpy as np
import pandas as pd

import build_jsr_figures as figures
import build_jsr_tables as tables
from build_jsr_review_tables import alignment_table, fixed_stage_sensitivity, protection_table
from build_jsr_sleep_science_tables import build as sleep_science_tables, export_fold_checks

DATA = tables.AUDIT


def export_from_archives():
    from audit_jsr_recordings import reference_counts

    folds, people, splits, counts, cohorts, _ = tables.gather()
    scores = ["accuracy", "macro_f1", "kappa"]
    keep = ["dataset", "algorithm", "fold", "seed", *scores, "balanced_accuracy",
            *[f"stage_{s}_f1" for s in tables.STAGES]]
    folds[keep].to_csv(DATA / "model_fold_scores.csv", index=False)
    people[["dataset", "algorithm", "subject", *scores]].to_csv(DATA / "model_participant_scores.csv", index=False)
    design = dict(cohorts=cohorts, matrices={key: cm.tolist() for key, cm in counts.items()},
                  folds=[[d, int(f), int(n), int(e), ids] for d, f, n, e, ids in splits])
    (DATA / "cohorts_and_confusions.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    reference_counts().to_csv(DATA / "participant_stage_support.csv", index=False)
    export_fold_checks()
    onset, y, pred, _, _, _ = figures.example_record()
    pd.DataFrame(dict(onset_s=onset, reference=y, prediction=pred)).to_csv(
        DATA / "SC4652E0_plot_data.csv", index=False)


def reproduce():
    tables.TABLES.mkdir(parents=True, exist_ok=True)
    figures.FIG.mkdir(parents=True, exist_ok=True)
    design = json.loads((DATA / "cohorts_and_confusions.json").read_text())
    matrices = {ds: np.array(cm) for ds, cm in design["matrices"].items()}
    support = pd.read_csv(DATA / "participant_stage_support.csv", dtype={"person": str})
    intervals = []
    for ds, cm in matrices.items():
        participants = support[support.dataset == ds].sort_values("person")
        counts = participants[["correct_N1", "predicted_N1", "N1"]].to_numpy()
        np.testing.assert_array_equal(counts.sum(axis=0), [cm[1, 1], cm[:, 1].sum(), cm[1].sum()])
        intervals.extend(tables.n1_intervals_from_counts(ds, counts))
    folds = pd.read_csv(DATA / "model_fold_scores.csv", float_precision="round_trip")
    people = pd.read_csv(DATA / "model_participant_scores.csv", dtype={"subject": str}, float_precision="round_trip")
    tables.performance(folds, people, design["folds"], matrices, design["cohorts"], intervals)
    tables.ancillary()
    protection_table()
    alignment_table()
    fixed_stage_sensitivity()
    sleep_science_tables()
    figures.within_confusions(matrices)
    data = pd.read_csv(DATA / "SC4652E0_plot_data.csv")
    audit = json.loads((DATA / "hypnogram_check.json").read_text())
    starts, y, pred = (data[k].to_numpy() for k in ["onset_s", "reference", "prediction"])
    gaps = np.flatnonzero(np.diff(starts) > 30)
    anchor = audit["zoom_anchor_s"]
    window = (starts >= anchor - 300) & (starts < anchor + 300)
    assert len(starts) == audit["epochs"] and window.sum() == 20
    np.testing.assert_array_equal(tables.matrix(y[window], pred[window]), audit["zoom_confusion"])
    figures.hypnogram((starts, y, pred, gaps, anchor, window))
    figures.transfer()
    figures.workflow()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-inputs", action="store_true",
                        help="Prepare derived release inputs from the full study archives")
    if parser.parse_args().export_inputs:
        export_from_archives()
    else:
        reproduce()
