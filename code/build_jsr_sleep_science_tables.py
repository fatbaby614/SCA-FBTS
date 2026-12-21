"""Build Tables S14--S16 from time-aligned counts and the supplementary refits."""
import hashlib
import json

import numpy as np
import pandas as pd

from build_jsr_tables import AUDIT, NAMES, OOF, RESULTS, STAGES, write_table

CHECKS = AUDIT / "scoring_followup_20261203"


def export_fold_checks():
    """Release predictions and fold membership while leaving reference epochs with providers."""
    for dataset, original in OOF.items():
        folder = CHECKS / dataset
        folder.mkdir(parents=True, exist_ok=True)
        with np.load(original, allow_pickle=True) as data:
            sleep_edf = dataset == "sleep_edf"
            truth = np.asarray(data["y_true" if sleep_edf else "oof_true"], dtype=np.uint8)
            record = data["record_id" if sleep_edf else "subject"].astype(str)
            keys = np.unique(record)
            checks = [hashlib.sha256(truth[record == key].tobytes()).hexdigest() for key in keys]
            np.savez_compressed(folder / "fold_check.npz", fold=data["fold"], record_id=record,
                                subject=data["subject"].astype(str), record_keys=keys,
                                record_sha256=checks, oof_pred=data["y_pred" if sleep_edf else "oof_pred"],
                                reference_sha256=hashlib.sha256(truth.tobytes()).hexdigest())


def boundary_table():
    counts = pd.read_csv(AUDIT / "reference_boundary_counts.csv")
    totals = counts.groupby(["dataset", "stratum"]).sum(numeric_only=True)
    rows = []
    for ds, name in NAMES.items():
        for stratum in ["change", "interior"]:
            row = totals.loc[(ds, stratum)]
            recall = 100 * row.correct_N1 / row.reference_N1
            false_rate = 100 * row.false_N1 / row.other_reference
            rows.append([name if stratum == "change" else "", "Stage change" if stratum == "change" else "Interior",
                         f"{row.correct_N1:,} / {row.reference_N1:,}", f"{recall:.1f}",
                         f"{row.false_N1:,} / {row.other_reference:,}", f"{false_rate:.1f}"])
    write_table("supp_reference_boundaries", "llrrrr",
                ["Database", "Epoch location", "Hits / ref. N1", r"Recall (\%)",
                 "False calls / ref. other", r"Rate (\%)"], rows)


def smoothing_table():
    estimates, rows = [], []
    for ds, size in [("isruc", 39), ("dreams", 27)]:
        folder = CHECKS / ds
        report = json.loads((folder / "run.json").read_text())
        people = pd.read_csv(folder / "participant_counts.csv", dtype={"person": str})
        people = people.set_index(["person", "arm"]).sort_index()
        assert len(people) == 2 * size and report["n_people"] == size and people.index.is_unique
        for name in ["fold", "reference_N1", "epochs"]:
            paired = people[name].unstack()
            np.testing.assert_array_equal(paired.F, paired.G)
        assert people.epochs.unstack().G.sum() == report["n_epochs"]
        people["N1 F1"] = 2 * people.correct_N1 / (people.predicted_N1 + people.reference_N1)
        people["Accuracy"] = people.correct / people.epochs
        people["Recall"] = people.correct_N1 / people.reference_N1
        people["Precision"] = people.correct_N1.div(people.predicted_N1.replace(0, np.nan)).fillna(0)
        draws = np.random.default_rng(12345).integers(size, size=(10_000, size))
        for metric in ["N1 F1", "Accuracy", "Recall", "Precision"]:
            paired = 100 * people[metric].unstack()
            diff = (paired.G - paired.F).to_numpy()
            assert np.isfinite(diff).all()
            low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            estimates.append(dict(dataset=ds, outcome=metric, ordinary=paired.F.mean(),
                                  protected=paired.G.mean(), delta=diff.mean(), low=low, high=high))
        scores = {e["outcome"]: e for e in estimates if e["dataset"] == ds}
        totals = people.groupby("arm")[["correct_N1", "predicted_N1"]].sum()
        added = totals.loc["G"] - totals.loc["F"]
        def interval(metric):
            v = scores[metric]
            return rf"\({v['delta']:+.2f}\) (\({v['low']:.2f}, {v['high']:.2f}\))"
        rows.append([f"{NAMES[ds]} ({size})",
                     f"{scores['N1 F1']['ordinary']:.2f} / {scores['N1 F1']['protected']:.2f}",
                     interval("N1 F1"), interval("Accuracy"), f"{added.correct_N1:,}",
                     f"{added.predicted_N1 - added.correct_N1:,}"])
    pd.DataFrame(estimates).to_csv(AUDIT / "smoothing_followup_summary.csv", index=False)
    write_table("supp_smoothing_followup", "lrrrrr",
                [r"Database ($n$)", "N1 F1, F / G", r"$\Delta$ N1 F1 (95\% CI)",
                 r"$\Delta$ accuracy (95\% CI)", "Added TP", "Added FP"], rows)


def transfer_table():
    folder = CHECKS / "transfer"
    person = pd.read_csv(folder / "participant_confusions.csv").set_index(["person", "reference"])
    report = json.loads((folder / "run.json").read_text())
    assert person.index.is_unique and len(person) == 18 * 5
    pooled = person.groupby("reference").sum().loc[list(STAGES), list(STAGES)]
    original = pd.read_csv(RESULTS / "common/cross_dataset_confusion_SCA-FBTS.csv", index_col=0)
    np.testing.assert_array_equal(pooled, report["refit_matrix"])
    np.testing.assert_array_equal(original, report["archived_matrix"])
    assert int((pooled.to_numpy() == original.to_numpy()).sum()) == report["archived_cells_equal"]
    reference = pd.read_csv(AUDIT / "participant_stage_support.csv").query("dataset == 'isruc'")
    reference = reference.assign(person=reference.person.astype(int)).set_index("person")
    participant_sizes = person.groupby("person").sum().sum(axis=1)
    np.testing.assert_array_equal(participant_sizes, reference.loc[participant_sizes.index, "n"])
    stage_counts = person.sum(axis=1).unstack().loc[participant_sizes.index, list(STAGES)]
    np.testing.assert_array_equal(stage_counts, reference.loc[stage_counts.index, list(STAGES)])
    needed_for_five = np.sort((participant_sizes.to_numpy() + 1) // 2)[:5].sum()
    non_wake = original.iloc[:, 1:].to_numpy().sum()
    assert needed_for_five == 2079 and non_wake == 1685
    rows, summaries = [], []
    for who, group in [(p, person.xs(p)) for p in sorted(person.index.unique("person"))] + [("Pooled", pooled)]:
        predicted = group[list(STAGES)].sum()
        n = predicted.sum()
        reference_w = group.loc["W", list(STAGES)].sum()
        rows.append([str(who), f"{n:,}", f"{100 * reference_w / n:.2f}",
                     *[f"{100 * c / n:.2f}" for c in predicted]])
        summaries.append(dict(person=who, epochs=n, reference_W=reference_w, **predicted.to_dict()))
    rows.insert(-1, r"\midrule")
    pd.DataFrame(summaries).to_csv(AUDIT / "transfer_participant_distribution.csv", index=False)
    write_table("supp_transfer_participants", "lrrrrrrr",
                ["ISRUC ID", "Epochs", r"Ref.\ W", r"Pred.\ W", "N1", "N2", "N3", "REM"], rows)


def build():
    boundary_table()
    smoothing_table()
    transfer_table()


if __name__ == "__main__":
    build()
