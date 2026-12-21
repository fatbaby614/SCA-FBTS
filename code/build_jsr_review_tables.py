"""Rebuild Tables S11--S13 from archived counts and participant scores."""
import ast
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from build_jsr_tables import (ABLATION, AUDIT, LABELS, MODELS, NAMES, RESULTS, RUNS,
                              SCA, STAGES, TABLES, pval, write_table)


def integer_counts(values):
    rounded = np.rint(values).astype(int)
    np.testing.assert_allclose(values, rounded, atol=1e-7, rtol=0)
    return rounded


def participant_ablation_counts():
    records = pd.read_csv(ABLATION / "per_subject_metrics.csv")
    folds = pd.read_csv(ABLATION / "per_fold_metrics.csv").set_index(["variant", "fold"])
    rows = []
    for row in records[records.variant.isin(["F", "G"])].itertuples():
        support = np.array([getattr(row, f"stage_{s}_support") for s in STAGES])
        recall = np.array([getattr(row, f"stage_{s}_recall") for s in STAGES])
        precision = np.array([getattr(row, f"stage_{s}_precision") for s in STAGES])
        true_pos = integer_counts(support * recall)
        known = precision > 0
        predictions = np.full(5, -1)
        predictions[known] = integer_counts(true_pos[known] / precision[known])
        remainder = row.n_epochs - predictions[known].sum()
        if remainder == 0 or (~known).sum() == 1:
            predictions[~known] = remainder
        assert support.sum() == row.n_epochs and remainder >= 0
        rows.append(dict(person=row.subject, record=row.record_id, arm=row.variant, fold=row.fold,
                         epochs=row.n_epochs, correct=int(integer_counts(row.n_epochs * row.accuracy)),
                         reference_N1=support[1], correct_N1=true_pos[1],
                         predicted_N1=predictions[1], unresolved_max=remainder))
    counts = pd.DataFrame(rows)
    for key, group in counts.groupby(["arm", "fold"]):
        fold = folds.loc[key]
        missing = group.predicted_N1 < 0
        if missing.any():
            assert missing.sum() == 1
            residual = fold.n_predict_N1 - group.loc[~missing, "predicted_N1"].sum()
            assert 0 <= residual <= group.loc[missing, "unresolved_max"].item()
            counts.loc[group.index[missing], "predicted_N1"] = residual
        done = counts.loc[group.index]
        assert done.predicted_N1.sum() == fold.n_predict_N1
        assert done.reference_N1.sum() == fold.n_true_N1
        assert done.correct_N1.sum() == integer_counts(fold.n_true_N1 * fold.stage_N1_recall)
        assert done.correct.sum() == integer_counts(done.epochs.sum() * fold.accuracy)
    cols = ["epochs", "correct", "reference_N1", "correct_N1", "predicted_N1"]
    people = counts.groupby(["person", "arm"])[cols].sum()
    people["Recall"] = people.correct_N1 / people.reference_N1
    people["Precision"] = people.correct_N1 / people.predicted_N1
    people["N1 F1"] = 2 * people.correct_N1 / (people.reference_N1 + people.predicted_N1)
    people["Accuracy"] = people.correct / people.epochs
    return people


def protection_table():
    people = participant_ablation_counts()
    people.to_csv(AUDIT / "protection_participant_counts.csv")
    draws = np.random.default_rng(12345).integers(72, size=(10000, 72))
    results, rows = [], []
    for outcome in ["Recall", "Precision", "N1 F1", "Accuracy"]:
        paired = 100 * people[outcome].unstack()
        assert paired.shape == (72, 2) and np.isfinite(paired).all().all()
        diff = (paired.G - paired.F).to_numpy()
        lower, upper = np.quantile(diff[draws].mean(axis=1), [.025, .975])
        increased, tied, decreased = (int((diff > 0).sum()), int((diff == 0).sum()),
                                     int((diff < 0).sum()))
        results.append(dict(outcome=outcome, F=paired.F.mean(), G=paired.G.mean(),
                            delta=diff.mean(), low=lower, high=upper,
                            increased=increased, tied=tied, decreased=decreased))
        label = "N1 " + outcome.lower() if outcome in ("Recall", "Precision") else outcome
        rows.append([label, f"{paired.F.mean():.2f}", f"{paired.G.mean():.2f}",
                     rf"\({diff.mean():+.2f}\)", rf"\({lower:.2f}\) to \({upper:.2f}\)",
                     f"{increased}/{tied}/{decreased}"])
    pd.DataFrame(results).to_csv(AUDIT / "protection_paired_summary.csv", index=False)
    write_table("supp_protection", "lrrrrr",
                ["Outcome", "Ordinary", "Protected", "Change", "95\\% interval", "Up/same/down"], rows)


def alignment_table():
    audit = pd.read_csv(AUDIT / "dreams_alignment.csv")
    assert len(audit) == 27 and (audit.factor == 6).all()
    assert (audit.complete == audit.unknown + audit.matched).all()
    rows = [[r.record[7:], f"{r.raw_labels:,}", f"{r.complete:,}", r.tail_s, r.unknown,
             f"{r.matched:,}"] for r in audit.itertuples()]
    totals = [f"{audit[k].sum():,}" for k in ["raw_labels", "complete", "tail_s", "unknown", "matched"]]
    rows.extend([r"\midrule", ["Total", *totals]])
    write_table("supp_alignment", "lrrrrr",
                ["Recording", "5-s entries", "Full 30-s windows", "Tail (s)",
                 "All unknown", "Matched"], rows)


def fixed_stage_sensitivity():
    support = pd.read_csv(AUDIT / "participant_stage_support.csv", dtype={"person": str})
    primary = pd.read_csv(AUDIT / "paired_tests.csv").query("metric == 'macro_f1'")
    assert (support[support.dataset == "sleep_edf"].n_reference_stages == 5).all()
    answers, rows = [], []
    for dataset in ["isruc", "dreams"]:
        sub = support[support.dataset == dataset].set_index("person").sort_index()
        run = RUNS[dataset]
        folder = RESULTS / dataset
        participant = pd.read_csv(folder / f"sleep_evaluation_subjects_{run}.csv",
                                  dtype={"subject": str}).set_index(["subject", "algorithm"])
        wide = participant.macro_f1.unstack().loc[sub.index]
        fold_scores = pd.read_csv(folder / f"sleep_evaluation_results_{run}.csv")
        np.testing.assert_allclose(wide[SCA], sub.sca_union_f1, atol=1e-12)
        incomplete = sub.n_reference_stages < 5
        assert (sub.loc[incomplete, "n_reference_stages"] == 4).all()
        fixed = sub.sca_fixed_f1.to_numpy()
        for model in MODELS[1:]:
            observed = wide[model].to_numpy()
            original = primary[(primary.dataset == dataset) & (primary.comparator == model)].iloc[0]
            np.testing.assert_allclose(original.p, wilcoxon(wide[SCA], observed).pvalue)
            options = []
            for person, row in sub[incomplete].iterrows():
                absent, = np.flatnonzero(row[list(STAGES)].to_numpy(dtype=int) == 0)
                fold = participant.loc[(person, model), "fold"]
                archived = fold_scores[(fold_scores.algorithm == model) & (fold_scores.fold == fold)]
                matrix = np.array(ast.literal_eval(archived.confusion_matrix.item()))
                options.append([4, 5] if matrix[:, absent].sum() else [4])
            possibilities = []
            for sizes in product(*options):
                candidate = observed.copy()
                candidate[incomplete] *= np.array(sizes) / 5
                possibilities.append([100 * (fixed - candidate).mean(),
                                      wilcoxon(fixed, candidate, alternative="two-sided").pvalue])
            low, high = np.min(possibilities, axis=0), np.max(possibilities, axis=0)
            complete_p = wilcoxon(wide.loc[~incomplete, SCA], wide.loc[~incomplete, model]).pvalue
            answers.append(dict(dataset=dataset, model=model, n=len(sub), incomplete=int(incomplete.sum()),
                                primary_p=original.p, delta_low=low[0], delta_high=high[0],
                                p_low=low[1], p_high=high[1], complete_reference_p=complete_p))
            rows.append([NAMES[dataset] if model == MODELS[1] else "", LABELS[model],
                         rf"\({low[0]:+.2f}\) to \({high[0]:+.2f}\)", pval(low[1]), pval(high[1]),
                         pval(complete_p)])
        if dataset == "isruc":
            rows.append(r"\midrule")
    pd.DataFrame(answers).to_csv(AUDIT / "fixed_stage_sensitivity.csv", index=False)
    write_table("supp_macro_sensitivity", "llrrrr", ["Database", "Comparator",
                r"Fixed-five $\Delta$ (pp)", r"Min.\ $p$", r"Max.\ $p$", r"Complete $p$"], rows)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    protection_table()
    alignment_table()
    fixed_stage_sensitivity()
