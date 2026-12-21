"""Build the JSR tables and audit trail from the completed subject-wise experiments.

Run with Python from any directory. No model is trained by this script.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper" / "JournalofSleepResearch"
TABLES = PAPER / "tables"
AUDIT = RESULTS / "jsr"
FAIR = RESULTS / "phase2/fair_baseline/sleep_edf/20261123_093953"
ABLATION = RESULTS / "phase2/ablation_matrix/sleep_edf/20261123_093953"
RUNS = {"sleep_edf": "sleepedf_20261122_113149", "isruc": "isruc_20261201_022312",
        "dreams": "dreams_20261120_201036"}
NAMES = {"sleep_edf": "Sleep-EDF", "isruc": "ISRUC", "dreams": "DREAMS"}
SCA, RF, TINY = "SCA-FBTS", "HandcraftedFeatures+RF", "TinySleepNet"
DEEP = (TINY, "DeepSleepNet", "SSC-SleepNet")
MODELS = (SCA, RF, *DEEP, "RiemannTangentSpace", "MDM")
LABELS = dict(zip(MODELS, ("SCA-FBTS", "Handcrafted RF", "TinySleepNet (CNN-only)",
                           "DeepSleepNet (CNN-only)", "SSC-SleepNet (run ID)", "Broadband TS", "MDM")))
STAGES = ("W", "N1", "N2", "N3", "REM")
OOF = {"sleep_edf": FAIR / "predictions/SCA-FBTS-full_seed42.npz",
       "isruc": RESULTS / "oof_predictions_isruc_SCA-FBTS_20261201_035905.npz",
       "dreams": RESULTS / "oof_predictions_dreams_SCA-FBTS_20261201_041947.npz"}


def matrix(y, p):
    return np.bincount(5 * np.asarray(y, int) + np.asarray(p, int), minlength=25).reshape(5, 5)


def stage_f1(cm):
    totals = cm.sum(0) + cm.sum(1)
    return np.divide(2 * cm.diagonal(), totals, out=np.zeros(5), where=totals > 0)


def subject_scores(cm):
    active = (cm.sum(0) + cm.sum(1)) > 0  # evaluate_sleep uses sklearn's observed label union
    a = cm.trace() / cm.sum()
    chance = (cm.sum(0) / cm.sum()) @ (cm.sum(1) / cm.sum())
    return {"accuracy": a, "macro_f1": stage_f1(cm)[active].mean(), "kappa": (a-chance)/(1-chance)}


def write_table(name, alignment, headers, rows):
    body = [rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}", r"\toprule",
            " & ".join(headers) + r" \\", r"\midrule"]
    body.extend(row if isinstance(row, str) else " & ".join(map(str, row)) + r" \\" for row in rows)
    body.extend([r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / (name + ".tex")).write_text("\n".join(body), encoding="utf-8")


def ms(s):
    return rf"{100*s.mean():.2f} $\pm$ {100*s.std(ddof=1):.2f}"


def pval(p):
    return r"$<0.0001$" if p < 0.0001 else f"{p:.4f}"


def n1_intervals(ds, truth, pred, subjects):
    """Participant-cluster bootstrap of pooled epoch ratios with fixed OOF calls."""
    raw = []
    for person in np.unique(subjects):
        ix = subjects == person
        cm = matrix(truth[ix], pred[ix])
        raw.append([cm[1,1], cm[:,1].sum(), cm[1].sum()])
    return n1_intervals_from_counts(ds, raw)


def n1_intervals_from_counts(ds, raw):
    raw = np.array(raw)
    rng = np.random.default_rng(12345)
    draws = rng.integers(len(raw), size=(10000,len(raw)))
    samples = raw[draws].sum(axis=1)
    def ratios(x):
        tp, called, reference = x.T
        return np.column_stack([tp/called, tp/reference, 2*tp/(called+reference)])
    point = ratios(raw.sum(axis=0,keepdims=True))[0]
    low, high = np.quantile(ratios(samples), [.025,.975], axis=0)
    return [[ds, metric, v, l, h] for metric,v,l,h in zip(("Precision","Recall","F1"),point,low,high)]


def gather():
    fold_rows, people, fold_ids, counts = [], [], [], {}
    cohort_sizes, n1 = {}, []
    for ds, run in RUNS.items():
        folder = RESULTS / ds
        folds = pd.read_csv(folder / f"sleep_evaluation_results_{run}.csv")
        by_subject = pd.read_csv(folder / f"sleep_evaluation_subjects_{run}.csv", dtype={"subject": str})
        cfg = json.loads((folder / f"sleep_evaluation_config_{run}.json").read_text())
        deep_replaced = (ds == "sleep_edf") & by_subject.algorithm.isin(DEEP)
        people.extend(by_subject.loc[~deep_replaced].to_dict("records"))
        with np.load(OOF[ds], allow_pickle=True) as oof:
            y, pred = ((oof["y_true"], oof["y_pred"]) if ds == "sleep_edf"
                       else (oof["oof_true"], oof["oof_pred"]))
            sub = oof["subject"].astype(str)
            fid = oof["fold"] + int(ds == "sleep_edf")
            counts[ds] = matrix(y, pred)
            assert len(set(sub)) == cfg["n_subjects"]
            # ISRUC subgroup 1 has one analysed recording per participant.
            cohort_sizes[ds] = (cfg["n_subjects"], cfg["n_subjects"] if ds=="isruc" else cfg["n_recordings"])
            n1.extend(n1_intervals(ds, y, pred, sub))
        for f in folds.itertuples():
            ref = np.array(ast.literal_eval(f.confusion_matrix))
            if f.algorithm in (SCA, RF):
                scores = by_subject[(by_subject.algorithm==f.algorithm) & (by_subject.fold==f.fold)]
                assert set(scores.subject) == set(f.test_subjects.split(";"))
                assert scores.n_epochs.sum() == ref.sum()
                assert np.isclose(np.average(scores.accuracy,weights=scores.n_epochs), ref.trace()/ref.sum())
                assert np.isclose(stage_f1(ref).mean(), f.macro_f1)
            if f.algorithm == SCA:
                use = fid == f.fold
                assert np.array_equal(ref, matrix(y[use], pred[use]))
                ids = f.test_subjects.split(";")
                assert set(sub[use]) == set(ids) and not set(ids).intersection(f.train_subjects.split(";"))
                fold_ids.append([ds, f.fold, len(ids), use.sum(), ids])
            if ds == "sleep_edf" and f.algorithm in DEEP:
                continue
            vals = {f"stage_{stage}_f1": v for stage, v in zip(STAGES, stage_f1(ref))}
            fold_rows.append(dict(dataset=ds, algorithm=f.algorithm, fold=f.fold, seed=42,
                                  accuracy=f.accuracy, macro_f1=f.macro_f1, kappa=f.kappa,
                                  balanced_accuracy=f.balanced_accuracy, **vals))
    fair = pd.read_csv(FAIR / "per_fold_metrics.csv")
    fair_deep = fair[fair.algo.isin(DEEP)].rename(columns={"algo":"algorithm", "cohen_kappa":"kappa"}).copy()
    fair_deep["dataset"] = "sleep_edf"
    fair_deep["fold"] += 1
    fold_rows.extend(fair_deep.to_dict("records"))
    # One participant is one pair, including both nights. Average across seeds after scoring.
    seed_people = []
    for alg in DEEP:
        for seed in range(42, 47):
            with np.load(FAIR / f"predictions/{alg}_seed{seed}.npz", allow_pickle=True) as z:
                subj = z["subject"].astype(str)
                truth, pred, folds = z["y_true"], z["y_pred"], z["fold"] + 1
            for ds, fold, _, _, ids in fold_ids[:5]:
                assert ds == "sleep_edf" and set(subj[folds == fold]) == set(ids)
                sim = subject_scores(matrix(truth[folds == fold], pred[folds == fold]))
                row = fair_deep.query("algorithm == @alg and seed == @seed and fold == @fold").iloc[0]
                assert np.isclose(sim["accuracy"], row.accuracy) and np.isclose(sim["macro_f1"], row.macro_f1)
            for person in np.unique(subj):
                use = subj == person
                seed_people.append(dict(dataset="sleep_edf", algorithm=alg, subject=person,
                                        **subject_scores(matrix(truth[use], pred[use]))))
    aggregated = pd.DataFrame(seed_people).groupby(["dataset", "algorithm", "subject"], as_index=False).mean()
    people.extend(aggregated.to_dict("records"))
    return pd.DataFrame(fold_rows), pd.DataFrame(people), fold_ids, counts, cohort_sizes, n1


def performance(folds, people, fold_ids, counts, cohort_sizes, n1):
    characteristics = pd.read_csv(AUDIT / "cohort_characteristics.csv").set_index("dataset").loc[list(counts)]
    assert characteristics.participants.tolist() == [nr[0] for nr in cohort_sizes.values()]
    rows = [["Participants / recordings"] + [f"{n} / {r}" for n,r in cohort_sizes.values()],
            ["Age, median (range), years"] +
            [f"{row.age_median:g} ({row.age_min:g}--{row.age_max:g})" for row in characteristics.itertuples()],
            ["Sex, female / male"] + [f"{row.female} / {row.male}" for row in characteristics.itertuples()],
            ["Retained 30-s epochs"] + [f"{cm.sum():,}" for cm in counts.values()],
            ["EEG derivations", "Fpz--Cz, Pz--Oz", "F3/4, C3/4, O1/2", "FP1--A2, CZ--A1*"],
            ["Native / analysis rate (Hz)", "100 / 100", "200 / 100", "200 / 100"],
            ["Reference scoring", "R\\&K (3+4 merged)", "AASM, scorer 1", "AASM, 30-s scoring"],
            r"\midrule"]
    for i, stage in enumerate(STAGES):
        rows.append([stage + r", $n$ (\%)"] +
                    [f"{cm[i].sum():,} ({100*cm[i].sum()/cm.sum():.1f})" for cm in counts.values()])
    write_table("main_cohorts", "lrrr", ["", *NAMES.values()], rows)

    main, full, confs, fold_table, paired, stat_rows = [], [], [], [], [], []
    for ds, name in NAMES.items():
        if main:
            for rows in (main, full, confs, fold_table, stat_rows):
                rows.append(r"\midrule")
        df = folds[folds.dataset == ds]
        for k, model in enumerate(MODELS):
            run = df[df.algorithm == model]
            assert len(run) == (25 if (ds == "sleep_edf" and model in DEEP) else 5)
            if model in (SCA, RF, TINY):
                main.append([name if k == 0 else "", LABELS[model], *[ms(run[m]) for m in ("accuracy","macro_f1","stage_N1_f1")]])
            full.append([name if k == 0 else "", LABELS[model],
                         f"{run.accuracy.mean()*100:.1f}", f"{run.macro_f1.mean()*100:.1f}",
                         f"{run.kappa.mean():.3f}", f"{run.balanced_accuracy.mean()*100:.1f}",
                         *[f"{100*run[f'stage_{s}_f1'].mean():.1f}" for s in STAGES]])
        for j, stage in enumerate(STAGES):
            confs.append([name if j == 0 else "", stage, *[f"{n:,}" for n in counts[ds][j]]])
        for d, f, n, epochs, ids in fold_ids:
            if d == ds:
                short = [s.removeprefix("SC-").removeprefix("patient") for s in ids]
                fold_table.append([name if f == 1 else "", f, n, f"{epochs:,}", ", ".join(short)])
        ptab = {}
        for metric in ("accuracy", "macro_f1", "kappa"):
            wide = people[people.dataset == ds].pivot(index="subject", columns="algorithm", values=metric)[list(MODELS)]
            assert len(wide) == sum(x[2] for x in fold_ids if x[0] == ds) and wide.notna().all().all()
            omni = friedmanchisquare(*(wide[m] for m in MODELS))
            ptab.setdefault("Omnibus (Friedman)", []).append(pval(omni.pvalue))
            paired.append(dict(dataset=ds, metric=metric, comparator="all (Friedman)", n=len(wide),
                               statistic=omni.statistic, p=omni.pvalue))
            for model in MODELS[1:]:
                test = wilcoxon(wide[SCA], wide[model], alternative="two-sided")
                val = pval(test.pvalue)
                if test.pvalue < .05 / 6:
                    val = r"{\bfseries\boldmath " + val + "}"
                ptab.setdefault(LABELS[model], []).append(val)
                paired.append(dict(dataset=ds, metric=metric, comparator=model, n=len(wide),
                                   statistic=test.statistic, p=test.pvalue, mean_SCA=wide[SCA].mean(),
                                   mean_comparator=wide[model].mean(), delta=wide[SCA].mean()-wide[model].mean()))
        stat_rows.extend([[name if j==0 else "", lab, *vals] for j,(lab, vals) in enumerate(ptab.items())])
    write_table("main_models","llrrr",["Database", "Model", "Accuracy", "Macro-F1", "N1 F1"], main)
    write_table("supp_performance","llrrrrrrrrr",["Database","Model","Acc.","Macro","$\\kappa$","Bal.","W","N1","N2","N3","REM"],full)
    write_table("supp_counts","llrrrrr",["Database","Reference",*STAGES],confs)
    write_table("supp_folds",r"lrrrp{8.4cm}",["Database","Fold","People","Epochs","Held-out participant IDs"],fold_table)
    write_table("supp_tests","llrrr",["Database","Comparator","Accuracy","Macro-F1","$\\kappa$"],stat_rows)
    n1_df = pd.DataFrame(n1,columns=["dataset","metric","estimate","low","high"])
    n1_df.to_csv(AUDIT / "pooled_n1_participant_bootstrap.csv", index=False)
    rows = []
    for ds in RUNS:
        stats = n1_df[n1_df.dataset==ds]
        rows.append([NAMES[ds]] + [f"{100*x.estimate:.1f} ({100*x.low:.1f}--{100*x.high:.1f})" for x in stats.itertuples()])
    write_table("supp_n1_intervals","lrrr",["Database","N1 precision","N1 recall","N1 F1"],rows)
    pd.DataFrame(paired).to_csv(AUDIT / "paired_tests.csv", index=False)
    metrics = ["accuracy","macro_f1","kappa","balanced_accuracy"]+[f"stage_{s}_f1" for s in STAGES]
    folds.groupby(["dataset","algorithm"])[metrics].agg(["mean","std","count"]).to_csv(AUDIT / "within_fold_summary.csv")


def ancillary():
    a = pd.read_csv(ABLATION / "per_fold_metrics.csv")
    descriptions = ["Broadband tangent", "Eight-band covariance entries", "Eight-band log variance",
                    "Eight-band tangent", "D + class weights", "E + centred average", "F + N1 protection"]
    rs = []
    for (v, df), desc in zip(a.groupby("variant"), descriptions):
        rs.append([v, desc, int(df.raw_dim.iloc[0]),
                   *[f"{df[x].mean()*100:.2f}" for x in ("accuracy","macro_f1","stage_N1_precision","stage_N1_recall","stage_N1_f1")]])
    write_table("supp_ablation","llrrrrrr",["Arm","Pipeline","Dim.","Acc.","Macro-F1","N1 prec.","N1 rec.","N1 F1"],rs)
    c = pd.read_csv(ABLATION / "paired_contrasts_BC_to_D.csv").query("estimand == 'subject_paired' and metric != 'cohen_kappa'")
    write_table("supp_contrasts","llrr",["Contrast","Outcome","Mean change (pp)","95\\% interval (pp)"],
                [[x.contrast.replace("-","$-$"), {"accuracy":"Accuracy","macro_f1":"Macro-F1"}[x.metric],
                  f"{x.delta_mean_pp:+.2f}", f"[{x.ci_low_pp:+.2f}, {x.ci_high_pp:+.2f}]"] for x in c.itertuples()])
    b = pd.read_csv(RESULTS / "common/band_analysis/band_contribution_results_20260927_215529.csv")
    bands = []
    for i, df in b.groupby("band_index"):
        rem, only = df.iloc[0], df.iloc[1]
        assert "(only)" in only.band_removed
        bands.append([rem.band_removed.replace("_"," ").capitalize(), f"{rem.accuracy_mean*100:.2f}",
                      f"{-rem.accuracy_drop*100:+.2f}", f"{only.accuracy_mean*100:.2f}"])
    write_table("supp_bands","lrrr",["Band","Removed (\\%)","Change (pp)","Used alone (\\%)"],bands)
    n = pd.read_csv(RESULTS / "common/noise_robustness_results_20261119_133548.csv")
    rows = []
    for model in (SCA, RF, *DEEP):
        df = n[n.algorithm==model].set_index("noise_level")
        rows.append([LABELS[model], *[f"{df.loc[l,'accuracy_mean']*100:.1f} / {df.loc[l,'macro_f1_mean']*100:.1f}"
                                      for l in ("clean","low","medium","high")]])
    write_table("supp_noise","lrrrr",["Model","Clean","20 dB","10 dB","5 dB"],rows)
    eff = pd.read_csv(RESULTS / "sleep_edf/model_efficiency_results_sleepedf_20261122_113149.csv").set_index("Algorithm")
    write_table("supp_efficiency","lrrr",["Model","Training (s/fold)","Prediction (ms/epoch)","Size (MiB)"],
                [[LABELS[m],f"{eff.loc[m,'Training Time (s)']:,.0f}",f"{eff.loc[m,'Inference Time (ms/epoch)']:.2f}",
                  f"{eff.loc[m,'Model Size (MB)']:.2f}" if m!="MDM" else r"$<0.01$"] for m in MODELS])


if __name__ == "__main__":
    TABLES.mkdir(exist_ok=True)
    AUDIT.mkdir(exist_ok=True)
    performance(*gather())
    ancillary()
