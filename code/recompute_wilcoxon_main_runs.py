#!/usr/bin/env python
"""BRB recheck: subject-level Wilcoxon tests recomputed from the MAIN runs.

Background (BRB投稿前修改完善方案_2026-12-18.md, §3.1): Table 6 of the BRB
mancript took the Sleep-EDF deep rows and the RF row from the fair-baseline
run (class_weight=none), whereas Table 2/§2.4 describe the main-run RF
(class_weight=balanced_subsample).  This script recomputes every comparison
from the main-run per-subject files so that all rows point to one run.

Usage (workstation):
    python code/recompute_wilcoxon_main_runs.py \
        --sleep-edf results/sleep_edf/sleep_evaluation_subjects_sleepedf_20261122_113149.csv \
        --isruc      results/isruc/sleep_evaluation_subjects_isruc_20261201_022312.csv \
        --dreams     results/dreams/sleep_evaluation_subjects_dreams_20261120_160951.csv \
        --out       results/common/brb_recheck
"""
import argparse
import datetime as dt
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REF = "SCA-FBTS"
COMPARATORS = [  # (main-run name, label used in Table 6)
    ("TinySleepNet", "TinySleepNet-inspired"),
    ("DeepSleepNet", "DeepSleepNet-inspired"),
    ("SSC-SleepNet", "CNN-Transformer"),
    ("HandcraftedFeatures+RF", "Handcrafted + RF"),
    ("RiemannTangentSpace", "Riemannian TS"),
    ("MDM", "MDM"),
]
ALIASES = {  # tolerate naming drift between runs
    "HandcraftedRF": "HandcraftedFeatures+RF",
    "Handcrafted+RF": "HandcraftedFeatures+RF",
    "Riemann TS": "RiemannTangentSpace",
    "SCA_FBTS": "SCA-FBTS",
    "SCA-FBTS-full": "SCA-FBTS",
}


def fmt_p(p):
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        return f"${float(mant):.1f}\\!\\cdot\\!10^{{{int(exp)}}}$"
    if p >= 0.1:
        return f"{p:.2f}"
    if p >= 0.01:
        return f"{p:.3f}"
    return f"{p:.4f}"


def wilcoxon_safe(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    if np.all(d == 0) or d.size < 5:
        return np.nan, np.nan
    stat, p = wilcoxon(a, b, alternative="two-sided")
    return stat, p


def analyse(df, name, deep_override=None):
    """deep_override: optional DataFrame (fair-run per_subject_metrics) whose
    seed-averaged rows replace the deep comparators of Sleep-EDF, so that
    Table 6 deep rows come from the same run as the Table 2 deep rows."""
    df = df.copy()
    df["algorithm"] = df["algorithm"].str.strip().replace(ALIASES)
    present = sorted(df["algorithm"].unique())
    print(f"\n[{name}] algorithms present: {present}")
    if deep_override is not None and name == "Sleep-EDF":
        # results/common/_fair5seed_subjects/sleep_evaluation_subjects_fair5seed.csv
        # (aggregate_fair_subject_level.py): the source of the Table 2 deep rows.
        fair = deep_override.copy()
        fair["algorithm"] = fair["algorithm"].str.strip().replace(
            {"Tiny": "TinySleepNet", "Deep": "DeepSleepNet", "SSC": "SSC-SleepNet"})
        fair = fair[fair["algorithm"].isin(["TinySleepNet", "DeepSleepNet", "SSC-SleepNet"])]
        agg = fair[["subject", "algorithm", "accuracy", "macro_f1"]].copy()
        agg["n_epochs"] = np.nan
        print(f"[{name}] deep rows taken from fair 5-seed subject aggregate: "
              f"{sorted(agg['algorithm'].unique())}, n_subjects={agg['subject'].nunique()}")
        df = pd.concat([df[~df["algorithm"].isin(["TinySleepNet", "DeepSleepNet", "SSC-SleepNet"])], agg],
                       ignore_index=True)
    rows = []
    for metric in ["accuracy", "macro_f1"]:
        wide = (df.pivot_table(index="subject", columns="algorithm", values=metric, aggfunc="mean"))
        if REF not in wide.columns:
            raise SystemExit(f"{name}: reference {REF} missing in {metric}")
        for algo, label in COMPARATORS:
            if algo not in wide.columns:
                print(f"  !! {name}: {algo} missing")
                continue
            sub = wide[[REF, algo]].dropna()
            stat, p = wilcoxon_safe(sub[REF], sub[algo])
            rows.append(dict(dataset=name, metric=metric, comparator=label, algo=algo,
                             n=len(sub), ref_mean=sub[REF].mean(), cmp_mean=sub[algo].mean(),
                             diff_mean=(sub[algo] - sub[REF]).mean(), p_raw=p))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep-edf", required=True)
    ap.add_argument("--isruc", required=True)
    ap.add_argument("--dreams", required=True)
    ap.add_argument("--fair-sleepedf", default=None,
                    help="results/common/_fair5seed_subjects/sleep_evaluation_subjects_fair5seed.csv "
                         "(five-seed deep rows, source of the Table 2 deep rows)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(a.out, ts)
    os.makedirs(out, exist_ok=True)
    fair = pd.read_csv(a.fair_sleepedf) if a.fair_sleepedf else None

    frames = []
    for name, path in [("Sleep-EDF", a.sleep_edf), ("ISRUC", a.isruc), ("DREAMS", a.dreams)]:
        df = pd.read_csv(path)
        res = analyse(df, name, deep_override=fair)
        res["source"] = path + (" + " + a.fair_sleepedf if (fair is not None and name == "Sleep-EDF") else "")
        frames.append(res)
    res = pd.concat(frames, ignore_index=True)
    # Bonferroni as in Table 6 (six comparisons per database and metric)
    alpha = 0.05 / 6
    res["bonferroni_alpha"] = alpha
    res["significant"] = res["p_raw"] < alpha
    res["direction"] = np.where(~res["significant"], "ns",
                                np.where(res["diff_mean"] > 0, "up", "down"))
    res["significant_raw_only"] = (res["p_raw"] < 0.05) & ~res["significant"]
    res.to_csv(os.path.join(out, "wilcoxon_main_runs.csv"), index=False)

    # LaTeX body in the exact layout of Table 6 (accuracy mean, p, macro-F1 mean, p)
    lines = []
    for ds, indent in [("Sleep-EDF", "          "), ("ISRUC", "      "), ("DREAMS", "       ")]:
        sub = res[res.dataset == ds]
        acc = sub[sub.metric == "accuracy"].set_index("comparator")
        mf1 = sub[sub.metric == "macro_f1"].set_index("comparator")
        first = True
        for _, label in COMPARATORS:
            if label not in acc.index:
                continue
            def cell(r):
                if np.isnan(r.p_raw):
                    return "-- & --"
                arrow = {"up": r"$\uparrow$", "down": r"$\downarrow$", "ns": ""}[r.direction]
                dagger = r"$^{\dagger}$" if r.significant_raw_only else ""
                ns = "" if r.direction != "ns" else (r"\,ns" + dagger)
                return f"{r.cmp_mean:.4f} & {fmt_p(r.p_raw)}{arrow}{ns}"
            la, lm = cell(acc.loc[label]), cell(mf1.loc[label])
            prefix = ds if first else ""
            first = False
            lines.append(f"{prefix:<9} & {label:<21} & {la} & {lm} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    tex = "\n".join(lines)
    with open(os.path.join(out, "table_wilcoxon_main_runs.tex"), "w") as f:
        f.write(tex + "\n")
    print("\n" + tex)
    # Reference means for the caption
    for ds in ["Sleep-EDF", "ISRUC", "DREAMS"]:
        sub = res[res.dataset == ds]
        print(ds, "ref means acc/mF1:",
              f"{sub[sub.metric=='accuracy'].ref_mean.iloc[0]:.4f}",
              f"{sub[sub.metric=='macro_f1'].ref_mean.iloc[0]:.4f}",
              "n =", int(sub[sub.metric=='accuracy'].n.iloc[0]))
    print("\nwritten:", out)


if __name__ == "__main__":
    main()
