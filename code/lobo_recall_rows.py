"""Row-normalised recall (per reference stage) of the OOF band-attribution models.

Reads the out-of-fold predictions saved by run_band_contribution_oof.py /
run_band_contribution_fast.py and writes, for every LOBO / single-band
configuration, the recall of each reference stage together with its
difference from the all-band model. Supports the neurophysiology
paragraph of the BRB discussion (2026-12-21).

Usage:
    python code/lobo_recall_rows.py --out results/common/brb_recheck/band_stage_summary/20261221_085417/lobo_recall_rows.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OOF = {
    "sleep_edf": ROOT / "results/common/band_analysis_oof/sleep_edf/20261218_fast/oof",
    "isruc": ROOT / "results/common/band_analysis_oof/isruc/20261218_095827/oof",
    "dreams": ROOT / "results/common/band_analysis_oof/dreams/20261218_095827/oof",
}
STAGES = ["W", "N1", "N2", "N3", "REM"]
CONFIGS = ["all_bands"] + [f"no_{b}" for b in
                          ["delta", "low_theta", "high_theta", "low_alpha",
                           "high_alpha", "sigma", "low_beta", "high_beta"]]


def recall_table(dataset, config):
    z = np.load(OOF[dataset] / f"{config}.npz")
    yt, yp = z["y_true"], z["y_pred"]
    rows, cells = [], []
    for s, name in enumerate(STAGES):
        m = yt == s
        n = int(m.sum())
        row = np.bincount(yp[m], minlength=len(STAGES)) / n * 100.0 if n else np.full(len(STAGES), np.nan)
        rows.append({"dataset": dataset, "config": config, "stage": name, "n_epochs": n,
                     "recall_pct": row[s]})
        for p, pname in enumerate(STAGES):
            cells.append({"dataset": dataset, "config": config, "ref_stage": name,
                          "pred_stage": pname, "n_epochs": n, "pct": row[p]})
    return rows, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows, cells = [], []
    for d in OOF:
        for c in CONFIGS:
            if (OOF[d] / f"{c}.npz").exists():
                r, cl = recall_table(d, c)
                rows += r
                cells += cl
    df = pd.DataFrame(rows)
    full = df[df.config == "all_bands"][["dataset", "stage", "recall_pct"]] \
        .rename(columns={"recall_pct": "recall_all_bands_pct"})
    df = df.merge(full, on=["dataset", "stage"], how="left")
    df["d_recall_pp"] = df["recall_all_bands_pct"] - df["recall_pct"]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cd = pd.DataFrame(cells)
    ref = cd[cd.config == "all_bands"][["dataset", "ref_stage", "pred_stage", "pct"]] \
        .rename(columns={"pct": "pct_all_bands"})
    cd = cd.merge(ref, on=["dataset", "ref_stage", "pred_stage"], how="left")
    cd["d_pp"] = cd["pct_all_bands"] - cd["pct"]
    cd.to_csv(out.with_name(out.stem + "_rows.csv"), index=False)
    print(f"wrote {out} ({len(df)} rows) and {out.with_name(out.stem + '_rows.csv')} ({len(cd)} rows)")
    show = df[df.config.isin(["no_delta", "no_low_theta", "no_sigma"])]
    print(show.pivot_table(index=["config", "dataset"], columns="stage",
                           values="d_recall_pp").round(2))


if __name__ == "__main__":
    main()
