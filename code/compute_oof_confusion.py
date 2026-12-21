"""Compute pooled 5x5 confusion matrices from OOF prediction npz files.

Scans results/oof_predictions_<dataset>_<algo>_<ts>.npz for every dataset
(sleep_edf, isruc, dreams) produced by generate_hypnogram_oof.py and writes
one confusion-matrix JSON per dataset.

Cross-checks Sleep-EDF OOF-derived metrics against the final 2026-11-22
evaluation tables to confirm whether the OOF npz files are consistent with
the final result tables.

Stage order convention: 0=W, 1=N1, 2=N2, 3=N3, 4=REM.

Usage (workstation):
    python code/compute_oof_confusion.py

Outputs:
    results/common/oof_confusion_matrices/<dataset>_oof_confusion_<ts>.json
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime

import numpy as np

BASE = os.environ.get(
    "SLEEP_ALGO_BASE", "/mnt/data1/home/tanhuang/code/EEG_code/Sleep-algorithms")
STAGES = ["W", "N1", "N2", "N3", "REM"]
KNOWN_DATASETS = ("sleep_edf", "isruc", "dreams")

# Final 2026-11-22 table values for cross-check (accuracy / kappa / macro-F1).
FINAL_1122 = {
    "SCA-FBTS": (0.7663, 0.6500, 0.6967),
    "TinySleepNet": (0.8065, 0.7123, 0.7249),
    "DeepSleepNet": (0.7806, 0.6832, 0.7102),
    "SSC-SleepNet": (0.7425, 0.6140, 0.6668),
}


def main() -> None:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
    )

    files = sorted(glob.glob(os.path.join(BASE, "results", "oof_predictions_*.npz")))
    print(f"found {len(files)} npz files")
    now = datetime.now().isoformat()
    per_dataset = {}

    for path in files:
        name = os.path.basename(path)
        dataset = next((d for d in KNOWN_DATASETS if name.startswith(f"oof_predictions_{d}_")), None)
        if dataset is None:
            print(f"\n== {name}: unknown dataset prefix, skip")
            continue
        out = per_dataset.setdefault(
            dataset,
            {"generated_at": now, "stage_order": STAGES, "source_files": [], "models": {}},
        )
        out["source_files"].append(name)
        print(f"\n== {name}")
        data = np.load(path, allow_pickle=True)
        keys = list(data.files)
        print(f"   keys={keys}")
        if not {"oof_true", "oof_pred"}.issubset(set(keys)):
            print("   -> missing oof_true/oof_pred, skip")
            continue

        y_true = np.asarray(data["oof_true"]).astype(int)
        y_pred = np.asarray(data["oof_pred"]).astype(int)
        n = len(y_true)
        subjects = data["subject"] if "subject" in keys else None
        n_subj = len(set(subjects.tolist())) if subjects is not None else None

        acc = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro")
        bacc = balanced_accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
        per_stage_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(5)))

        # cross-check against final 11-22 table (Sleep-EDF only)
        model_key = None
        if dataset == "sleep_edf":
            for k in FINAL_1122:
                if k in name:
                    model_key = k
                    break
        ref = FINAL_1122.get(model_key) if model_key else None
        if ref:
            print(
                f"   OOF acc={acc:.4f} kappa={kappa:.4f} macroF1={mf1:.4f} bacc={bacc:.4f}"
                f" | final1122 acc={ref[0]:.4f} kappa={ref[1]:.4f} macroF1={ref[2]:.4f}"
                f" | diff acc={acc - ref[0]:+.4f}"
            )
        else:
            print(f"   OOF acc={acc:.4f} kappa={kappa:.4f} macroF1={mf1:.4f} bacc={bacc:.4f}")
        print(f"   n_epochs={n} n_subjects={n_subj}")
        print(f"   per-stage F1: " + ", ".join(f"{s}={f:.3f}" for s, f in zip(STAGES, per_stage_f1)))
        print("   confusion rows=true cols=pred:")
        header = "        " + " ".join(f"{s:>7}" for s in STAGES)
        print(header)
        for i, row in enumerate(cm):
            print(f"   {STAGES[i]:>5}  " + " ".join(f"{v:7d}" for v in row))

        out["models"][name] = {
            "n_epochs": int(n),
            "n_subjects": n_subj,
            "accuracy": round(float(acc), 4),
            "kappa": round(float(kappa), 4),
            "macro_f1": round(float(mf1), 4),
            "balanced_accuracy": round(float(bacc), 4),
            "per_stage_f1": {s: round(float(v), 4) for s, v in zip(STAGES, per_stage_f1)},
            "confusion_matrix": cm.tolist(),
        }

    outdir = os.path.join(BASE, "results", "common", "oof_confusion_matrices")
    os.makedirs(outdir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for dataset, out in sorted(per_dataset.items()):
        outpath = os.path.join(outdir, f"{dataset}_oof_confusion_{ts}.json")
        with open(outpath, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nsaved -> {outpath}")
    if not per_dataset:
        print("\nno OOF npz files matched oof_predictions_<dataset>_*.npz")


if __name__ == "__main__":
    main()
