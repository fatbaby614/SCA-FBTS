"""
Build the submission-ready supplementary data file for Table 3.

Reads  : results/clinical_metrics/clinical_metrics_per_night.csv  (raw, 15-16 dp)
Writes : paper/SleepMedicine/Table3_night_level_sleep_metrics.csv  (submission format)

Changes applied:
  - column names renamed to plain-English labels with units
  - metric columns rounded to 3 decimal places (raw file carries IEEE-754 noise
    up to 16 dp, e.g. 77.64566000000001)
  - `source` column folded into the column names (Manual / Predicted)
  - `algorithm` / `source` / `subject` / `night` sorted for stable diffing
  - one row per algorithm x night x scoring-source

Every value is copied from the raw CSV; no metric is recomputed here.
"""
import pandas as pd
from pathlib import Path

ROOT = Path(r"d:\THWork\Sleep-algorithms")
SRC = ROOT / "results" / "clinical_metrics" / "clinical_metrics_per_night.csv"
OUT = ROOT / "paper" / "SleepMedicine" / "Table3_night_level_sleep_metrics.csv"

COLUMN_MAP = {
    "algorithm": "Algorithm",
    "subject": "Subject_ID",
    "night": "Night_index",
    "source": "Scoring_source",
    "TST": "TST_hours",
    "SE": "Sleep_efficiency_pct",
    "WASO": "WASO_hours",
    "N1": "Stage_N1_pct",
    "N2": "Stage_N2_pct",
    "N3": "Stage_N3_pct",
    "REM": "Stage_REM_pct",
}

SOURCE_LABEL = {"manual": "Manual", "pred": "Predicted"}

METRIC_COLS = ["TST", "SE", "WASO", "N1", "N2", "N3", "REM"]
ROUND_TO = 3

df = pd.read_csv(SRC)
df["source"] = df["source"].map(SOURCE_LABEL)
df = df.rename(columns=COLUMN_MAP)

metric_cols_new = [COLUMN_MAP[c] for c in METRIC_COLS]
df[metric_cols_new] = df[metric_cols_new].round(ROUND_TO)

df = df.sort_values(["Algorithm", "Subject_ID", "Night_index", "Scoring_source"]).reset_index(drop=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8")

# integrity checks before reporting success
manual = df[df["Scoring_source"] == "Manual"]
stage_sum = manual[["Stage_N1_pct", "Stage_N2_pct", "Stage_N3_pct", "Stage_REM_pct"]].sum(axis=1)
print(f"wrote {OUT}")
print(f"  rows              = {len(df)}")
print(f"  algorithms        = {df['Algorithm'].nunique()}")
print(f"  subjects          = {df['Subject_ID'].nunique()}")
print(f"  nights            = {df.groupby(['Subject_ID', 'Night_index']).ngroups}")
print(f"  scoring sources   = {sorted(df['Scoring_source'].unique())}")
print(f"  stage % sum range = [{stage_sum.min():.6f}, {stage_sum.max():.6f}] (must be 100)")
print(f"  TST range (h)     = [{df['TST_hours'].min():.3f}, {df['TST_hours'].max():.3f}]")
print(f"  SE range  (%)     = [{df['Sleep_efficiency_pct'].min():.3f}, {df['Sleep_efficiency_pct'].max():.3f}]")