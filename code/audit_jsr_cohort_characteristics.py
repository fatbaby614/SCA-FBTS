"""Summarise source demographics for the participants in the JSR evaluation."""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


AUDIT = Path(__file__).resolve().parents[1] / "results/jsr"


def participants(dataset):
    path = AUDIT / "scoring_followup_20261203" / dataset / "fold_check.npz"
    with np.load(path, allow_pickle=False) as archive:
        return pd.DataFrame({"person": archive["subject"].astype(str),
                             "record": archive["record_id"].astype(str)}).drop_duplicates()


def summary(sleep_root):
    sc = pd.read_csv(sleep_root / "sleep-edf-database-expanded-1.0.0/SC-subjects.csv")
    sc_ids = participants("sleep_edf").sort_values("record").drop_duplicates("person").copy()
    sc_ids["subject"] = sc_ids.person.str.extract(r"^SC-(\d+)$")[0].astype(int)
    sc_ids["night"] = sc_ids.record.str.extract(r"^SC4\d{2}([12])")[0].astype(int)
    sc = sc_ids.merge(sc, on=["subject", "night"], how="left", validate="one_to_one")
    sc["sex"] = sc["sex (F=1)"].map({1: "F", 2: "M"})

    isruc = pd.read_excel(sleep_root / "ISRUC-SLEEP/Details_subgroup_I_Submission.xlsx", header=2)
    isruc = isruc.rename(columns={"Subject": "subject", "Age": "age", "Sex": "sex"})
    isruc["subject"] = pd.to_numeric(isruc.subject, errors="coerce")
    ids = participants("isruc").assign(subject=lambda frame: frame.person.astype(int))
    isruc = ids.merge(isruc.dropna(subset=["subject"]), on="subject", how="left", validate="one_to_one")

    description = sleep_root / "DREAMS/The DREAMS Databases and Assessment Algorithm.pdf"
    text = subprocess.check_output(["pdftotext", "-f", "6", "-l", "8", "-layout", "-enc",
                                    "UTF-8", str(description), "-"]).decode("utf-8")
    records = re.findall(r"(?im)^\s*(patient\d+)\s+200Hz\s+(\d+)\s+(Man|Woman)\b", text)
    dreams = pd.DataFrame(records, columns=["person", "age", "sex"])
    dreams["sex"] = dreams.sex.map({"Woman": "F", "Man": "M"})
    dreams = participants("dreams").merge(dreams, on="person", how="left", validate="one_to_one")

    rows = []
    for dataset, frame in [("sleep_edf", sc), ("isruc", isruc), ("dreams", dreams)]:
        age = pd.to_numeric(frame.age, errors="raise")
        if age.isna().any() or not frame.sex.isin(["F", "M"]).all():
            raise ValueError(f"Incomplete age or sex in {dataset}. Review source metadata.")
        rows.append(dict(dataset=dataset, participants=len(frame), age_median=age.median(),
                         age_min=age.min(), age_max=age.max(), female=frame.sex.eq("F").sum(),
                         male=frame.sex.eq("M").sum()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sleep-root", type=Path, required=True)
    result = summary(parser.parse_args().sleep_root)
    result.to_csv(AUDIT / "cohort_characteristics.csv", index=False)
    print(result.to_string(index=False))
