"""Verify raw sleep-database label conventions before re-running experiments.

Independent of data_loader_sleep: reads the hypnogram files directly and
dumps raw token histograms and EDF headers so that the label mapping used by
the loaders can be checked against the official database documentation.

Checks performed
----------------
dreams     : raw 5 s token histogram + header line of HypnogramAASM_*.txt and
             HypnogramR&K_*.txt per patient; 30 s epoch distribution under the
             documented mapping (AASM: 5=W 4=REM 3=N1 2=N2 1=N3; R&K:
             5=W 4=REM 3=S1 2=S2 1=S3 0=S4); EDF sampling rate, duration and
             EEG channel names; hypnogram/EEG length alignment (factor).
isruc      : raw token histogram of the hypnogram .txt per subject; EDF/rec
             sampling rate, duration and channel names (first subject only).
sleep_edf  : EDF header + annotation description histogram of the first
             sleep-cassette PSG/Hypnogram pair (R&K event names expected).

Usage (workstation):
    python code/verify_dataset_labels.py --dataset dreams \
        --dreams-dir /mnt/data1/home/tanhuang/datasets/DREAMS/DatabasePatients
    python code/verify_dataset_labels.py --dataset all \
        --dreams-dir ... --isruc-dir /mnt/data1/home/tanhuang/datasets/ISRUC-SLEEP \
        --sleep-edf-dir /mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0

Output: results/diagnostics/label_verification_<ts>.json + console summary.
"""

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

STAGE_NAMES = ["W", "N1", "N2", "N3", "REM"]


def _read_tokens(path):
    """Read a hypnogram text file; return (header, [raw tokens as str])."""
    header = None
    tokens = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                if header is None:
                    header = line.strip("[]")
                continue
            tokens.append(line.split()[0])
    return header, tokens


def _edf_info(path):
    """EDF header info via mne (no preload). Returns dict or error string.

    ISRUC-Sleep subgroup 1 stores EDF-compatible files with a ``.rec``
    extension, which mne refuses by name; fall back to pyedflib for the header.
    """
    try:
        import mne
        raw = mne.io.read_raw_edf(str(path), preload=False, verbose="error")
        eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
        dur = raw.n_times / raw.info["sfreq"]
        return {
            "sfreq": float(raw.info["sfreq"]),
            "n_times": int(raw.n_times),
            "duration_s": round(dur, 1),
            "duration_hms": time.strftime("%H:%M:%S", time.gmtime(dur)),
            "n_channels_total": len(raw.ch_names),
            "all_channels": list(raw.ch_names),
            "eeg_channels": eeg,
        }
    except Exception as e:  # noqa: BLE001 - diagnostic must not crash
        err = str(e)
    try:
        import pyedflib
        f = pyedflib.EdfReader(str(path))
        labels = list(f.getSignalLabels())
        rates = {round(float(f.getSampleFrequency(i)), 3) for i in range(len(labels))}
        n_times = max(int(f.getNSamples()[i]) for i in range(len(labels)))
        dur = n_times / max(rates)
        info = {
            "sfreq": sorted(rates),
            "n_times": n_times,
            "duration_s": round(dur, 1),
            "duration_hms": time.strftime("%H:%M:%S", time.gmtime(dur)),
            "n_channels_total": len(labels),
            "all_channels": labels,
            "physical_dimensions": {lab: str(f.getPhysicalDimension(i))
                                    for i, lab in enumerate(labels)},
            "reader": "pyedflib",
        }
        f.close()
        return info
    except Exception:  # noqa: BLE001
        return {"error": err}


def _token_histogram(tokens):
    """Histogram of raw tokens; numeric tokens sorted ascending, text after."""
    c = Counter(tokens)
    nums = {k: v for k, v in c.items() if re.fullmatch(r"-?\d+", k)}
    texts = {k: v for k, v in c.items() if k not in nums}
    out = {}
    for k in sorted(nums, key=int):
        out[k] = nums[k]
    out.update(dict(sorted(texts.items())))
    return out


def _map_documented(tokens, variant):
    """Map raw 5 s tokens to 0-4 under the documented DREAMS convention.

    variant="aasm": 5=W 4=REM 3=N1 2=N2 1=N3; 0/-1/-2/-3 unknown.
    variant="rk":   5=W 4=REM 3=S1 2=S2 1=S3 0=S4; -1/-2/-3 unknown.
    Text labels are accepted as a fallback. Unknown -> -1.
    """
    text_map = {"W": 0, "WAKE": 0, "REM": 4, "R": 4, "N1": 1, "S1": 1,
                "N2": 2, "S2": 2, "N3": 3, "S3": 3, "N4": 3, "S4": 3,
                "MT": -1, "MOV": -1, "?": -1}
    if variant == "aasm":
        num_map = {5: 0, 4: 4, 3: 1, 2: 2, 1: 3}
        unknown_nums = {0, -1, -2, -3}
    else:
        num_map = {5: 0, 4: 4, 3: 1, 2: 2, 1: 3, 0: 3}
        unknown_nums = {-1, -2, -3}
    labels = []
    for t in tokens:
        u = t.upper()
        if u in text_map:
            labels.append(text_map[u])
            continue
        try:
            v = int(t)
        except ValueError:
            labels.append(-1)
            continue
        if v in num_map:
            labels.append(num_map[v])
        elif v in unknown_nums:
            labels.append(-1)
        else:
            labels.append(-1)
    return np.asarray(labels, dtype=int)


def _epoch_distribution(labels_5s, n_epochs_30s):
    """Majority-vote 5 s -> 30 s labels; unknown votes excluded."""
    if len(labels_5s) == 0:
        return None
    factor = max(1, len(labels_5s) // max(1, n_epochs_30s))
    out = []
    for i in range(n_epochs_30s):
        chunk = labels_5s[i * factor:(i + 1) * factor]
        chunk = chunk[chunk != -1]
        if len(chunk) == 0:
            continue
        vals, counts = np.unique(chunk, return_counts=True)
        out.append(int(vals[np.argmax(counts)]))
    return out


def check_dreams(data_dir):
    root = Path(data_dir)
    if root.name.lower() != "databasepatients":
        root = root / "DatabasePatients"
    # DREAMS ships two expert scorings per patient (AASM and R&K).  The loader
    # consumes the AASM file, so the AASM pool is the one that describes the
    # training data; the R&K pool is kept separately as a cross-check and must
    # not be summed into it (doing so counted every night twice and inflated
    # the reported epoch total).
    report = {"database": "DREAMS Patients", "root": str(root), "patients": {},
              "pooled_30s_counts": [0] * 5, "pooled_30s_counts_rk": [0] * 5}

    psg_files = []
    for ext in ("*.edf", "*.rec"):
        for f in sorted(root.rglob(ext)):
            if any(k in f.name.lower() for k in ("hyp", "annot", "scor", "stage")):
                continue
            psg_files.append(f)

    for psg in psg_files:
        m = re.search(r"(\d+)$", psg.stem.lower())
        pid = m.group(1) if m else None
        entry = {"psg": psg.name, "edf": _edf_info(psg)}

        for variant, pattern in (("aasm", f"HypnogramAASM_patient{pid}.txt"),
                                 ("rk", f"HypnogramR&K_patient{pid}.txt")):
            f = psg.parent / pattern
            if not f.exists():
                entry[variant] = {"found": False}
                continue
            header, tokens = _read_tokens(f)
            hist = _token_histogram(tokens)
            labels5 = _map_documented(tokens, variant)
            unknown5 = int((labels5 == -1).sum())

            n30 = None
            edf = entry["edf"]
            if "sfreq" in edf:
                n30 = int(edf["n_times"] / edf["sfreq"]) // 30
            epoch_counts = [0] * 5
            factor = None
            if n30:
                ep = _epoch_distribution(labels5, n30)
                if ep is not None:
                    for v in ep:
                        epoch_counts[v] += 1
                    factor = len(labels5) // n30
                    pool = (report["pooled_30s_counts"] if variant == "aasm"
                            else report["pooled_30s_counts_rk"])
                    for v in ep:
                        pool[v] += 1

            entry[variant] = {
                "found": True,
                "file": f.name,
                "header": header,
                "n_lines": len(tokens),
                "token_histogram": hist,
                "unknown_5s": unknown5,
                "factor_5s_to_30s": factor,
                "n_epochs_30s": n30,
                "epoch_distribution_documented_mapping": dict(
                    zip(STAGE_NAMES, epoch_counts)),
            }
        report["patients"][psg.stem] = entry

    pooled = dict(zip(STAGE_NAMES, report["pooled_30s_counts"]))
    total = max(1, sum(report["pooled_30s_counts"]))
    report["pooled_30s_percent"] = {k: round(100.0 * v / total, 2)
                                    for k, v in pooled.items()}
    pooled_rk = dict(zip(STAGE_NAMES, report["pooled_30s_counts_rk"]))
    total_rk = max(1, sum(report["pooled_30s_counts_rk"]))
    report["pooled_30s_percent_rk"] = {k: round(100.0 * v / total_rk, 2)
                                       for k, v in pooled_rk.items()}
    report["verdict"] = {
        "expected": "N2 must be the majority stage (healthy/patient nights); "
                    "a majority in any other slot means the mapping is wrong. "
                    "pooled_30s_counts pools the AASM scorings only, because "
                    "that is the file the loader consumes; the R&K scorings are "
                    "reported under pooled_30s_counts_rk.",
        "pooled_30s_counts": pooled,
        "pooled_30s_counts_rk": pooled_rk,
        "pooled_30s_percent": report["pooled_30s_percent"],
        "pooled_30s_percent_rk": report["pooled_30s_percent_rk"],
    }
    return report


def check_isruc(data_dir, max_subjects=3):
    root = Path(data_dir)
    sub = root / "subgroup1"
    if not sub.exists():
        sub = root
    report = {"database": "ISRUC-Sleep subgroup1", "root": str(root),
              "subjects": {}, "notes": []}

    def _numeric_key(d):
        return (0, int(d.name)) if d.name.isdigit() else (1, d.name)

    subj_dirs = sorted([d for d in sub.iterdir() if d.is_dir()], key=_numeric_key)
    for d in subj_dirs[:max_subjects]:
        entry = {"dir": d.name}
        recs = list(d.glob("*.rec")) + list(d.glob("*.Rec")) + \
            list(d.glob("*.edf")) + list(d.glob("*.EDF"))
        if recs:
            entry["edf"] = _edf_info(recs[0])
        txts = sorted(d.glob("*.txt"))
        entry["hypnograms"] = {}
        for t in txts[:4]:
            header, tokens = _read_tokens(t)
            entry["hypnograms"][t.name] = {
                "header": header,
                "n_lines": len(tokens),
                "token_histogram": _token_histogram(tokens),
            }
        if not txts:
            report["notes"].append(f"{d.name}: no .txt hypnogram found")
        report["subjects"][d.name] = entry
    report["verdict"] = {
        "expected": "ISRUC *.txt hypnograms carry one numeric AASM code per 30 s "
                    "epoch: 0=W, 1=N1, 2=N2, 3=N3, 5=REM (4 is unused). The code "
                    "5->REM matters: the loader must map 5 to REM, not to N3.",
    }
    return report


def check_sleep_edf(data_dir, max_pairs=1):
    root = Path(data_dir)
    report = {"database": "Sleep-EDF Expanded (sleep-cassette)",
              "root": str(root), "pairs": [], "notes": []}
    try:
        import mne
    except ImportError:
        report["notes"].append("mne not available; Sleep-EDF check skipped")
        return report

    cassette = None
    for cand in ("sleep-cassette", "sleep-telemetry"):
        if (root / cand).exists():
            cassette = root / cand
            break
    if cassette is None:
        cassette = root
        report["notes"].append("no sleep-cassette folder; scanning root")

    psgs = sorted(cassette.glob("*PSG.edf"))[:max_pairs]
    if not psgs:
        report["notes"].append("no *PSG.edf found")
        return report
    for psg in psgs:
        # PSG is SC4001E0-PSG.edf while the hypnogram is SC4001EC-Hypnogram.edf:
        # the record letter differs, so the shared prefix stops one character
        # before the type suffix ('SC4001E').
        stem = psg.name.split("-PSG")[0][:-1]
        hyp = sorted(cassette.glob(f"{stem}*Hypnogram*")) + \
            sorted(cassette.glob(f"{stem}*hypnogram*"))
        entry = {"psg": psg.name, "edf": _edf_info(psg), "hypnogram": None}
        if hyp:
            try:
                # mne.read_annotations() dropped its verbose kwarg in recent
                # releases, so call it without any keyword arguments.
                ann = mne.read_annotations(str(hyp[0]))
                desc = Counter(a["description"] for a in ann)
                entry["hypnogram"] = {
                    "file": hyp[0].name,
                    "n_events": int(ann.duration.size),
                    "description_histogram": dict(desc),
                }
            except Exception as e:  # noqa: BLE001
                entry["hypnogram"] = {"error": str(e)}
        report["pairs"].append(entry)
    report["verdict"] = {
        "expected": "Sleep-EDF sleep-cassette hypnograms use R&K event names "
                    "('Sleep stage W/1/2/3/4/R', movement/unknown variants); "
                    "state the R&K scoring convention in the manuscript",
    }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", choices=("dreams", "isruc", "sleep_edf", "all"),
                    default="all")
    ap.add_argument("--dreams-dir",
                    default="/mnt/data1/home/tanhuang/datasets/DREAMS/DatabasePatients")
    ap.add_argument("--isruc-dir",
                    default="/mnt/data1/home/tanhuang/datasets/ISRUC-SLEEP")
    ap.add_argument("--sleep-edf-dir",
                    default="/mnt/data1/home/tanhuang/datasets/sleep-edf-database-expanded-1.0.0")
    ap.add_argument("--max-isruc-subjects", type=int, default=3)
    ap.add_argument("--max-sleep-edf-pairs", type=int, default=1)
    ap.add_argument("--out-dir",
                    default=str(Path(__file__).resolve().parents[1] / "results" / "diagnostics"))
    args = ap.parse_args()

    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "sections": {}}
    if args.dataset in ("dreams", "all"):
        report["sections"]["dreams"] = check_dreams(args.dreams_dir)
    if args.dataset in ("isruc", "all"):
        report["sections"]["isruc"] = check_isruc(args.isruc_dir, args.max_isruc_subjects)
    if args.dataset in ("sleep_edf", "all"):
        report["sections"]["sleep_edf"] = check_sleep_edf(args.sleep_edf_dir, args.max_sleep_edf_pairs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"label_verification_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nJSON report written to: {out}")

    # Console summary
    if "dreams" in report["sections"]:
        d = report["sections"]["dreams"]
        print("\n===== DREAMS Patients =====")
        print(f"pooled 30 s distribution (AASM scorings, the files the loader "
              f"reads): {dict(zip(STAGE_NAMES, d['pooled_30s_counts']))}")
        print(f"percent: {d['pooled_30s_percent']}")
        print(f"pooled 30 s distribution (R&K scorings, cross-check only): "
              f"{dict(zip(STAGE_NAMES, d['pooled_30s_counts_rk']))}")
        print(f"percent: {d['pooled_30s_percent_rk']}")
        for pid, e in list(d["patients"].items())[:3]:
            for variant in ("aasm", "rk"):
                v = e.get(variant, {})
                if v.get("found"):
                    print(f"  {pid} [{variant}] header={v['header']!r} "
                          f"hist={v['token_histogram']} factor={v['factor_5s_to_30s']}")
        print("  ... (full details in JSON)")
    if "isruc" in report["sections"]:
        print("\n===== ISRUC-Sleep =====")
        for sid, e in list(report["sections"]["isruc"]["subjects"].items())[:3]:
            hdr = e.get("edf") or {}
            if "error" in hdr:
                print(f"  {sid}/ header unavailable: {hdr['error']}")
            else:
                dims = hdr.get("physical_dimensions") or {}
                units = sorted({d for d in dims.values() if d})
                print(f"  {sid}/ channels={hdr.get('all_channels')} "
                      f"sfreq={hdr.get('sfreq')} units={units}")
            for name, h in (e.get("hypnograms") or {}).items():
                print(f"  {sid}/{name} header={h['header']!r} "
                      f"n={h['n_lines']} hist={h['token_histogram']}")
        for n in report["sections"]["isruc"]["notes"]:
            print(f"  note: {n}")
    if "sleep_edf" in report["sections"]:
        print("\n===== Sleep-EDF =====")
        for p in report["sections"]["sleep_edf"]["pairs"]:
            print(f"  {p['psg']} edf={p['edf']}")
            h = p.get("hypnogram") or {}
            if "description_histogram" in h:
                print(f"  hypnogram events: {h['description_histogram']}")
            elif "error" in h:
                print(f"  [!] hypnogram matched ({h.get('file', '?')}) but "
                      f"reading failed: {h['error']}")
            else:
                print("  [!] no hypnogram paired with this PSG; check the "
                      "<record><letter>-Hypnogram.edf naming pattern")


if __name__ == "__main__":
    main()
