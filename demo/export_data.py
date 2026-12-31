"""Build the static demo data from the repository's archived results.

Run with Python 3.10+ and no third-party packages:
    python demo/export_data.py
    python demo/export_data.py --check
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "assets" / "demo-data.js"
SAMPLE_RATE = 50
BASELINE_SAMPLES = 100
CHANNELS = [
    {"id": "FBG2", "name": "Bare fiber", "color": "#007d73"},
    {"id": "FBG1", "name": "Copper packaged", "color": "#a8552b"},
    {"id": "FBG3", "name": "Steel cased", "color": "#546e9b"},
]
RAW_COLUMNS = {"FBG1": 5, "FBG2": 6, "FBG3": 7}
MATERIAL_NAMES = {"FBG1": "Copper", "FBG2": "Bare", "FBG3": "Steel"}
DETECTORS = ("Peak", "Threshold", "Derivative", "ChangePoint")
INDICES = ("DSTI", "PEI", "SII", "DRI")
WAVELET_ENERGIES = {
    "totalEnergy": "Wavelet_Energy",
    "approximationEnergy": "Approximation_Energy",
    "detailEnergy": "Detail_Energy",
}
SQUARED_PM_PER_SQUARED_NM = 1_000_000


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def expert_id(label):
    match = re.search(r"expert\s*(\d+)", label, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Cannot find Expert number in {label!r}")
    return int(match[1])


def number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Expected a finite number, found {text!r}")
    return value


def read_votes(root):
    votes = {}
    decision_path = root / "results" / "phase4" / "phase4_method_results.csv"
    for row in read_csv(decision_path):
        key = expert_id(row["Dataset"]), row["FBG"]
        choices = [row[detector] for detector in DETECTORS]
        if key in votes or any(choice not in {"YES", "NO"} for choice in choices):
            raise ValueError(f"Unexpected archived votes for Expert {key[0]} {key[1]}")
        fired = [choice == "YES" for choice in choices]
        expected = "IMPACT" if sum(fired) >= 2 else "NO IMPACT"
        if row["Final_Result"] != expected:
            raise ValueError(f"Archived consensus disagrees with the votes for Expert {key[0]} {key[1]}")
        votes[key] = fired
    return votes


def early_focus(time, bare_trace):
    """Choose a useful initial view from an early filtered bare-fiber excursion.

    This is a plotting aid, independent of the archived impact decisions.
    """
    candidates = [
        index
        for index in range(1, len(time) - 1)
        if 2 <= time[index] <= 8
    ]
    if not candidates:
        raise ValueError("Recording does not cover the interval used to set the initial view")
    anchor = max(
        candidates,
        key=lambda index: abs(
            (bare_trace[index + 1] - bare_trace[index - 1])
            / (time[index + 1] - time[index - 1])
        ),
    )
    center = time[anchor]
    focus = [round(max(time[0], center - 1.5), 6), round(min(time[-1], center + 2.5), 6)]
    return round(center, 6), focus


def read_trial(raw_path, processed_path, votes):
    trial_id = expert_id(raw_path.name)
    with raw_path.open(encoding="utf-8-sig", newline="") as source:
        samples = list(csv.reader(source, delimiter="\t"))
    if len(samples) < BASELINE_SAMPLES or any(len(row) != 8 for row in samples):
        raise ValueError(f"Unexpected raw recording shape in {raw_path.name}")
    processed = read_csv(processed_path)
    time = [number(row[0]) for row in samples]
    if len(processed) != len(time) or any(
        not math.isclose(number(row["Time"]), stamp, rel_tol=0, abs_tol=1e-7)
        for row, stamp in zip(processed, time)
    ):
        raise ValueError(f"Raw and filtered recordings do not share a sampling grid in Expert {trial_id}")
    if any(right <= left for left, right in zip(time, time[1:])):
        raise ValueError(f"Non-increasing timestamps in Expert {trial_id}")

    raw = {}
    filtered = {}
    for channel in CHANNELS:
        channel_id = channel["id"]
        readings = [number(row[RAW_COLUMNS[channel_id]]) for row in samples]
        baseline = fmean(readings[:BASELINE_SAMPLES])
        raw[channel_id] = [round(1000 * (reading - baseline), 3) for reading in readings]
        filtered[channel_id] = [1000 * number(row[f"{channel_id}_processed"]) for row in processed]

    center, focus = early_focus(time, filtered["FBG2"])
    return {
        "id": trial_id,
        "time": [round(value, 6) for value in time],
        "raw": raw,
        "filtered": {
            channel_id: [round(value, 3) for value in readings]
            for channel_id, readings in filtered.items()
        },
        "votes": {channel_id: votes[trial_id, channel_id] for channel_id in raw},
        "focus": focus,
        "focusCenter": center,
    }


def read_indices(root, votes):
    grouped = {channel["id"]: [] for channel in CHANNELS}
    indices_path = root / "results" / "phase8" / "phase8_engineering_indices.csv"
    seen = set()
    for row in read_csv(indices_path):
        trial, channel = expert_id(row["Expert"]), row["FBG"]
        key = trial, channel
        if key in seen or row["Material"] != MATERIAL_NAMES[channel]:
            raise ValueError(f"Unexpected engineering indices for Expert {trial} {channel}")
        seen.add(key)
        if sum(votes[key]) >= 2:
            if row["Impact_Status"] != "IMPACT" or row["Index_Status"] != "VALID":
                raise ValueError(f"Missing valid engineering indices for Expert {trial} {channel}")
            metrics = {metric: number(row[metric]) for metric in INDICES}
            if any(not 0 <= value <= 1 for value in metrics.values()):
                raise ValueError(f"An engineering index is outside [0, 1] for Expert {trial} {channel}")
            grouped[channel].append(metrics)
        elif row["Impact_Status"] != "NO IMPACT" or any(row[metric] for metric in INDICES):
            raise ValueError(f"Unexpected engineering indices for unflagged Expert {trial} {channel}")
    if seen != set(votes):
        raise ValueError("Phase 4 and phase 8 do not contain the same channel-recordings")

    return [
        {
            "channel": channel_id,
            "count": len(rows),
            **{metric.lower(): round(fmean(row[metric] for row in rows), 6) for metric in INDICES},
        }
        for channel_id, rows in grouped.items()
    ]


def read_wavelet_summary(root, votes):
    grouped = {channel["id"]: [] for channel in CHANNELS}
    path = root / "results" / "phase6" / "phase6_multidomain_features.csv"
    source_metrics = (*WAVELET_ENERGIES.values(), "Wavelet_Entropy")
    seen = set()
    for row in read_csv(path):
        trial = expert_id(row["File"])
        sensor = row["Sensor"]
        channel = sensor.removesuffix("_processed")
        key = trial, channel
        if sensor != f"{channel}_processed" or key not in votes or key in seen:
            raise ValueError(f"Unexpected wavelet record for Expert {trial} {sensor}")
        seen.add(key)
        flagged = sum(votes[key]) >= 2
        expected = "IMPACT" if flagged else "NO IMPACT"
        if row["Phase4_Result"] != expected:
            raise ValueError(f"Wavelet record disagrees with the votes for Expert {trial} {channel}")
        if not flagged:
            if any(row[metric] for metric in source_metrics):
                raise ValueError(f"Unexpected wavelet values for unflagged Expert {trial} {channel}")
            continue

        energies = {metric: number(row[column]) for metric, column in WAVELET_ENERGIES.items()}
        total = energies["totalEnergy"]
        approximation = energies["approximationEnergy"]
        detail = energies["detailEnergy"]
        if total <= 0 or min(approximation, detail) < 0 or not math.isclose(total, approximation + detail):
            raise ValueError(f"Inconsistent wavelet energies for Expert {trial} {channel}")
        grouped[channel].append({
            **{metric: value * SQUARED_PM_PER_SQUARED_NM for metric, value in energies.items()},
            "entropy": number(row["Wavelet_Entropy"]),
            "detailShare": detail / total,
        })
    if seen != set(votes):
        raise ValueError("Phase 4 and phase 6 do not contain the same channel-recordings")

    # Average detail share by case so that louder recordings do not weigh more.
    metrics = (*WAVELET_ENERGIES, "entropy", "detailShare")
    return {
        channel: {"count": len(rows), **{metric: fmean(row[metric] for row in rows) for metric in metrics}}
        for channel, rows in grouped.items()
    }


def read_pca(root, votes):
    pca_path = root / "results" / "phase9" / "pca"
    variance = {
        row["Principal_Component"]: row
        for row in read_csv(pca_path / "phase9_pca_explained_variance.csv")
    }
    points = []
    for row in read_csv(pca_path / "phase9_pca_scores.csv"):
        channel = row["FBG"]
        if row["Impact_Status"] != "IMPACT" or row["Material"] != MATERIAL_NAMES[channel]:
            raise ValueError("PCA score contains an unexpected event or channel")
        points.append({
            "trial": expert_id(row["Expert"]),
            "channel": channel,
            "pc1": round(number(row["PC1"]), 6),
            "pc2": round(number(row["PC2"]), 6),
        })
    flagged = {key for key, flags in votes.items() if sum(flags) >= 2}
    if {(point["trial"], point["channel"]) for point in points} != flagged or len(points) != len(flagged):
        raise ValueError("PCA scores do not match the archived flagged channel-recordings")
    return {
        "pc1VariancePercent": round(number(variance["PC1"]["Explained_Variance_Percent"]), 6),
        "pc2VariancePercent": round(number(variance["PC2"]["Explained_Variance_Percent"]), 6),
        "explainedVariancePercent": round(number(variance["PC2"]["Cumulative_Explained_Variance_Percent"]), 6),
        "points": points,
    }


def build_data(root):
    votes = read_votes(root)
    raw_paths = sorted((root / "raw_data").glob("*.txt"), key=lambda path: expert_id(path.name))
    trial_ids = [expert_id(path.name) for path in raw_paths]
    if sorted(set(trial_ids)) != list(range(7, 14)) or len(trial_ids) != 7:
        raise ValueError("The demo expects one recording for each Expert from 7 through 13")
    expected = {(trial_id, channel["id"]) for trial_id in trial_ids for channel in CHANNELS}
    if set(votes) != expected:
        raise ValueError("Phase 4 does not contain votes for each channel in all seven recordings")
    processed_dir = root / "data" / "processed" / "final_phase_input"
    trials = [
        read_trial(raw_path, processed_dir / f"{raw_path.stem}_FINAL_FILTERED.csv", votes)
        for raw_path in raw_paths
    ]
    return {
        "sampleRate": SAMPLE_RATE,
        "channels": CHANNELS,
        "trials": trials,
        "indices": read_indices(root, votes),
        "waveletSummary": read_wavelet_summary(root, votes),
        "pca": read_pca(root, votes),
        "focusMethod": "Strongest absolute centered slope of the filtered bare trace from 2 to 8 seconds. Used for the initial chart view only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the existing JS data is up to date")
    args = parser.parse_args()
    payload = build_data(ROOT)
    # Classic JavaScript permits opening the demo directly from the file system.
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    output = f"// Generated by demo/export_data.py.\nwindow.FBG_DEMO_DATA = {data};\n"
    if args.check:
        # Text mode permits Git's normal LF/CRLF conversion on Windows.
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != output:
            parser.error("demo/assets/demo-data.js is outdated. Run python demo/export_data.py.")
        print("Demo data is up to date.")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(output, encoding="utf-8", newline="\n")
        print(f"Wrote {len(output):,} bytes to {OUTPUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
