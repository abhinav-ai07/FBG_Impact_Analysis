"""Analyze uploaded recordings with the same signal-processing functions as the CLI."""
import csv
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from changepoint_detection import detect_changepoint
from derivative_detection import detect_derivative
from peak_detection import detect_peak
from threshold_detection import detect_threshold
from phase8 import compute_dri, compute_dsti, compute_pei, compute_sii
from src.config import BASELINE_SAMPLES, MATERIAL_MAP, SAMPLING_FREQUENCY
from src.feature_extraction import extract_features_for_signal
from src.filtering.filter_comparison import apply_all_filters
from src.phase_6.fft_analysis import extract_fft_features
from src.phase_6.wavelet_analysis import extract_wavelet_features
from src.preprocessing.preprocessing_pipeline import preprocess_signal
from .patterns import reference

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("FBG2", "FBG1", "FBG3")
DETECTORS = {
    "Peak": detect_peak, "Threshold": detect_threshold,
    "Derivative": detect_derivative, "Change point": detect_changepoint,
}
INDICES = {"DSTI": compute_dsti, "PEI": compute_pei, "SII": compute_sii, "DRI": compute_dri}
RANGES = json.loads(
    (ROOT / "results/phase8/phase8_normalization_metadata.json").read_text(encoding="utf-8")
)["feature_ranges"]

# Keep the pipeline's native units for computation. Convert only for display/export.
METRICS = [
    ("peak_shift_abs", "Peak shift", "pm", 1000),
    ("residual_shift_abs", "Residual shift", "pm", 1000),
    ("rise_time_seconds", "Rise time", "s", 1),
    ("recovery_time_seconds", "Recovery time", "s", 1),
    ("peak_width_seconds", "Peak width", "s", 1),
    ("max_slope_abs", "Maximum slope", "pm/s", 1000),
    ("rms", "RMS", "pm", 1000),
    ("signal_energy", "Signal energy", "pm² s", 1e6),
    ("peak_to_peak", "Peak to peak", "pm", 1000),
    ("variance", "Variance", "pm²", 1e6),
    ("std_dev", "Standard deviation", "pm", 1000),
    ("entropy", "Signal entropy", "bits", 1),
    ("auc_abs", "Absolute area", "pm s", 1000),
    ("Dominant_Frequency", "Dominant frequency", "Hz", 1),
    ("Spectral_Energy", "Spectral energy", "pm²", 1e6),
    ("Spectral_Entropy", "Spectral entropy", "bits", 1),
    ("Spectral_Centroid", "Spectral centroid", "Hz", 1),
    ("Bandwidth", "Bandwidth", "Hz", 1),
    ("Wavelet_Energy", "Wavelet energy", "pm²", 1e6),
    ("Approximation_Energy", "Approximation energy", "pm²", 1e6),
    ("Detail_Energy", "Detail energy", "pm²", 1e6),
    ("Wavelet_Entropy", "Wavelet entropy", "bits", 1),
    ("Detail_Approx_Ratio", "Detail / approximation", "", 1),
    ("DSTI", "Dynamic strain transfer", "", 1),
    ("PEI", "Packaging efficiency", "", 1),
    ("SII", "Signal integrity", "", 1),
    ("DRI", "Dynamic response", "", 1),
]
HEADERS = {
    "time": {"time", "times", "seconds", "timestamp", "timestamps", "timesec", "timeseconds", "ts"},
    "FBG1": {"fbg1", "copper", "copperpackaged", "copperfbg"},
    "FBG2": {"fbg2", "bare", "barefiber", "barefibre", "barefbg"},
    "FBG3": {"fbg3", "steel", "steelcased", "steelfbg"},
}


class InputError(ValueError):
    """A recording error that the user can correct."""


def column_order(first):
    width = len(first)
    if width not in (3, 4, 8):
        raise InputError("Expected three wavelength columns, optionally with time, or eight raw columns.")
    try:
        float(first[0])
    except ValueError:
        names = [re.sub("[^a-z0-9]", "", col.lower()).removesuffix("nm") for col in first]
        order = []
        for name, aliases in HEADERS.items():
            if width == 3 and name == "time":
                continue
            matches = [i for i, column in enumerate(names) if column in aliases]
            if len(matches) != 1:
                raise InputError(f"Check the {name} header. Use time,FBG1,FBG2,FBG3 or download the sample CSV.")
            order.append(matches[0])
        return order, True
    if width == 8:
        return [0, 5, 6, 7], False
    return list(range(width)), False


def parse_recording(payload):
    try:
        text = payload.decode("utf-8-sig").strip(" \r\n")
    except UnicodeDecodeError as exc:
        raise InputError("Save the file as UTF-8 text or CSV.") from exc
    if not text or "\x00" in text:
        raise InputError("Upload a nonempty text recording.")
    line = text.splitlines()[0]
    delimiter = max((",", "\t", ";"), key=line.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    values = []
    width = None
    try:
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if width is None:
                width = len(row)
                order, header = column_order(row)
                if header:
                    continue
            if len(row) != width:
                raise InputError(f"Line {reader.line_num} has {len(row)} columns. Expected {width}.")
            try:
                values.append([float(row[i]) for i in order])
            except ValueError as exc:
                raise InputError(f"Check line {reader.line_num} for missing or nonnumeric readings.") from exc
            if len(values) > 12000:
                raise InputError("Each recording can contain up to 12,000 samples.")
    except csv.Error as exc:
        raise InputError(f"Invalid delimiter or quoting on line {reader.line_num}.") from exc

    if len(values) < 110:
        raise InputError(f"Found {len(values)} samples. At least 110 are needed for the baseline and detection.")
    matrix = np.asarray(values)
    if not np.isfinite(matrix).all():
        raise InputError("Time and wavelength values must be finite numbers.")
    inferred = matrix.shape[1] == 3
    time = np.arange(len(matrix)) / SAMPLING_FREQUENCY if inferred else matrix[:, 0]
    if not np.allclose(np.diff(time), 1 / SAMPLING_FREQUENCY, atol=1e-5, rtol=0.01):
        raise InputError("Time must increase by 0.02 seconds per row (50 Hz). Check gaps, duplicates and units.")
    wavelengths = matrix[:, -3:]
    if (wavelengths <= 0).any() or (wavelengths > 1e5).any():
        raise InputError("Use the original positive wavelengths in nanometers, before baseline correction.")
    frame = pd.DataFrame(wavelengths, columns=["FBG1", "FBG2", "FBG3"])
    frame.insert(0, "time", time)
    return frame, inferred


def prepare(name, frame, inferred):
    record = {
        "name": name, "inferred": inferred, "time": frame.time.to_list(),
        "raw": {}, "filtered": {}, "sensors": [],
    }
    for channel in CHANNELS:
        result = preprocess_signal(frame[channel], BASELINE_SAMPLES)
        raw = result["wavelength_shift"]
        filters = apply_all_filters(raw, SAMPLING_FREQUENCY)
        record["raw"][channel] = (raw * 1000).round(6).tolist()
        record["filtered"][channel] = (filters["savitzky_golay"] * 1000).tolist()
        record["sensors"].append({
            "channel": channel, "material": MATERIAL_MAP[channel],
            "baseline": float(result["baseline"]),
            "noise": {key: float(np.std(trace[:BASELINE_SAMPLES]) * 1000)
                      for key, trace in {"raw": raw, **filters}.items()},
        })
    return record


def analyze(record, frame):
    """Apply the Phase 4 vote and the Phase 5/6 event windows independently per channel."""
    for sensor in record["sensors"]:
        channel = sensor["channel"]
        signal = pd.Series(record["filtered"][channel]) / 1000
        votes = {}
        for name, detect in DETECTORS.items():
            fired, timestamp, *_ = detect(frame.time, signal)
            votes[name] = float(timestamp) if fired else None
        triggers = [value for value in votes.values() if value is not None]
        flagged = len(triggers) >= 2
        sensor.update(votes=votes, count=len(triggers), flagged=flagged, metrics={}, pattern=None)
        if not flagged:
            continue
        sensor["first"] = min(triggers)
        features = extract_features_for_signal(frame.time, signal, trigger_times=triggers)
        sensor["peakTime"] = float(features["peak_time"])
        index = int(np.searchsorted(frame.time.to_numpy(), sensor["first"]))
        window = signal.to_numpy()[max(0, index - 50):index + 51]
        features.update(extract_fft_features(window, np.diff(frame.time).mean()))
        features.update(extract_wavelet_features(window))
        noise = features["noise_std_nm"]
        features["SNR_linear"] = features["peak_shift_abs"] / noise if noise > 1e-15 else np.nan
        for key, calculate in INDICES.items():
            features[key], _ = calculate(features, RANGES)
        sensor["metrics"] = {
            key: float(features[key]) * factor if np.isfinite(features[key]) else None
            for key, _, _, factor in METRICS
        }
        sensor["pattern"] = reference().project(features)


def summarize(records):
    rows = []
    for channel in CHANNELS:
        sensors = [s for record in records for s in record["sensors"] if s["channel"] == channel]
        hits = [s for s in sensors if s["flagged"]]
        means = {}
        for key, *_ in METRICS:
            values = [s["metrics"][key] for s in hits if s["metrics"][key] is not None]
            means[key] = float(np.mean(values)) if values else None
        rows.append({"channel": channel, "material": MATERIAL_MAP[channel], "flagged": len(hits), "means": means})
    return rows
