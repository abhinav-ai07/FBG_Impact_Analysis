"""Portable output for one recording or a batch, generated entirely in memory."""
import csv
import io

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from .analysis import DETECTORS, INDICES, METRICS

INK = "#132b3b"
MUTED = "#455e6d"
GREEN = "#01695f"
LINES = ["#00786e", "#c36626", "#4569b0"]
WIDTH, HEIGHT = A4


def number(value):
    if value is None:
        return "-"
    if 0 < abs(value) < 0.001 or abs(value) >= 1e5:
        return f"{value:.2e}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def report_csv(records):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow([
        "Recording", "Channel", "Sensor", "Flagged", "Votes", "First positive (s)", "Peak time (s)",
        *(f"{name} (s)" for name in DETECTORS),
        *(f"{key} ({unit})" if unit else key for key, _, unit, _ in METRICS),
        "PC1", "PC2", "K-means group", "Latent 1", "Latent 2", "Reconstruction MSE",
    ])
    for record in records:
        name = record["name"]
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        for sensor in record["sensors"]:
            features = sensor["metrics"]
            model = sensor["pattern"] or {}
            writer.writerow([
                name, sensor["channel"], sensor["material"], sensor["flagged"], sensor["count"],
                sensor.get("first"), sensor.get("peakTime"), *sensor["votes"].values(),
                *(features.get(key) for key, *_ in METRICS),
                *model.get("pc", [None, None]), model.get("cluster"),
                *model.get("latent", [None, None]), model.get("mse"),
            ])
    return output.getvalue()


def report_pdf(records, summary, generated):
    output = io.BytesIO()
    pdf = Canvas(output, pagesize=A4, pageCompression=1)
    pdf.setTitle("PGMSIF | FBG impact report")
    pdf.setAuthor("PGMSIF / RV College of Engineering")

    def text(x, y, value, size=10, color=INK, bold=False, right=False):
        pdf.setFillColor(HexColor(color))
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        draw = pdf.drawRightString if right else pdf.drawString
        draw(x, HEIGHT - y, str(value))

    def header(label, title, subtitle):
        pdf.setFillColor(HexColor(GREEN))
        pdf.rect(0, HEIGHT - 6, WIDTH, 6, fill=1, stroke=0)
        text(38, 37, "PGMSIF    /    FBG IMPACT REPORT", 10, GREEN, True)
        text(557, 37, label, 9, MUTED, right=True)
        text(38, 73, title, 21, INK, True)
        text(38, 94, subtitle, 10, MUTED)

    def footer():
        text(38, 797, "Two of four votes flag a trace. Flags identify candidate responses and do not establish structural damage.", 9, MUTED)
        text(38, 818, f"RV College of Engineering     /     {generated}", 9, MUTED)
        text(557, 818, str(pdf.getPageNumber()), 9, MUTED, right=True)
        pdf.showPage()

    def row(y, values, heading=False, shaded=False):
        if heading or shaded:
            pdf.setFillColor(HexColor("#e0efeb" if heading else "#f3f7f9"))
            pdf.rect(38, HEIGHT - y - 5, 519, 17, fill=1, stroke=0)
        text(46, y, values[0], 9, GREEN if heading else INK, heading)
        for x, value in zip([315, 432, 548], values[1:]):
            text(x, y, value, 9, GREEN if heading else INK, heading, True)

    def plot(record):
        series = [np.array(record["filtered"][s["channel"]]) for s in record["sensors"]]
        bound = max(0.01, *(np.max(abs(data)) for data in series))
        text(38, 126, "Filtered wavelength shift", 12, INK, True)
        for i, sensor in enumerate(record["sensors"]):
            text(344 + 76 * i, 126, sensor["material"], 9, LINES[i], True)
        for i in (-1, 0, 1):
            pos = 189 - i * 44
            pdf.setStrokeColor(HexColor("#d8e4e9"))
            pdf.setLineWidth(0.55)
            pdf.line(92, HEIGHT - pos, 550, HEIGHT - pos)
            text(86, pos + 3, number(i * bound), 8, MUTED, right=True)
        text(40, 191, "pm", 8, MUTED)
        for j in range(2, -1, -1):
            trace = series[j]
            curve = pdf.beginPath()
            for i, value in enumerate(trace):
                x = 92 + 458 * i / (len(trace) - 1)
                y = HEIGHT - 189 + 44 * value / bound
                if i == 0:
                    curve.moveTo(x, y)
                else:
                    curve.lineTo(x, y)
            pdf.setStrokeColor(HexColor(LINES[j]))
            pdf.setLineWidth(0.8)
            pdf.drawPath(curve)
        text(92, 247, f"{number(record['time'][0])} s", 8, MUTED)
        text(550, 247, f"{number(record['time'][-1])} s", 8, MUTED, right=True)

    if len(records) > 1:
        total = sum(item["flagged"] for item in summary)
        header("BATCH SUMMARY", f"{total} of {3 * len(records)} sensor traces flagged",
               f"{len(records)} recordings at 50 Hz. Each recording contains three synchronized channels.")
        row(131, ["Sensor comparison", "Bare fiber", "Copper", "Steel"], True)
        row(150, ["Flagged traces", *(item["flagged"] for item in summary)])
        for i, key in enumerate(("peak_shift_abs", "Wavelet_Energy", "Detail_Energy", *INDICES)):
            label = {"peak_shift_abs": "Peak shift (pm)", "Wavelet_Energy": "Wavelet energy (pm²)",
                     "Detail_Energy": "Detail energy (pm²)"}.get(key, key)
            row(169 + i * 19, [label, *(number(item["means"][key]) for item in summary)], shaded=i % 2 == 0)
        text(38, 315, "Means include available measurements on flagged traces. A dash indicates an unavailable measurement.", 9, MUTED)
        text(38, 351, "Recording breakdown", 13, INK, True)
        row(377, ["Recording", "Bare fiber", "Copper", "Steel"], True)
        for i, record in enumerate(records):
            row(398 + i * 20, [f"{i + 1}. {short_name(record['name'], 178, 9)}",
                               *("Flagged" if s["flagged"] else "Not flagged" for s in record["sensors"])],
                shaded=i % 2 == 1)
        text(38, 670, "Reading the results", 12, INK, True)
        text(38, 693, "Detector votes apply to a full channel recording. Multiple channels can respond to the same physical event.", 9, MUTED)
        text(38, 711, "Compare packaging with care. Different mounting conditions and small groups can affect the averages.", 9, MUTED)
        text(38, 729, "Index scores use the reference study's 12 flagged traces for scaling. Higher scores depend on the index.", 9, MUTED)
        footer()

    for i, record in enumerate(records):
        sensors = record["sensors"]
        total = sum(s["flagged"] for s in sensors)
        header(f"RECORDING {i + 1} OF {len(records)}", f"{total} of 3 sensor traces flagged",
               f"{short_name(record['name'], 300, 10)}    /    {len(record['time']):,} samples    /    50 Hz" +
               (" (assumed)" if record["inferred"] else ""))
        plot(record)
        row(274, ["Detector votes", "Bare (FBG2)", "Copper (FBG1)", "Steel (FBG3)"], True)
        for j, method in enumerate(DETECTORS):
            values = [s["votes"][method] for s in sensors]
            row(292 + 17 * j, [method, *("No" if val is None else f"Yes, {number(val)} s" for val in values)], shaded=j % 2 == 1)
        row(363, ["Decision", *(f"{s['count']}/4   " + ("Flagged" if s["flagged"] else "Not flagged") for s in sensors)], True)
        text(38, 389, "Response measurements", 12, INK, True)
        metrics = METRICS[:14] + METRICS[18:22] + METRICS[-4:]
        for j, (key, label, unit, _) in enumerate(metrics):
            if key in INDICES:
                label = f"{key} - {label}"
            if unit:
                label += f" ({unit})"
            row(408 + j * 15, [label, *(number(s["metrics"].get(key)) for s in sensors)], shaded=j % 2 == 0)
        text(38, 748, "The baseline uses 100 samples. The order-3 Savitzky-Golay filter uses 11. Dashes mark unavailable values.", 9, MUTED)
        text(38, 762, "FFT and db4 wavelets use up to 101 samples around the first vote. Window edges can affect wavelet estimates.", 9, MUTED)
        text(38, 776, "Scores use the reference study's ranges. The CSV includes additional spectral and model measurements.", 9, MUTED)
        footer()
    pdf.save()
    return output.getvalue()


def short_name(name, limit, size):
    name = name.encode("cp1252", "replace").decode("cp1252")
    if stringWidth(name, "Helvetica", size) <= limit:
        return name
    while stringWidth(name + "...", "Helvetica", size) > limit:
        name = name[:-1]
    return name + "..."
