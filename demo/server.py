"""Local raw-file analysis service. Start from the project root with python -m demo.server."""
import argparse
import base64
from datetime import datetime
from pathlib import Path
import re
import threading
import webbrowser

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from .analysis import ROOT, InputError, METRICS, analyze, parse_recording, prepare, summarize
from .impact_report import report_csv, report_pdf
from .patterns import reference

DEMO = Path(__file__).resolve().parent
SAMPLES = {int(re.search(r"expert(\d+)", path.name, re.I)[1]): path
           for path in (ROOT / "raw_data").glob("*expert*.txt")}
app = Flask(__name__, static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=9 * 1024 * 1024, MAX_FORM_PARTS=20,
                  TRUSTED_HOSTS=["localhost", "127.0.0.1"])
app.json.sort_keys = False


@app.after_request
def response_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/")
@app.get("/<path:filename>")
def frontend(filename="index.html"):
    if Path(filename).suffix.lower() not in {".html", ".js", ".css", ".png", ".svg"}:
        abort(404)
    return send_from_directory(DEMO, filename)


@app.get("/api/examples/<int:expert>")
def sample(expert):
    path = SAMPLES.get(expert)
    if not path:
        abort(404)
    frame, _ = parse_recording(path.read_bytes())
    return app.response_class(frame.to_csv(index=False), mimetype="text/csv",
                              headers={"Content-Disposition": f'attachment; filename="Expert-{expert}.csv"'})


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify(error="This upload is too large. Choose files totaling 8 MB or less."), 413


@app.errorhandler(InputError)
def invalid(error):
    return jsonify(error=str(error)), 400


def read_batch():
    files = request.files.getlist("files")
    if not 1 <= len(files) <= 12:
        raise InputError("Choose between 1 and 12 recordings.")
    batch = []
    size = 0
    samples = 0
    for file in files:
        name = re.split(r"[/\\]", file.filename or "")[-1].strip()
        if not name or len(name) > 180 or any(ord(c) < 32 for c in name):
            raise InputError("Use a file name of 1 to 180 printable characters.")
        if Path(name).suffix.lower() not in {".txt", ".tsv", ".csv"}:
            raise InputError(f"{name}: choose a TXT, TSV or CSV recording.")
        if any(item[0].casefold() == name.casefold() for item in batch):
            raise InputError(f"{name}: each recording needs a distinct file name.")
        data = file.read()
        size += len(data)
        if size > 8 * 1024 * 1024:
            raise InputError("Choose files totaling 8 MB or less.")
        try:
            frame, inferred = parse_recording(data)
        except InputError as exc:
            raise InputError(f"{name}: {exc}") from exc
        samples += len(frame)
        if samples > 60000:
            raise InputError("Split this batch into groups of at most 60,000 samples.")
        batch.append((name, frame, inferred))
    return batch


@app.post("/api/preview")
@app.post("/api/analyze")
def process():
    if request.headers.get("X-PGMSIF") != "1":
        abort(403)
    full_report = request.path == "/api/analyze"
    records = []
    for name, frame, inferred in read_batch():
        record = prepare(name, frame, inferred)
        if full_report:
            analyze(record, frame)
        records.append(record)
    if not full_report:
        return jsonify(records=records)

    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z")
    summary = summarize(records)
    pdf = report_pdf(records, summary, generated)
    return jsonify(records=records, summary=summary, generated=generated,
                   metrics=[metric[:3] for metric in METRICS], reference=reference().umap,
                   pdf=base64.b64encode(pdf).decode("ascii"), csv=report_csv(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the demo in your browser")
    args = parser.parse_args()
    reference()
    if args.open:
        threading.Timer(1, webbrowser.open, args=[f"http://127.0.0.1:{args.port}/"]).start()
    app.run(host="127.0.0.1", port=args.port, debug=False)
