# PGMSIF · FBG impact analysis

This local web app turns raw fiber Bragg grating recordings into an impact
report. The analysis runs in Python on this computer. You can use it without
internet access after installing the dependencies.

## Start the app

Run these commands from the repository root, with Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
demo\start.cmd
```

On later runs, double-click **demo/start.cmd**. On macOS or Linux, use
`.venv/bin/python` for installation and run `.venv/bin/python -m demo.server --open`.
With an active environment, the equivalent command is `python -m demo.server --open`.

Open [the local analyzer](http://127.0.0.1:8765/) and keep the terminal running.
Press Ctrl+C in that terminal to stop the service. If port 8765 is occupied,
use `python -m demo.server --port 8766 --open`.

## Give a one-minute demo

1. Click **Sample CSV**, then drag the downloaded file onto **Raw recordings**.
   Alternatively, use **Use Expert 12** to load the same readings.
2. Switch between **Raw** and **Filtered**. Both show the change in wavelength
   from the baseline in picometers (pm). Select sensor names to hide or show
   traces. Move the pointer over the plot or use the arrow keys to read a sample.
3. Click **Generate impact report**. For Expert 12, the bare sensor receives
   four votes. The first vote occurs at 2.78 s. The other two sensors receive none.
4. Use **Download PDF** for a printable report or **CSV** for measurements
   by recording and channel. A batch PDF includes a summary and one page per file.
5. Choose **New analysis**, then **All 7 files** and **Generate impact report**.
   The seven experiments give 21 sensor traces. The detectors flag seven bare,
   three copper and two steel traces. Select Expert 9 to show an experiment
   in which all three sensors respond.

The preview starts with a sample for illustration. Select a recording to enable
analysis. The app keeps no upload history. Download the results before reloading
or starting a new analysis. The server listens only on this computer.

## Prepare a recording

Use UTF-8 CSV, TXT or TSV with comma, tab or semicolon separators. Supply the
original positive wavelengths in nanometers. Include 110–12,000 rows per file,
at 50 Hz. Keep the first 100 samples quiet. Up to 12 files with distinct names,
60,000 samples and 8 MB in total can be processed together.

| File layout | Interpretation |
| --- | --- |
| Four columns | Time in seconds, FBG1 (copper), FBG2 (bare), FBG3 (steel) |
| Three columns | FBG1, FBG2, FBG3 with time inferred at 50 Hz from 0 s |
| Eight numeric instrument columns | Column 1 is time and columns 6–8 are FBG1, FBG2, FBG3 |

Optional headers can put columns in any order. Use `time,FBG1,FBG2,FBG3`
or the material names `Copper`, `Bare` and `Steel`. Time must increase by
approximately 0.02 seconds per row. Use the **Input guide** for an example.

## Read the impact report

- The app subtracts the baseline and compares four filters. The detectors use
  the Savitzky–Golay result (11 samples, polynomial order 3).
- Peak, threshold, derivative and change-point detectors each cast a vote.
  Two or more votes anywhere in a channel recording flag that trace. Detector
  times can differ. Multiple sensors can respond to a single impact. A flag
  indicates a possible response and cannot establish structural damage.
- Time-domain measurements use the filtered event window. FFT and four-level
  db4 wavelets use up to 101 samples around the first positive vote. Short
  windows can introduce edge effects. The wavelet table shows total energy,
  approximation energy, detail energy and entropy. Dashes mark unavailable values.
- The four engineering scores use fixed ranges from the 12 flagged study
  traces. Averages include available values for flagged traces only. The small
  and unequal groups limit comparisons between sensor packages.
- Complete 24-feature rows are standardized using the study data and projected
  onto its PCA axes, three K-means centers and trained autoencoder. The UMAP
  chart shows only the archived study. These exploratory models describe
  similarities and do not determine the detector votes.

## Files and checks

| File | Purpose |
| --- | --- |
| `index.html`, `workspace.css`, `workspace.js` | File selection, signal plots, results and downloads |
| `server.py` | Flask routes for examples, preview and analysis |
| `analysis.py` | Read and validate recordings, run the project algorithms and summarize results |
| `patterns.py` | Load the study reference and project new feature rows |
| `impact_report.py` | Generate the PDF and CSV in memory |
| `study.html` | Offline viewer for the archived study and pipeline phases |

Keep the repository's `raw_data` and archived `results` folders alongside the
code. For a static, read-only exploration, open `demo/study.html` directly.
To check the application and the archived viewer's data, run the following from
the repository root.

```shell
python -m unittest discover -s tests -v
python demo/export_data.py --check
```
