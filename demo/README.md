# PGMSIF demo website

Open `index.html` in a browser. The site works offline, with no build, package
installation, or active Python pipeline. Keep the files in this directory together.

For an HTTP preview from the repository root, run:

```shell
python -m http.server 8765 --directory demo
```

Then open `http://localhost:8765/`.

## Suggested demo

1. Open the signal explorer. Expert 12 starts on the raw traces near an early
   bare-fiber excursion.
2. Switch to **Filtered** to compare the same interval after Savitzky–Golay
   smoothing. The vertical scale matches the raw view by default. Select
   **Full recording** to put the excursion in context.
3. Open Expert 9 to compare a different response. Review the detector votes
   separately from the displayed transient window.
4. Open **Pipeline** and expand the nine phases for their inputs, methods, and
   outputs.
5. Open **Compare** to choose one of five wavelet measures or four engineering
   indices. Start with detail energy, then switch to detail share to see how
   their rankings differ.
6. Use the full wavelet and engineering tables to discuss the results, sample
   sizes, and experimental limitations.

With the chart focused, use the left and right arrow keys to inspect individual
samples. CSV export contains the displayed time range, signal type, and sensors.

## Data provenance

The data bundle uses the repository's raw recordings, processed signals, Phase 4
detector votes, Phase 6 wavelet features, Phase 8 engineering indices, and Phase 9
exploratory PCA outputs.
The transient view uses an early change in the filtered bare channel as a visual
reference. Detector votes describe the full channel recording.

The wavelet table and interactive chart summarize the Phase 6 feature CSV. The pipeline applies a
four-level db4 transform to a window of up to 101 filtered samples around each
flagged channel's earliest positive detector timestamp. Total, approximation,
and detail energy are sums of squared coefficients. Detail share averages the
per-case ratio of detail to total energy. The site converts archive energy from
nm² to pm² and displays entropy in bits.

The website reads a precomputed snapshot. To regenerate that snapshot from the
repository data and recreate the preview figure:

```shell
python demo/export_data.py
python demo/export_data.py --check
python demo/plot_hero.py
```

The data exporter uses the Python standard library. The plot script uses
Matplotlib from the project's existing requirements.
