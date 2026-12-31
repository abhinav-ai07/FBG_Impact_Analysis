# PGMSIF demo website

Open `index.html` in a browser. The site works offline, with no build, package
installation, or active Python pipeline. Keep the files in this directory together.

For an HTTP preview from the repository root, run:

```shell
python -m http.server 8765 --directory demo
```

Then open `http://localhost:8765/`.

## Suggested demo

The numbered navigation shows four stages with six presentation points each.
Use **Continue** to advance, or choose a stage directly.

1. **Introduction.** Describe the experiment and the three sensor installations.
2. **Methodology.** Expand **Explore a recorded impact** and switch Expert 12
   from **Raw** to **Filtered** on the same vertical scale. **View all nine
   phases** explains the algorithms and their outputs.
3. **System Architecture.** Follow the data from disk through the Python runner
   and see how the demo packages saved results for offline viewing.
4. **Results and Discussion.** Expand **Compare sensor measurements** and switch
   from detail energy to detail share. Use the tables to review the full results.

With the chart focused, use the left and right arrow keys to inspect individual
samples. **Recording options and detector votes** contains the time range,
sensor toggles, scale setting, detector votes, and CSV export. The download
uses the displayed time range, signal type, and sensors.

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
