(() => {
    "use strict";
    const byId = id => document.getElementById(id);
    const channelButtons = Array.from(document.querySelectorAll("[data-channel]"));
    const metricButtons = Array.from(byId("metric-tabs").querySelectorAll("button"));
    const channels = channelButtons.map(button => button.dataset.channel);
    const colors = channelButtons.map(button => getComputedStyle(button).getPropertyValue("--signal").trim());
    const plot = byId("wave");
    const scope = byId("scope");
    const upload = byId("files");
    const drop = byId("drop");
    const run = byId("run");
    const model = {
        files: [], records: [], sample: null, report: null, selected: 0,
        mode: "raw", busy: false, group: 0, cursor: null,
    };

    function node(tag, text) {
        const item = document.createElement(tag);
        item.textContent = text;
        return item;
    }

    function message(id, text = "") {
        byId(id).textContent = text;
        byId(id).hidden = !text;
    }

    function format(value, digits = 3) {
        if (value == null || !Number.isFinite(value)) return "—";
        if (value !== 0 && Math.abs(value) < 10 ** -digits) return value.toExponential(2);
        return value.toLocaleString("en-US", { maximumFractionDigits: digits });
    }

    function setBusy(busy, label = "") {
        model.busy = busy;
        byId("report-link").hidden = busy || !model.report;
        for (const control of document.querySelectorAll(".upload-card button")) control.disabled = busy;
        run.disabled = busy || !model.records.length;
        run.classList.toggle("busy", busy);
        run.querySelector("span").textContent = busy ? label : "Generate impact report";
        byId("analysis").setAttribute("aria-busy", String(busy));
    }

    async function sampleFile(expert) {
        const response = await fetch("./api/examples/" + expert);
        if (!response.ok) throw new Error("Could not load the study recording. Check the Python server.");
        return new File([await response.blob()], "Expert-" + expert + ".csv", { type: "text/csv" });
    }

    async function processFiles(files, endpoint) {
        const form = new FormData();
        files.forEach(file => form.append("files", file));
        let response;
        try {
            response = await fetch("./api/" + endpoint, {
                method: "POST", headers: { "X-PGMSIF": "1" }, body: form,
            });
        } catch {
            throw new Error("The local analysis service is unavailable. Start demo/start.cmd and try again.");
        }
        if (!response.headers.get("content-type")?.includes("application/json")) {
            throw new Error("Could not run the analysis. Check the local Python server and retry.");
        }
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Review the input guide and retry.");
        return result;
    }

    function updateList() {
        const hasFiles = Boolean(model.files.length);
        byId("clear").hidden = !hasFiles;
        byId("file-list").hidden = !hasFiles;
        drop.classList.toggle("compact", hasFiles);
        byId("drop-title").textContent = hasFiles ? "Add recordings" : "Drop recordings here";
        byId("file-list").replaceChildren(...model.files.map((file, index) => {
            const li = document.createElement("li");
            const label = node("span", file.name);
            label.title = file.name;
            const remove = node("button", "×");
            remove.setAttribute("aria-label", "Remove " + file.name);
            remove.addEventListener("click", () => selectFiles(model.files.filter((_, i) => i !== index)));
            li.append(label, node("small", format(model.records[index].time.length) + " samples"), remove);
            return li;
        }));
        const select = byId("preview-select");
        select.replaceChildren(...model.records.map((record, i) => new Option(record.name, i)));
        select.value = String(model.selected);
    }

    function discardReport() {
        for (const id of ["pdf", "csv"]) {
            const link = byId(id);
            if (link.hasAttribute("href")) URL.revokeObjectURL(link.href);
            link.removeAttribute("href");
        }
        byId("report-link").hidden = true;
        model.report = null;
    }

    async function selectFiles(files, examples = []) {
        if (model.busy) return;
        setBusy(true, "Checking recordings…");
        message("error");
        message("status");
        try {
            if (examples.length) files = await Promise.all(examples.map(sampleFile));
            if (files.length > 12 || files.reduce((sum, file) => sum + file.size, 0) > 8 * 1024 * 1024) {
                throw new Error("Choose up to 12 files totaling 8 MB or less.");
            }
            const { records } = files.length ? await processFiles(files, "preview") : { records: [] };
            discardReport();
            model.files = files;
            model.records = records;
            model.selected = 0;
            updateList();
            resetPlot();
            if (records.some(record => record.inferred)) {
                message("status", "Three-column files use an assumed sample rate of 50 Hz.");
            }
        } catch (error) {
            message("error", error.message + (model.files.length ? " Your previous selection is still loaded." : ""));
        } finally {
            setBusy(false);
        }
    }

    function activeRecord() {
        return model.records[model.selected] || model.sample;
    }

    function resetPlot() {
        model.cursor = null;
        channelButtons.forEach(button => button.setAttribute("aria-pressed", "true"));
        switchSignal("raw");
    }

    function switchSignal(mode) {
        model.mode = mode;
        for (const name of ["raw", "filtered"]) byId(name).setAttribute("aria-pressed", String(mode === name));
        updatePlot();
    }

    function updatePlot() {
        const record = activeRecord();
        if (!record) return;
        const isPreview = byId("report").hidden && model.records.length > 1;
        byId("scope-name").hidden = isPreview;
        byId("preview-select").hidden = !isPreview;
        byId("preview-select").value = String(model.selected);
        byId("scope-name").textContent = model.records.length ? record.name : "Sample · Expert 12";
        byId("samples").textContent = format(record.time.length);
        byId("duration").textContent = format(record.time.at(-1) - record.time[0], 2) + " s";
        byId("rate-label").textContent = record.inferred ? "Assumed rate" : "Sample rate";
        byId("rate").textContent = "50 Hz";
        byId("cursor").hidden = true;
        drawWave();
    }

    function canvasContext(canvas) {
        const ratio = window.devicePixelRatio || 1;
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
        const ctx = canvas.getContext("2d");
        ctx.scale(ratio, ratio);
        ctx.font = '12px "Segoe UI", sans-serif';
        return { ctx, width, height };
    }

    function drawWave() {
        const record = activeRecord();
        if (!record || !plot.clientWidth) return;
        const { ctx, width, height } = canvasContext(plot);
        const left = 42;
        const right = width - 14;
        const showingReport = !byId("report").hidden;
        const firstVote = Math.min(...record.sensors
            .filter(s => showingReport && s.flagged && channelButtons[channels.indexOf(s.channel)].getAttribute("aria-pressed") === "true")
            .map(s => s.first));
        const showMarker = Number.isFinite(firstVote);
        const top = showMarker ? 29 : 13;
        const bottom = height - 33;
        const last = record.time.length - 1;
        const active = channels.filter((_, i) => channelButtons[i].getAttribute("aria-pressed") === "true");
        let low = 0;
        let high = 0;
        for (const id of active) {
            for (const mode of showingReport ? [model.mode] : ["raw", "filtered"]) {
                const trace = record[mode][id];
                low = Math.min(low, ...trace);
                high = Math.max(high, ...trace);
            }
        }
        const span = high - low || 1;
        const order = Math.pow(10, Math.floor(Math.log10(span / 4)));
        const tick = [1, 2, 2.5, 5, 10].find(step => step * order >= span / 4) * order;
        low = Math.floor((low - span * .02) / tick) * tick;
        high = Math.ceil((high + span * .02) / tick) * tick;
        const x = index => left + index * (right - left) / last;
        const y = value => top + (high - value) * (bottom - top) / (high - low);
        ctx.fillStyle = "#b6ced8";
        ctx.textAlign = "right";
        ctx.lineWidth = 1;
        for (let i = 0; i <= Math.round((high - low) / tick); i++) {
            const value = low + tick * i;
            const level = y(value);
            ctx.fillText(format(+value.toPrecision(7), 2), left - 8, level + 4, left - 9);
            ctx.strokeStyle = Math.abs(value) < tick / 1000 ? "#54717c" : "#33515e";
            ctx.beginPath();
            ctx.moveTo(left, level);
            ctx.lineTo(right, level);
            ctx.stroke();
        }
        const steps = width < 400 ? 3 : 5;
        for (let i = 0; i <= steps; i++) {
            const index = Math.round(last * i / steps);
            ctx.strokeStyle = "#2b4a59";
            ctx.beginPath();
            ctx.moveTo(x(index), top);
            ctx.lineTo(x(index), bottom);
            ctx.stroke();
            ctx.textAlign = i === steps ? "right" : (i === 0 ? "left" : "center");
            ctx.fillText(format(record.time[index], 2) + " s", x(index), bottom + 21, (right - left) / steps - 4);
        }
        ctx.lineJoin = "round";
        for (const channel of [...active].reverse()) {
            const trace = record[model.mode][channel];
            ctx.strokeStyle = colors[channels.indexOf(channel)];
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            trace.forEach((value, index) => ctx.lineTo(x(index), y(value)));
            ctx.stroke();
        }
        if (showMarker) {
            const marker = x(record.time.indexOf(firstVote));
            const label = "First vote · " + format(firstVote) + " s";
            ctx.save();
            ctx.beginPath();
            ctx.strokeStyle = "#ffe3a9";
            ctx.setLineDash([3, 4]);
            ctx.moveTo(marker, top - 8);
            ctx.lineTo(marker, bottom);
            ctx.stroke();
            ctx.textAlign = "center";
            ctx.fillStyle = "#ffe3a9";
            const half = ctx.measureText(label).width / 2;
            ctx.fillText(label, Math.min(width - half, Math.max(half, marker)), 13);
            ctx.restore();
        }
        const cursor = byId("cursor");
        cursor.hidden = model.cursor == null;
        if (cursor.hidden) return;
        const index = model.cursor;
        ctx.beginPath();
        ctx.strokeStyle = "#d5edf3";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.moveTo(x(index), top);
        ctx.lineTo(x(index), bottom);
        ctx.stroke();
        cursor.style.left = x(index) > width / 2 ? ".5rem" : "auto";
        cursor.style.right = x(index) > width / 2 ? "auto" : ".5rem";
        const readings = active.map(channel => {
            const name = channelButtons[channels.indexOf(channel)].textContent;
            return name + "   " + format(record[model.mode][channel][index], 2) + " pm";
        });
        cursor.textContent = [format(record.time[index]) + " s", ...readings].join("\n");
    }

    function showCursor(event) {
        if (!activeRecord()) return;
        const rect = plot.getBoundingClientRect();
        const fraction = (event.clientX - rect.left - 42) / (rect.width - 56);
        model.cursor = Math.round(Math.max(0, Math.min(1, fraction)) * (activeRecord().time.length - 1));
        drawWave();
    }

    function table(id, columns, rows) {
        const table = document.createElement("table");
        const header = table.createTHead().insertRow();
        for (const column of columns) {
            const cell = node("th", column);
            cell.scope = "col";
            header.append(cell);
        }
        const body = table.createTBody();
        for (const cells of rows) {
            const row = body.insertRow();
            cells.forEach((value, index) => {
                const cell = node(index ? "td" : "th", value);
                if (!index) cell.scope = "row";
                if (value === "Flagged") cell.className = "positive";
                row.append(cell);
            });
        }
        byId(id).replaceChildren(table);
    }

    function renderSummary() {
        const { summary, records, generated } = model.report;
        const count = records.length;
        const flagged = summary.reduce((sum, row) => sum + row.flagged, 0);
        const rate = records.some(r => r.inferred) ? "50 Hz (assumed where time is missing)" : "50 Hz";
        byId("report-meta").textContent = count + (count === 1 ? " recording" : " recordings") + " · " + rate + " · " + generated;
        byId("verdict").textContent = flagged + " of " + count * 3 + " sensor traces flagged";
        const hits = summary.filter(row => row.flagged);
        if (hits.length) {
            const best = hits.reduce((a, b) => a.means.peak_shift_abs >= b.means.peak_shift_abs ? a : b);
            const name = best.material === "Bare" ? "Bare fiber" : best.material;
            if (count === 1) {
                const first = Math.min(...records[0].sensors.filter(s => s.flagged).map(s => s.first));
                const peak = hits.length === 1 ? "a peak shift" : "the largest peak shift";
                byId("summary-text").textContent = "Possible impact. The first detector responded at " + format(first) +
                    " s on a flagged trace. " + name + " recorded " + peak + " of " + format(best.means.peak_shift_abs) + " pm.";
            } else {
                const affected = records.filter(r => r.sensors.some(s => s.flagged)).length;
                byId("summary-text").textContent = "Possible impacts in " + affected + " of " + count +
                    " recordings. " + name + " had the largest mean peak shift (" + format(best.means.peak_shift_abs) + " pm).";
            }
        } else {
            byId("summary-text").textContent = "No channel reached the two-vote threshold. Inspect individual detector votes below.";
        }
        table("summary-table", ["Sensor", "Flagged", "Mean peak (pm)", "Mean wavelet energy (pm²)", "Mean detail energy (pm²)"],
            summary.map(row => [
                row.material + " · " + row.channel, row.flagged + " / " + count,
                format(row.means.peak_shift_abs), format(row.means.Wavelet_Energy), format(row.means.Detail_Energy),
            ]));
        byId("summary-table").querySelectorAll("tbody tr").forEach((row, i) => {
            const bar = node("span", "");
            bar.className = "bar";
            bar.style.setProperty("--share", summary[i].flagged / count * 100 + "%");
            row.cells[1].prepend(bar);
        });
        const selector = byId("record-select");
        selector.replaceChildren(...records.map((record, i) => new Option(record.name, i)));
        selector.value = String(model.selected);
    }

    function renderRecording() {
        const { sensors } = activeRecord();
        const flagged = sensors.filter(sensor => sensor.flagged).length;
        byId("record-verdict").textContent = flagged + " of 3 channels flagged in this recording.";
        const columns = ["Method", ...sensors.map(sensor => sensor.material)];
        const rows = Object.keys(sensors[0].votes).map(name => [
            name, ...sensors.map(sensor => sensor.votes[name] == null ? "No" : format(sensor.votes[name]) + " s"),
        ]);
        rows.push(["Votes", ...sensors.map(sensor => sensor.count + " / 4")]);
        rows.push(["Decision", ...sensors.map(sensor => sensor.flagged ? "Flagged" : "Not flagged")]);
        table("vote-table", columns, rows);
        renderMetrics();
        updatePlot();
    }

    function renderMetrics() {
        const { sensors } = activeRecord();
        const group = model.group;
        metricButtons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === group)));
        byId("study-map").hidden = group !== 4;
        const notes = [
            "Scores run from 0 to 1 using the 12 flagged study traces as a fixed reference. Values outside those ranges are clipped. Missing components are omitted.",
            "Measurements use the filtered event window. Peak shift is the largest absolute shift within four seconds of the first vote.",
            "FFT and four-level db4 wavelets use up to 101 samples around the first vote. Window edges can influence wavelet estimates.",
            "Baseline noise in picometers, measured over the first 100 samples. The detector uses Savitzky–Golay smoothing (11 samples, order 3).",
            "Exploratory results for traces with 24 complete features. PCA, three K-means groups and the trained autoencoder use the study reference. Groups describe similarity between sensor responses.",
        ];
        byId("metric-note").textContent = notes[group] + (group === 3 ? "" : " A dash means the value is unavailable.");
        const rows = [];
        function add(label, read) {
            rows.push([label, ...sensors.map(sensor => {
                const value = read(sensor);
                return typeof value === "string" ? value : format(value);
            })]);
        }
        if (group < 3) {
            const ranges = [[23, 27], [0, 13], [13, 23]];
            if (group === 1) {
                add("First positive vote (s)", sensor => sensor.first);
                add("Peak time (s)", sensor => sensor.peakTime);
            }
            for (const [key, label, unit] of model.report.metrics.slice(...ranges[group])) {
                const title = group === 0 ? key + " · " + label : label;
                add(title + (unit ? " (" + unit + ")" : ""), sensor => sensor.metrics[key]);
            }
        } else if (group === 3) {
            for (const key of Object.keys(sensors[0].noise)) {
                const label = key === "savitzky_golay" ? "Savitzky–Golay" : key[0].toUpperCase() + key.slice(1).replaceAll("_", " ");
                add(label + " (pm)", sensor => sensor.noise[key]);
            }
        } else {
            add("PCA · component 1", s => s.pattern?.pc[0]);
            add("PCA · component 2", s => s.pattern?.pc[1]);
            add("Largest PC1 contribution", s => {
                const feature = s.pattern?.contributor;
                return model.report.metrics.find(([key]) => key === feature)?.[1] || feature?.replaceAll("_", " ");
            });
            add("K-means group", s => s.pattern?.cluster);
            add("Autoencoder · latent 1", s => s.pattern?.latent[0]);
            add("Autoencoder · latent 2", s => s.pattern?.latent[1]);
            add("Reconstruction MSE", s => s.pattern?.mse);
        }
        table("metric-table", ["Measurement", ...sensors.map(s => s.material)], rows);
    }

    function drawMap() {
        const map = byId("umap");
        if (!map.clientWidth || !model.report) return;
        const { ctx, width, height } = canvasContext(map);
        const points = model.report.reference;
        function axis(key, start, stop) {
            const values = points.map(row => row[key]);
            const min = Math.min(...values);
            const span = Math.max(...values) - min;
            return value => start + (stop - start) * (value - min) / span;
        }
        const x = axis("UMAP1", 16, width - 78);
        const y = axis("UMAP2", height - 28, 25);
        const colors = { Bare: "#006b61", Copper: "#995021", Steel: "#334f98" };
        for (const point of points) {
            ctx.fillStyle = colors[point.Material];
            ctx.beginPath();
            ctx.arc(x(point.UMAP1), y(point.UMAP2), 4, 0, Math.PI * 2);
            ctx.fill();
            const material = width < 490 ? point.Material[0] : point.Material;
            ctx.fillText(material + " " + point.Expert.slice(7), x(point.UMAP1) + 7, y(point.UMAP2) + 4);
        }
    }

    function changePage() {
        const report = location.hash === "#report" && Boolean(model.report) && !model.busy;
        if (location.hash === "#report" && !report) history.replaceState(null, "", "#analysis");
        byId("report").hidden = !report;
        byId("analysis").hidden = report;
        byId("analysis-link").removeAttribute("aria-current");
        byId("report-link").removeAttribute("aria-current");
        byId(report ? "report-link" : "analysis-link").setAttribute("aria-current", "page");
        if (report) {
            byId("report-plot").append(scope);
            byId("signal-title").textContent = "Sensor response";
            byId("record-select").value = String(model.selected);
            renderRecording();
            byId("report-title").focus({ preventScroll: true });
        } else {
            document.querySelector(".workspace").append(scope);
            byId("signal-title").textContent = "Signal preview";
            updatePlot();
        }
        window.scrollTo(0, 0);
    }

    async function generate() {
        if (model.busy || !model.files.length) return;
        setBusy(true, "Analyzing recordings…");
        message("error");
        message("status", "Filtering the signals, checking detector votes and calculating the report…");
        try {
            const result = await processFiles(model.files, "analyze");
            const pdf = Uint8Array.from(atob(result.pdf), char => char.charCodeAt(0));
            discardReport();
            byId("pdf").href = URL.createObjectURL(new Blob([pdf], { type: "application/pdf" }));
            byId("csv").href = URL.createObjectURL(new Blob(["\ufeff", result.csv], { type: "text/csv;charset=utf-8" }));
            model.report = result;
            model.records = result.records;
            model.group = 0;
            byId("report-link").hidden = false;
            resetPlot();
            switchSignal("filtered");
            renderSummary();
            history.pushState(null, "", "#report");
            setBusy(false);
            changePage();
        } catch (error) {
            message("error", error.message);
        } finally {
            message("status");
            setBusy(false);
        }
    }

    drop.addEventListener("click", () => upload.click());
    upload.addEventListener("change", () => {
        if (upload.files.length) selectFiles([...model.files, ...upload.files]);
        upload.value = "";
    });
    for (const eventName of ["dragover", "drop"]) {
        window.addEventListener(eventName, event => event.preventDefault());
    }
    drop.addEventListener("dragover", () => drop.classList.add("dragging"));
    drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
    drop.addEventListener("drop", event => {
        drop.classList.remove("dragging");
        if (event.dataTransfer.files.length) selectFiles([...model.files, ...event.dataTransfer.files]);
    });
    byId("example").addEventListener("click", () => selectFiles([], [12]));
    byId("batch").addEventListener("click", () => selectFiles([], [7, 8, 9, 10, 11, 12, 13]));
    byId("clear").addEventListener("click", () => selectFiles([]));
    byId("guide-button").addEventListener("click", () => byId("guide").showModal());
    byId("reset").addEventListener("click", () => {
        location.hash = "analysis";
        selectFiles([]);
    });
    byId("preview-select").addEventListener("change", event => {
        model.selected = Number(event.target.value);
        model.cursor = null;
        updatePlot();
    });
    byId("record-select").addEventListener("change", event => {
        model.selected = Number(event.target.value);
        model.cursor = null;
        renderRecording();
    });
    run.addEventListener("click", generate);
    metricButtons.forEach((button, index) => button.addEventListener("click", () => {
        model.group = index;
        renderMetrics();
    }));
    byId("raw").addEventListener("click", () => switchSignal("raw"));
    byId("filtered").addEventListener("click", () => switchSignal("filtered"));
    channelButtons.forEach(button => button.addEventListener("click", () => {
        const pressed = button.getAttribute("aria-pressed") === "true";
        if (pressed && channelButtons.filter(b => b.getAttribute("aria-pressed") === "true").length === 1) return;
        button.setAttribute("aria-pressed", String(!pressed));
        drawWave();
    }));
    plot.addEventListener("pointermove", showCursor);
    plot.addEventListener("pointerdown", showCursor);
    plot.addEventListener("pointerleave", () => { model.cursor = null; drawWave(); });
    plot.addEventListener("keydown", event => {
        if (!activeRecord() || !["ArrowLeft", "ArrowRight", "Escape"].includes(event.key)) return;
        event.preventDefault();
        const last = activeRecord().time.length - 1;
        const offset = event.key === "ArrowLeft" ? -1 : 1;
        model.cursor = event.key === "Escape" ? null : Math.min(last, Math.max(0, (model.cursor ?? 0) + offset));
        drawWave();
    });
    new ResizeObserver(drawWave).observe(plot);
    new ResizeObserver(drawMap).observe(byId("umap"));
    window.addEventListener("hashchange", changePage);
    changePage();

    async function start() {
        if (location.protocol === "file:") {
            byId("offline").hidden = false;
            byId("analysis").hidden = true;
            return;
        }
        try {
            const sample = await sampleFile(12);
            const result = await processFiles([sample], "preview");
            model.sample = result.records[0];
            if (!model.records.length) updatePlot();
        } catch {
            byId("scope-name").textContent = "Sample preview unavailable";
            byId("offline").hidden = true;
            if (!model.records.length) byId("offline").hidden = false;
        }
    }
    start();
})();
