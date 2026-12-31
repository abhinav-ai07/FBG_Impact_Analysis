(() => {
    "use strict";

    const data = window.FBG_DEMO_DATA;
    const explorer = document.getElementById("signal-demo");
    const recordingOptions = document.getElementById("recording-options");
    const trialSelect = document.getElementById("trial");
    const channelControls = document.getElementById("channels");
    const legend = document.getElementById("signal-legend");
    const waveform = document.getElementById("waveform");
    const readout = document.getElementById("readout");
    const windowNote = document.getElementById("window-note");
    const votesBody = document.getElementById("votes");
    const download = document.getElementById("download");
    const sharedScale = document.getElementById("shared-scale");
    const svgNamespace = "http://www.w3.org/2000/svg";
    const dashPatterns = { FBG2: "", FBG1: "7 3", FBG3: "2 3" };

    if (!data || !data.trials.length) {
        const message = document.createElement("p");
        message.className = "notice";
        message.textContent = "The recording data could not be loaded.";
        explorer.replaceWith(message);
        return;
    }

    explorer.hidden = false;
    recordingOptions.hidden = false;

    for (const trial of data.trials) {
        trialSelect.add(new Option(`Expert ${trial.id}`, trial.id));
    }
    trialSelect.value = data.trials.some(trial => trial.id === 12)
        ? "12"
        : String(data.trials[0].id);

    function makeSwatch(channel) {
        const swatch = document.createElement("span");
        swatch.className = "channel-line";
        swatch.style.color = channel.color;
        swatch.style.borderTopStyle = { FBG1: "dashed", FBG3: "dotted" }[channel.id] || "solid";
        swatch.setAttribute("aria-hidden", "true");
        return swatch;
    }

    const channelInputs = data.channels.map(channel => {
        const label = document.createElement("label");
        label.className = "channel-option";
        const input = document.createElement("input");
        input.type = "checkbox";
        input.checked = true;
        input.value = channel.id;
        label.append(input, makeSwatch(channel), document.createTextNode(channel.name));
        channelControls.append(label);
        return input;
    });

    let plot;
    let cursorIndex = -1;
    let cursorElements;

    waveform.tabIndex = 0;
    waveform.setAttribute("role", "group");
    waveform.setAttribute(
        "aria-label",
        "Waveform chart. Use the left and right arrow keys to inspect samples, or Home and End to jump to the window boundaries."
    );

    function svgNode(tag, attributes = {}, value) {
        const node = document.createElementNS(svgNamespace, tag);
        for (const [name, attribute] of Object.entries(attributes)) {
            node.setAttribute(name, attribute);
        }
        if (value !== undefined) node.textContent = value;
        return node;
    }

    function activeTrial() {
        return data.trials.find(trial => String(trial.id) === trialSelect.value);
    }

    function closestIndex(time, value, first, last) {
        let left = first;
        let right = last;
        while (left < right) {
            const mid = Math.floor((left + right) / 2);
            if (time[mid] < value) left = mid + 1;
            else right = mid;
        }
        return left > first && value - time[left - 1] <= time[left] - value ? left - 1 : left;
    }

    function currentSelection() {
        const trial = activeTrial();
        const mode = document.querySelector('input[name="mode"]:checked').value;
        const windowMode = document.querySelector('input[name="window"]:checked').value;
        const channels = data.channels.filter((_, i) => channelInputs[i].checked);
        let first = 0;
        let last = trial.time.length - 1;
        if (windowMode === "focus") {
            const epsilon = 1e-8;
            first = closestIndex(trial.time, trial.focus[0], first, last);
            last = closestIndex(trial.time, trial.focus[1], first, last);
            if (trial.time[first] < trial.focus[0] - epsilon && first < last) first++;
            if (trial.time[last] > trial.focus[1] + epsilon && last > first) last--;
        }
        return { trial, mode, windowMode, channels, first, last };
    }

    function niceStep(range, intervals) {
        const rough = range / intervals;
        const magnitude = 10 ** Math.floor(Math.log10(rough));
        const fraction = rough / magnitude;
        const step = [1, 2, 2.5, 5, 10].find(value => value >= fraction);
        return step * magnitude;
    }

    function axisValue(value) {
        return Number(value.toFixed(3)).toString().replace("-", "−");
    }

    function render() {
        const selection = currentSelection();
        const { trial, mode, windowMode, channels, first, last } = selection;
        legend.replaceChildren(...channels.map(channel => {
            const item = document.createElement("li");
            item.append(makeSwatch(channel), document.createTextNode(channel.name));
            return item;
        }));
        legend.hidden = channels.length === 0;
        const time = trial.time;
        const start = time[first];
        const end = time[last];
        const width = Math.max(240, waveform.clientWidth || 640);
        const height = width < 480 ? 265 : 325;
        const bounds = { left: 47, right: width - 14, top: 20, bottom: height - 42 };
        const x = value => bounds.left + (value - start) / (end - start || 1) * (bounds.right - bounds.left);

        let minimum = 0;
        let maximum = 0;
        const scaleModes = sharedScale.checked ? ["raw", "filtered"] : [mode];
        for (const channel of channels) {
            for (const scaleMode of scaleModes) {
                const samples = trial[scaleMode][channel.id];
                for (let i = first; i <= last; i++) {
                    minimum = Math.min(minimum, samples[i]);
                    maximum = Math.max(maximum, samples[i]);
                }
            }
        }
        const range = maximum - minimum || 2;
        const yStep = niceStep(range, 5);
        const yLow = Math.floor((minimum - range * 0.06) / yStep) * yStep;
        const yHigh = Math.ceil((maximum + range * 0.06) / yStep) * yStep;
        const y = value => bounds.bottom - (value - yLow) / (yHigh - yLow) * (bounds.bottom - bounds.top);
        const svg = svgNode("svg", {
            class: "waveform-plot",
            width: "100%",
            viewBox: `0 0 ${width} ${height}`,
            role: "img",
            "aria-label": `Expert ${trial.id} ${mode === "raw" ? "raw" : "filtered"} wavelength shift from ${start.toFixed(2)} to ${end.toFixed(2)} seconds`
        });

        if (windowMode === "full") {
            const focusLeft = x(Math.max(start, trial.focus[0]));
            const focusRight = x(Math.min(end, trial.focus[1]));
            svg.append(svgNode("rect", {
                class: "waveform-focus-band",
                x: focusLeft,
                y: bounds.top,
                width: Math.max(0, focusRight - focusLeft),
                height: bounds.bottom - bounds.top,
                fill: "#edf5f3"
            }));
        }

        for (let i = 0; i <= Math.round((yHigh - yLow) / yStep); i++) {
            const value = yLow + i * yStep;
            const zero = Math.abs(value) < yStep / 1000;
            svg.append(
                svgNode("line", {
                    class: zero ? "waveform-grid waveform-zero" : "waveform-grid",
                    x1: bounds.left,
                    x2: bounds.right,
                    y1: y(value),
                    y2: y(value),
                    stroke: zero ? "#a4afaf" : "#e2e8e8"
                }),
                svgNode("text", {
                    class: "waveform-axis",
                    x: bounds.left - 5,
                    y: y(value) + 4,
                    "text-anchor": "end",
                    fill: "#556362",
                    "font-size": 11
                }, axisValue(zero ? 0 : value))
            );
        }

        if (end > start) {
            const step = niceStep(end - start, width < 480 ? 3 : 6);
            for (let tick = Math.ceil((start - 1e-8) / step); tick * step <= end + 1e-8; tick++) {
                const value = tick * step;
                const position = x(Math.max(start, Math.min(end, value)));
                svg.append(
                    svgNode("line", {
                        class: "waveform-grid",
                        x1: position,
                        x2: position,
                        y1: bounds.top,
                        y2: bounds.bottom,
                        stroke: "#e2e8e8"
                    }),
                    svgNode("text", {
                        class: "waveform-axis",
                        x: position,
                        y: bounds.bottom + 16,
                        "text-anchor": position > width - 28 ? "end" : "middle",
                        fill: "#556362",
                        "font-size": 11
                    }, axisValue(value))
                );
            }
        }

        svg.append(
            svgNode("text", {
                class: "waveform-y-label",
                x: bounds.left,
                y: 13,
                fill: "#364746",
                "font-size": 12
            }, "Wavelength shift (pm)"),
            svgNode("text", {
                class: "waveform-x-label",
                x: (bounds.left + bounds.right) / 2,
                y: height - 6,
                "text-anchor": "middle",
                fill: "#364746",
                "font-size": 12
            }, "Time (s)")
        );

        // Draw packaged channels first so the bare-fiber trace remains visible at overlaps.
        for (const channel of [...channels].reverse()) {
            const values = trial[mode][channel.id];
            const path = [];
            for (let i = first; i <= last; i++) {
                path.push(`${i === first ? "M" : "L"}${x(time[i]).toFixed(2)},${y(values[i]).toFixed(2)}`);
            }
            svg.append(svgNode("path", {
                class: "waveform-trace",
                d: path.join(""),
                fill: "none",
                stroke: channel.color,
                "stroke-width": 1.65,
                "stroke-dasharray": dashPatterns[channel.id] || "",
                "stroke-linejoin": "round",
                "stroke-linecap": "round"
            }));
        }

        cursorElements = {
            line: svgNode("line", {
                class: "waveform-cursor",
                y1: bounds.top,
                y2: bounds.bottom,
                stroke: "#586361",
                "stroke-dasharray": "3 3",
                "pointer-events": "none"
            }),
            markers: channels.map(channel => svgNode("circle", {
                class: "waveform-marker",
                r: 3.6,
                fill: channel.color,
                stroke: "white",
                "stroke-width": 1.4,
                "pointer-events": "none"
            }))
        };
        svg.append(cursorElements.line, ...cursorElements.markers);
        waveform.replaceChildren(svg);

        plot = { ...selection, svg, width, height, bounds, x, y };
        download.disabled = channels.length === 0;
        if (windowMode === "focus") {
            windowNote.textContent = `Transient view · ${start.toFixed(2)}–${end.toFixed(2)} s`;
        } else {
            windowNote.textContent = `Full recording · ${end.toFixed(2)} s. The shaded band marks the transient view.`;
        }
        const initial = closestIndex(time, trial.focusCenter ?? (start + end) / 2, first, last);
        showSample(cursorIndex < first || cursorIndex > last ? initial : cursorIndex);
    }

    function showSample(index) {
        cursorIndex = index;
        const { trial, mode, channels, x, y } = plot;
        const time = trial.time[index];
        const position = x(time);
        cursorElements.line.setAttribute("x1", position);
        cursorElements.line.setAttribute("x2", position);
        cursorElements.line.setAttribute("visibility", channels.length ? "visible" : "hidden");
        if (!channels.length) {
            readout.textContent = "Select at least one sensor to inspect readings or export samples.";
            return;
        }
        const timeLabel = document.createElement("span");
        timeLabel.className = "readout-time";
        timeLabel.textContent = `${time.toFixed(2)} s`;
        const values = channels.map((channel, i) => {
            const sample = trial[mode][channel.id][index];
            const marker = cursorElements.markers[i];
            marker.setAttribute("cx", position);
            marker.setAttribute("cy", y(sample));
            const label = document.createElement("span");
            label.className = "readout-value";
            label.style.setProperty("--channel-color", channel.color);
            label.textContent = `${channel.name} ${sample.toFixed(1).replace("-", "−")} pm`;
            return label;
        });
        readout.replaceChildren(timeLabel, ...values);
    }

    function inspectPointer(event) {
        if (!plot || !plot.channels.length) return;
        const rect = plot.svg.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const { height, width, bounds, first, last, trial } = plot;
        const pixel = (event.clientX - rect.left) * width / rect.width;
        const vertical = (event.clientY - rect.top) * height / rect.height;
        if (pixel < bounds.left || pixel > bounds.right || vertical < bounds.top || vertical > bounds.bottom) return;
        const position = (pixel - bounds.left) / (bounds.right - bounds.left);
        const seconds = trial.time[first] + position * (trial.time[last] - trial.time[first]);
        const index = closestIndex(trial.time, seconds, first, last);
        if (index !== cursorIndex) showSample(index);
    }

    function renderVotes() {
        const trial = activeTrial();
        const rows = data.channels.map(channel => {
            const row = document.createElement("tr");
            const heading = document.createElement("th");
            heading.scope = "row";
            heading.textContent = channel.name;
            row.append(heading);
            const votes = trial.votes[channel.id];
            for (const yes of votes) {
                const cell = document.createElement("td");
                const indicator = document.createElement("span");
                indicator.className = `vote-indicator ${yes ? "vote-yes" : "vote-no"}`;
                indicator.textContent = yes ? "Yes" : "No";
                cell.append(indicator);
                row.append(cell);
            }
            const decision = document.createElement("td");
            const badge = document.createElement("span");
            const impact = votes.filter(Boolean).length >= 2;
            badge.className = `vote-decision ${impact ? "vote-impact" : "vote-no-impact"}`;
            badge.textContent = impact ? "Flagged" : "Not flagged";
            decision.append(badge);
            row.append(decision);
            return row;
        });
        votesBody.replaceChildren(...rows);
    }

    trialSelect.addEventListener("change", () => {
        cursorIndex = -1;
        render();
        renderVotes();
    });
    for (const control of document.querySelectorAll('input[name="mode"], input[name="window"]')) {
        control.addEventListener("change", () => {
            if (control.name === "window") cursorIndex = -1;
            render();
        });
    }
    for (const input of channelInputs) input.addEventListener("change", render);
    sharedScale.addEventListener("change", render);

    waveform.addEventListener("pointermove", event => {
        if (event.pointerType === "mouse") inspectPointer(event);
    });
    waveform.addEventListener("pointerdown", inspectPointer);
    waveform.addEventListener("keydown", event => {
        if (!plot || !plot.channels.length) return;
        const { first, last } = plot;
        const step = event.shiftKey ? 10 : 1;
        const keys = { ArrowLeft: cursorIndex - step, ArrowRight: cursorIndex + step, Home: first, End: last };
        if (!Object.hasOwn(keys, event.key)) return;
        event.preventDefault();
        showSample(Math.max(first, Math.min(last, keys[event.key])));
    });

    download.addEventListener("click", () => {
        const { trial, mode, windowMode, channels, first, last } = currentSelection();
        if (!channels.length) return;
        const lines = [["time_s", ...channels.map(channel => `${channel.id}_pm`)].join(",")];
        const values = channels.map(channel => trial[mode][channel.id]);
        for (let index = first; index <= last; index++) {
            lines.push([trial.time[index], ...values.map(samples => samples[index])].join(","));
        }
        const url = URL.createObjectURL(new Blob([lines.join("\r\n"), "\r\n"], { type: "text/csv;charset=utf-8" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = `fbg-expert-${trial.id}-${mode}-${windowMode}.csv`;
        document.body.append(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    render();
    renderVotes();
    if (typeof ResizeObserver === "function") {
        const observer = new ResizeObserver(() => {
            const width = waveform.clientWidth;
            if (width && Math.max(240, width) !== plot.width) render();
        });
        observer.observe(waveform);
    } else {
        window.addEventListener("resize", render);
    }
})();
