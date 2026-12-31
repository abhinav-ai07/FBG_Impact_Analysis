(() => {
    "use strict";

    const data = window.FBG_DEMO_DATA;
    const comparison = document.getElementById("comparison");

    function openLinkedTable() {
        const id = window.location.hash.slice(1);
        if (id === "wavelets" || id === "findings") {
            document.getElementById(id).open = true;
        }
    }

    openLinkedTable();
    window.addEventListener("hashchange", openLinkedTable);
    if (!comparison || !Array.isArray(data?.channels)) return;

    const select = comparison.querySelector("select[data-metric]");
    const chart = comparison.querySelector("#comparison-chart");
    const note = comparison.querySelector("#comparison-note");
    if (!select || !chart || !note) return;

    const scoreFormat = new Intl.NumberFormat("en", {
        minimumFractionDigits: 3,
        maximumFractionDigits: 3
    });
    const energyFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });
    const percentFormat = new Intl.NumberFormat("en", {
        style: "percent",
        minimumFractionDigits: 1,
        maximumFractionDigits: 1
    });

    const groups = [
        {
            name: "Wavelets",
            source: data.waveletSummary ?? {},
            metrics: [
                {
                    id: "detailEnergy",
                    name: "Detail energy",
                    unit: "pm²",
                    explanation: "Measures the strength of faster changes in the signal. One recording contributed about 73% of the bare fiber’s summed detail energy."
                },
                {
                    id: "detailShare",
                    name: "Detail share",
                    max: 1,
                    percent: true,
                    explanation: "Averages the fraction of energy in the detail bands for each case. Fine-scale variation can also include noise."
                },
                {
                    id: "totalEnergy",
                    name: "Wavelet energy",
                    unit: "pm²",
                    explanation: "Adds approximation and detail energy. The calculation measures squared wavelength coefficients."
                },
                {
                    id: "approximationEnergy",
                    name: "Approximation energy",
                    unit: "pm²",
                    explanation: "Measures the energy in the smoothest part of the wavelet decomposition."
                },
                {
                    id: "entropy",
                    name: "Wavelet entropy",
                    unit: "bits",
                    max: 2.5,
                    explanation: "Describes how evenly energy is spread across the wavelet bands."
                }
            ]
        },
        {
            name: "Engineering indices",
            source: Object.fromEntries((data.indices ?? []).map(row => [row.channel, row])),
            metrics: [
                {
                    id: "dsti",
                    name: "Dynamic Strain Transfer Index (DSTI)",
                    max: 1,
                    explanation: "Favors a larger peak shift, a shorter rise time, and greater time-domain signal energy."
                },
                {
                    id: "pei",
                    name: "Packaging Efficiency Index (PEI)",
                    max: 1,
                    explanation: "Favors a larger peak shift, faster recovery, and a stronger signal relative to baseline noise."
                },
                {
                    id: "sii",
                    name: "Signal Integrity Index (SII)",
                    max: 1,
                    explanation: "Favors lower baseline noise, less residual shift relative to the peak, and a lower ratio of detail to approximation energy."
                },
                {
                    id: "dri",
                    name: "Dynamic Response Index (DRI)",
                    max: 1,
                    explanation: "Favors a faster rise, faster recovery, and a narrower peak."
                }
            ]
        }
    ];
    const metrics = new Map();

    function element(tag, className, label) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (label !== undefined) node.textContent = label;
        return node;
    }

    function axisMaximum(maximum) {
        if (maximum <= 0) return 1;
        const magnitude = 10 ** Math.floor(Math.log10(maximum));
        const step = [1, 2, 5, 10].find(value => maximum <= value * magnitude);
        return step * magnitude;
    }

    function formatValue(value, metric) {
        if (metric.percent) return percentFormat.format(value);
        const formatter = metric.unit === "pm²" ? energyFormat : scoreFormat;
        const unit = metric.unit ? ` ${metric.unit}` : "";
        return `${formatter.format(value)}${unit}`;
    }

    function formatScale(maximum, metric) {
        if (metric.percent) return `Bar scale 0–${Math.round(maximum * 100)}%`;
        const unit = metric.unit ? ` ${metric.unit}` : "";
        return `Bar scale 0–${energyFormat.format(maximum)}${unit}`;
    }

    function metricRows(group, metric) {
        return data.channels.map(channel => {
            const row = group.source[channel.id];
            return { channel, value: row?.[metric.id], count: row?.count };
        });
    }

    function available(value) {
        return Number.isFinite(value) && value >= 0;
    }

    function render() {
        const metric = metrics.get(select.value);
        const list = element("ul", "comparison-bars");
        list.setAttribute("aria-label", `Mean ${metric.name} by sensor`);
        list.setAttribute("role", "list");

        const largestValue = Math.max(0, ...metric.rows.filter(row => available(row.value)).map(row => row.value));
        const maximum = metric.max && largestValue <= metric.max
            ? metric.max
            : axisMaximum(largestValue);

        for (const { channel, value, count } of metric.rows) {
            const row = element("li", "comparison-bar");
            const label = element("div", "comparison-bar-label");
            label.append(element("span", "comparison-bar-name", channel.name));
            if (Number.isInteger(count) && count >= 0) {
                label.append(element("span", "comparison-bar-count", `${count} flagged`));
            }

            if (available(value)) {
                const track = element("div", "comparison-track");
                const fill = element("span", "comparison-fill");
                track.setAttribute("aria-hidden", "true");
                row.style.setProperty("--sensor-color", channel.color);
                fill.style.setProperty("--bar-width", `${value / maximum * 100}%`);
                track.append(fill);
                label.append(element("strong", "comparison-bar-value", formatValue(value, metric)));
                row.append(label, track);
            } else {
                label.append(element("strong", "comparison-bar-value", "No data"));
                row.append(label);
            }
            list.append(row);
        }

        const scale = element("p", "comparison-scale", formatScale(maximum, metric));
        chart.replaceChildren(list, scale);
        const scope = metric.group === "Engineering indices"
            ? "Means use flagged cases and scores are normalized within this dataset."
            : "Means use flagged cases.";
        note.textContent = `${metric.explanation} ${scope}`;
    }

    const options = document.createDocumentFragment();
    for (const group of groups) {
        const optionGroup = element("optgroup");
        optionGroup.label = group.name;
        for (const definition of group.metrics) {
            const rows = metricRows(group, definition);
            if (!rows.some(row => available(row.value))) continue;
            metrics.set(definition.id, { ...definition, rows, group: group.name });
            const option = element("option", "", definition.name);
            option.value = definition.id;
            optionGroup.append(option);
        }
        if (optionGroup.children.length) options.append(optionGroup);
    }

    if (!metrics.size) return;
    select.replaceChildren(options);
    select.value = metrics.has("detailEnergy") ? "detailEnergy" : metrics.keys().next().value;
    if (!select.labels.length && !select.hasAttribute("aria-labelledby") && !select.hasAttribute("aria-label")) {
        select.setAttribute("aria-label", "Comparison metric");
    }
    if (!note.hasAttribute("role") && !note.hasAttribute("aria-live")) {
        note.setAttribute("role", "status");
    }
    select.addEventListener("change", render);
    render();
    comparison.hidden = false;
    const compareLink = document.querySelector('nav a[href="#comparison"]');
    if (compareLink) compareLink.hidden = false;
})();
