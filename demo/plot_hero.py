"""Regenerate the Expert 12 preview plot from the bundled demo data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ASSETS = Path(__file__).resolve().parent / "assets"
payload = (ASSETS / "demo-data.js").read_text(encoding="utf-8")
data = json.loads(payload.split("=", 1)[1].strip().removesuffix(";"))
trial = next(recording for recording in data["trials"] if recording["id"] == 12)
palette = {
    "FBG2": ("#86e6bc", "-", 1.9),
    "FBG1": ("#f1b38e", "--", 1.15),
    "FBG3": ("#a5c9fa", ":", 1.35),
}

fig = plt.figure(figsize=(5.7, 2.56), facecolor="#112e29")
axes = fig.add_axes([0.105, 0.19, 0.85, 0.75], facecolor="#112e29")
axes.set_axisbelow(True)
axes.grid(True, color="#34564c", linewidth=0.55)
axes.axhline(0, linewidth=0.85, color="#709d8d")
axes.axvspan(2.88, 3.29, color="#82dfba", alpha=0.08)
axes.set(xlim=(1.5, 5.5), ylim=(-26, 86))
axes.xaxis.set_major_locator(MultipleLocator(1, offset=0.5))
axes.yaxis.set_major_locator(MultipleLocator(25))
axes.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f} s"))
for spine in axes.spines.values():
    spine.set_visible(False)
axes.tick_params(axis="both", colors="#aacdc0", length=0, labelsize=8, pad=6)
axes.text(-0.031, 0.96, "pm", color="#aacdc0", fontsize=8, transform=axes.transAxes, ha="right")
for sensor in ("FBG3", "FBG1", "FBG2"):
    color, linestyle, width = palette[sensor]
    axes.plot(trial["time"], trial["raw"][sensor], color=color, ls=linestyle, lw=width)
fig.savefig(ASSETS / "hero-signal.png", dpi=200)
plt.close(fig)
