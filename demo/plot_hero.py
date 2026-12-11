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
background = "#101e3b"
label_color = "#c4d2ec"
palette = {
    "FBG2": ("#6becae", "-", 1.9),
    "FBG1": ("#ffac65", "--", 1.15),
    "FBG3": ("#89b3ff", ":", 1.35),
}

fig = plt.figure(figsize=(5.7, 2.56), facecolor=background)
axes = fig.add_axes([0.105, 0.19, 0.85, 0.75], facecolor=background)
axes.set_axisbelow(True)
axes.grid(True, color="#2b4064", linewidth=0.55)
axes.axhline(0, linewidth=0.85, color="#6d86b0")
axes.axvspan(2.88, 3.29, color="#89b3ff", alpha=0.11)
axes.set(xlim=(1.5, 5.5), ylim=(-26, 86))
axes.xaxis.set_major_locator(MultipleLocator(1, offset=0.5))
axes.yaxis.set_major_locator(MultipleLocator(25))
axes.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f} s"))
for spine in axes.spines.values():
    spine.set_visible(False)
axes.tick_params(axis="both", colors=label_color, length=0, labelsize=8, pad=6)
axes.text(-0.031, 0.96, "pm", color=label_color, fontsize=8, transform=axes.transAxes, ha="right")
for sensor in ("FBG3", "FBG1", "FBG2"):
    color, linestyle, width = palette[sensor]
    axes.plot(trial["time"], trial["raw"][sensor], color=color, ls=linestyle, lw=width)
fig.savefig(ASSETS / "hero-signal.png", dpi=200)
plt.close(fig)
