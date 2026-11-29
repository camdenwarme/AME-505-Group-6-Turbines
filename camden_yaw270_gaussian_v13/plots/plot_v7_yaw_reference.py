"""Draw the optimized rotor orientations to scale and compare OFF episode gains."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
reference = json.loads((ROOT / "plots/six_turbines_130m_500x250/result.json").read_text())
validation = json.loads((ROOT / "rl_runs/sweeps/v6_v7_40update_validation.json").read_text())
seeking = json.loads((ROOT / "rl_runs/sweeps/local_130m_500x250_shared1_v1/"
                      "movie_shared1_wind-e000000-0048e4d0ca45944c/comparison.json").read_text())

layout = np.asarray(reference["layout_m"], dtype=float)
headings = np.asarray(reference["heading_deg"], dtype=float)
offsets = np.asarray(reference["yaw_offset_deg"], dtype=float)
diameter = float(reference["diameter_m"])
baseline_mwh = float(seeking["baseline_mwh"])
v7_mwh = next(float(row["energy_mwh"]) for row in validation["v7_recurrent"]
              if row["update"] == 40)
names = ["Wind-seeking\nbaseline", "V7 recurrent\n40 updates", "Fixed optimal\nyaws in OFF"]
gains = [0.0, 100 * (v7_mwh / baseline_mwh - 1),
         100 * (reference["off_optimized_mwh"] / baseline_mwh - 1)]

fig, (ax, ax_gain) = plt.subplots(1, 2, figsize=(13.5, 6.0), dpi=170,
                                  gridspec_kw={"width_ratios": [2.15, 1]})
colors = ["#2e76a7", "#2e76a7", "#40977b", "#40977b", "#b1854d", "#b1854d"]
for i, ((x, y), heading, offset, color) in enumerate(zip(layout, headings, offsets, colors)):
    radians = np.deg2rad(heading)
    face = np.array([np.sin(radians), np.cos(radians)])
    rotor = np.array([-np.cos(radians), np.sin(radians)])
    end_a, end_b = np.array([x, y]) - rotor * diameter/2, np.array([x, y]) + rotor * diameter/2
    ax.plot([end_a[0], end_b[0]], [end_a[1], end_b[1]], color=color,
            linewidth=5, solid_capstyle="round", zorder=3)
    ax.scatter(x, y, s=42, c="#202b35", edgecolors="white", linewidths=0.8, zorder=4)
    ax.annotate("", xy=(x + 83*face[0], y + 83*face[1]), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.7, mutation_scale=12))
    label_y = y + (100 if y > 0 else -100)
    ax.text(x, label_y, f"T{i+1}: {heading:.1f}°\n({offset:+.1f}° yaw)",
            ha="center", va="center", fontsize=9, color="#202b35")

ax.annotate("", xy=(165, 280), xytext=(-85, 280),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#555555"))
ax.text(40, 291, "Wind 8 m/s", ha="center", va="bottom", fontsize=9, color="#555555")
ax.plot([750, 1000], [-285, -285], color="#333333", lw=2)
ax.plot([750, 750], [-293, -277], color="#333333", lw=1.5)
ax.plot([1000, 1000], [-293, -277], color="#333333", lw=1.5)
ax.text(875, -300, "250 m", ha="center", va="top", fontsize=9)
ax.set_xlim(-215, 1180)
ax.set_ylim(-335, 330)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Downwind position x (m)")
ax.set_ylabel("Crosswind position y (m)")
ax.set_title("Optimal rotor headings, to scale", loc="left", fontweight="bold")
ax.grid(alpha=0.16)

bars = ax_gain.bar(range(3), gains, color=["#7c9caf", "#2e76a7", "#d18d3b"], width=0.68)
ax_gain.set_xticks(range(3), names)
ax_gain.set_ylim(0, max(gains) * 1.23)
ax_gain.set_ylabel("Energy gain over wind-seeking baseline (%)")
ax_gain.set_title("800 s OFF/FLORIDyn episode", loc="left", fontweight="bold")
ax_gain.grid(axis="y", alpha=0.2)
ax_gain.set_axisbelow(True)
for bar, gain in zip(bars, gains):
    ax_gain.text(bar.get_x() + bar.get_width()/2, gain + 1.1,
                 f"{gain:+.2f}%", ha="center", fontsize=10, fontweight="bold")

fig.suptitle("Six turbines · 130 m rotor diameter · 500 m × 250 m spacing",
             fontsize=13, fontweight="bold")
fig.text(0.5, 0.02,
         "Headings are optimized for steady 8 m/s wind from 270°. "
         "Energy gains use six-turbine 200 × 4 s OFF episodes under that same wind.",
         ha="center", fontsize=8.5, color="#555555")
fig.tight_layout(rect=[0, 0.055, 1, 0.94])
output = ROOT / "plots/v7_steady_state_yaw_energy_comparison.png"
fig.savefig(output)
print(output)
