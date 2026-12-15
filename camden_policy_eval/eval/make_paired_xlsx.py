"""Editable paired dot plots as native Excel charts, from results_by_episode.csv.

    uv run --no-project --with xlsxwriter python make_paired_xlsx.py
"""
import csv
import math
from pathlib import Path
import xlsxwriter

RESULTS = Path(__file__).resolve().parent.parent / "results"
MW_PER_MWH = 3600 / 800  # 800 s episodes
MODELS = {"Constant": "cases", "Linear interpolation": "seeds", "Gaussian gust": "seeds", "Sinusoidal": "seeds"}
LEFT, RIGHT = "Yaw tracker (baseline)", "Camden policy"
SPEED_COLOR = {6: "#86b6ef", 7: "#5598e7", 8: "#2a78d6", 9: "#1c5cab", 10: "#0d366b"}
WIND_COLOR = {"Constant": "#257de0", "Linear interpolation": "#f47230", "Gaussian gust": "#00b894", "Sinusoidal": "#6a4ce2"}

with open(RESULTS / "results_by_episode.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
book = xlsxwriter.Workbook(RESULTS / "paired_dot_plots.xlsx")
book.formats[0].set_font_name("Arial"); book.formats[0].set_font_size(10)
F = lambda **k: book.add_format({"font_name": "Arial", "font_size": 10, **k})
head, text, note = F(bold=True, bottom=1, text_wrap=True, valign="top"), F(), F(font_color="#666666")
num, pct = F(num_format="0.00", font_color="#0000FF"), F(num_format="+0.0%;-0.0%;0.0%")
bnum, bpct, bold, big = F(num_format="0.00", bold=True), F(num_format="+0.0%;-0.0%;0.0%", bold=True), F(bold=True), F(bold=True, font_size=14)
summary = book.add_worksheet("Summary")


def paired(title, ylabel, fmt, size=(620, 620), low=None):
    c = book.add_chart({"type": "line"})
    c.set_title({"name": title, "overlay": False, "name_font": {"name": "Arial", "size": 13, "bold": True}})
    c.set_x_axis({"num_font": {"name": "Arial", "size": 12, "bold": True}, "line": {"color": "#b5b5b5"},
                  "major_tick_mark": "none", "label_position": "low"})
    c.set_y_axis({"name": ylabel, "num_format": fmt, "name_font": {"name": "Arial", "size": 11, "bold": False},
                  "num_font": {"name": "Arial", "size": 10}, "major_gridlines": {"visible": True, "line": {"color": "#e9e9e9"}},
                  "line": {"none": True}, "min": low})
    c.set_size({"width": size[0], "height": size[1]})
    return c


def line(chart, sheet, row, col, color, width=1.0, size=5, transparency=0, name=None, label=None, header=3):
    s = {"name": name or [sheet, row, 0], "categories": [sheet, header, col, header, col + 1],
         "values": [sheet, row, col, row, col + 1],
         "line": {"color": color, "width": width, "transparency": transparency},
         "marker": {"type": "circle", "size": size, "fill": {"color": color, "transparency": transparency},
                    "border": {"color": "#ffffff", "width": .5}}}
    if label:
        s["data_labels"] = label
    chart.add_series(s)


stats = {}
for model, unit in MODELS.items():
    data = [r for r in rows if r["Wind model"] == model]
    constant = model == "Constant"
    if constant:
        data.sort(key=lambda r: (float(r["Mean wind speed (m/s)"]), float(r["Mean wind direction (deg)"])))
    ws = book.add_worksheet(model)
    ws.hide_gridlines(2)
    ws.set_column(0, 0, 24); ws.set_column(1, 3, 14)
    values = [(float(r["Tracker 3 deg/s energy (MWh)"]) * MW_PER_MWH, float(r["Policy energy (MWh)"]) * MW_PER_MWH) for r in data]
    n, first = len(data), 5
    last = first + n - 1
    gains = [p / t - 1 for t, p in values]
    mt, mp, mg = (sum(x) / n for x in (*zip(*values), gains))
    stats[model] = (mt, mp, mg)
    title = f"{model} wind: {n} {unit}, mean gain {mg:+.1%}"
    ws.write_formula(0, 0, f'="{model} wind: "&COUNT(B{first+1}:B{last+1})&" {unit}, mean gain "&TEXT(D5,"+0.0%;-0.0%")', big, title)
    ws.write(1, 0, "Mean farm power over each 800 s episode (MW). Edit the blue numbers and the chart follows.", note)
    ws.write_row(3, 0, ["Wind case" if constant else "Seed", LEFT, RIGHT, "Policy gain"], head)
    ws.write(4, 0, "Mean", bold)
    for c, v in ((1, mt), (2, mp)):
        L = "ABCD"[c]
        ws.write_formula(4, c, f"=AVERAGE({L}{first+1}:{L}{last+1})", bnum, v)
    ws.write_formula(4, 3, f"=AVERAGE(D{first+1}:D{last+1})", bpct, mg)
    chart = paired(f"='{model}'!$A$1", "Mean farm power (MW)", "0",
                   low=0 if constant else math.floor(min(map(min, values))))
    hidden, seen = [], set()
    for k, (r, (t, p), g) in enumerate(zip(data, values, gains)):
        row = first + k
        v = round(float(r["Mean wind speed (m/s)"]))
        ws.write(row, 0, f"{v} m/s from {float(r['Mean wind direction (deg)']):g}°" if constant else f"Seed {int(r['Case'][4:])}", text)
        ws.write_row(row, 1, (round(t, 4), round(p, 4)), num)
        ws.write_formula(row, 3, f"=C{row+1}/B{row+1}-1", pct, g)
        if constant:
            line(chart, model, row, 1, SPEED_COLOR[v], name=None if v in seen else f"{v} m/s (one line per direction)")
            if v in seen:
                hidden.append(k)
            seen.add(v)
        else:
            line(chart, model, row, 1, "#257de0", transparency=45, name=None if k else "Each seed")
            if k:
                hidden.append(k)
    # Two overlaid copies of the mean, so its labels can sit outside on both sides.
    for side, custom in (("right", [{"delete": True}, {}]), ("left", [{}, {"delete": True}])):
        line(chart, model, 4, 1, "#191919", 3.5, 10, name="Mean",
             label={"value": True, "num_format": "0.0", "position": side, "custom": custom,
                    "font": {"name": "Arial", "size": 12, "bold": True}})
    hidden.append(n + 1)
    chart.set_legend({"position": "bottom", "delete_series": hidden, "font": {"name": "Arial", "size": 10}})
    ws.insert_chart(3, 5, chart, {"description": title})
    ws.freeze_panes(5, 0)

summary.hide_gridlines(2)
summary.set_column(0, 0, 24); summary.set_column(1, 6, 14)
summary.write(0, 0, "Camden's policy vs the yaw tracker, by wind type", big)
summary.write(1, 0, "Averages link to the other tabs. Tracker: follows local wind at up to 3°/s. Gain is the mean of the per-episode gains.", note)
summary.write_row(3, 0, ["Wind type", LEFT, RIGHT, "", LEFT, RIGHT], head)
summary.write(2, 1, "Mean farm power (MW)", bold); summary.write(2, 4, "Gain relative to the baseline", bold)
power = paired("Mean farm power by wind type", "Mean farm power (MW)", "0.0", (560, 560), low=5)
gain = paired("Mean policy gain by wind type", "Gain over the yaw tracker", "0%", (560, 560))
for k, model in enumerate(MODELS):
    row, (mt, mp, mg) = 4 + k, stats[model]
    summary.write(row, 0, model, text)
    summary.write_formula(row, 1, f"='{model}'!B5", F(num_format="0.00", font_color="#008000"), mt)
    summary.write_formula(row, 2, f"='{model}'!C5", F(num_format="0.00", font_color="#008000"), mp)
    summary.write(row, 4, 0, F(num_format="0.0%", font_color="#0000FF"))
    summary.write_formula(row, 5, f"='{model}'!D5", F(num_format="+0.0%;-0.0%;0.0%", font_color="#008000"), mg)
    font = {"name": "Arial", "size": 10}
    line(power, "Summary", row, 1, WIND_COLOR[model], 2.5, 9,
         label={"value": True, "num_format": "0.0", "position": "right", "font": font, "custom": [{"delete": True}, {}]})
    line(gain, "Summary", row, 4, WIND_COLOR[model], 2.5, 9,
         label={"value": True, "num_format": "+0.0%", "position": "right", "font": font, "custom": [{"delete": True}, {}]})
for c in (power, gain):
    c.set_legend({"position": "bottom", "font": {"name": "Arial", "size": 10}})
summary.insert_chart(10, 0, gain); summary.insert_chart(10, 6, power)
book.close()
print({m: [round(x, 4) for x in s] for m, s in stats.items()})
