"""Figures 1-9 as native, editable Excel charts (one tab per figure).

    uv run --no-project --with xlsxwriter --with pandas --with matplotlib --with pyyaml python make_figures_xlsx.py
"""
import numpy as np, pandas as pd, xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell as cell
import make_report as mr, wind_models as wm

COLOR, NAME, MODELS = mr.COLOR, mr.NAME, mr.MODELS
SHAPE = {"policy": "circle", "tracker": "square", "tracker_fast": "diamond"}
WIND = {"linear": ("#ee7fac", "circle"), "gust": ("#008a17", "square"), "sine": ("#6a4ce2", "diamond")}
GREY = "#666666"
df = mr.load()
book = xlsxwriter.Workbook(mr.OUT / "figures_1_to_9.xlsx")
book.formats[0].set_font_name("Arial"); book.formats[0].set_font_size(10)
F = lambda **k: book.add_format({"font_name": "Arial", "font_size": 10, **k})
BIG, HEAD, NOTE, TEXT = F(bold=True, font_size=14), F(bold=True, bottom=1, text_wrap=True, valign="top"), F(font_color=GREY), F()
NUM, PCT = F(num_format="0.000", font_color="#0000FF"), F(num_format="+0.0%;-0.0%;0.0%")
PCT_IN, HELP = F(num_format="+0.0%;-0.0%;0.0%", font_color="#0000FF"), F(num_format="0.000", font_color="#999999")
FONT = lambda size=10, **k: {"name": "Arial", "size": size, **k}


def sheet(name, title, note):
    ws = book.add_worksheet(name); ws.hide_gridlines(2)
    ws.write(0, 0, title, BIG); ws.write(1, 0, note, NOTE); ws.set_column(0, 0, 29); ws.set_column(1, 40, 12)
    return ws


def chart(title, xlabel, ylabel, size, x=None, y=None, xfmt="General", yfmt="General", subtype=None, legend=True, hide=(), left=None, ylabels=True):
    c = book.add_chart({"type": "scatter", **({"subtype": subtype} if subtype else {})})
    c.set_title({"name": title, "overlay": False, "name_font": FONT(12, bold=True)})
    grid = {"visible": True, "line": {"color": "#e9e9e9"}}
    x, y = x or {}, y or {}
    c.set_x_axis({"name": xlabel, "num_format": xfmt, "name_font": FONT(10, bold=False), "num_font": FONT(), "major_gridlines": grid,
                  "line": {"color": "#b5b5b5"}, "label_position": "low", **x})
    c.set_y_axis({"name": ylabel, "num_format": yfmt, "name_font": FONT(10, bold=False), "num_font": FONT(),
                  "major_gridlines": {"visible": ylabels, "line": {"color": "#e9e9e9"}}, "line": {"color": "#b5b5b5"},
                  "label_position": "low" if ylabels else "none", "major_tick_mark": "outside" if ylabels else "none", **y})
    c.set_size(dict(width=size[0], height=size[1]))
    c.set_legend({"position": "bottom", "font": FONT(), "delete_series": list(hide)} if legend else {"none": True})
    if left:
        top, bottom = 45 / size[1], (95 if legend else 60) / size[1]
        c.set_plotarea({"layout": {"x": left, "y": top, "width": .96 - left, "height": 1 - top - bottom}})
    return c


def nice(values, zero=False):
    lo, hi = float(np.min(values)), float(np.max(values))
    if zero:
        lo = min(lo, 0.0)
    step = next(s for s in (.01, .02, .05, .1, .2, .25, .5, 1) if (hi - lo) / s <= 7)
    lo, hi = np.floor(lo / step - (0 if zero else .15)) * step, np.ceil(hi / step + .05) * step
    return dict(min=round(lo, 6), max=round(hi, 6), major_unit=step)


def dot_plot(ws, sh, row, col, title, xlabel, labels, data, at, size, left=.2, controllers=("policy", "tracker"), legend=True, font=10, marker=8, header=True, gain="Gain over 3°/s tracker"):
    """Horizontal dot plot: label, one column per controller, gain, then grey helper columns."""
    n, k = len(labels), len(controllers)
    axis = nice(np.concatenate([data[c] for c in controllers]))
    if header:
        ws.set_row(row - 1, 42)
        ws.write_row(row - 1, col, ["Case", *(NAME[c] + " (MWh)" for c in controllers), gain,
                                    "Row position", "Label position", "Connector left", "Connector right"], HEAD)
    cp, ct = col + 1 + controllers.index("policy"), col + 1 + controllers.index("tracker")
    g, y, lx, m, p = (col + k + i for i in range(1, 6))
    for i, label in enumerate(labels):
        r = row + i
        ws.write(r, col, label, TEXT)
        for j, c in enumerate(controllers):
            ws.write(r, col + 1 + j, round(float(data[c][i]), 4), NUM)
        P, T = cell(r, cp), cell(r, ct); pv, tv = float(data["policy"][i]), float(data["tracker"][i])
        ws.write_formula(r, g, f"={P}/{T}-1", PCT, pv / tv - 1)
        ws.write(r, y, n - i, HELP); ws.write(r, lx, axis["min"], HELP)
        ws.write_formula(r, m, f"=MAX(0,{P}-{T})", HELP, max(0, pv - tv)); ws.write_formula(r, p, f"=MAX(0,{T}-{P})", HELP, max(0, tv - pv))
    last = row + n - 1
    ref = lambda c: f"='{sh}'!{cell(row, c, True, True)}:{cell(last, c, True, True)}"
    ch = chart(title, xlabel, None, size, axis, dict(min=.3, max=n + .7, major_unit=1), "0.0#", legend=legend, hide=[k], left=left, ylabels=False)
    for c in reversed(controllers):
        s = {"name": NAME[c], "categories": ref(col + 1 + controllers.index(c)), "values": ref(y),
             "marker": {"type": SHAPE[c], "size": marker, "fill": {"color": COLOR[c]}, "border": {"color": "#ffffff", "width": .5}}}
        if c == "policy":
            s["x_error_bars"] = {"type": "custom", "minus_values": ref(m), "plus_values": ref(p), "end_style": 0, "line": {"color": "#bbbbbb", "width": 1.5}}
        ch.add_series(s)
    ch.add_series({"name": "Row labels", "categories": ref(lx), "values": ref(y), "marker": {"type": "none"},
                   "data_labels": {"value": True, "position": "left", "font": FONT(font),
                                   "custom": [{"value": f"='{sh}'!{cell(row + i, col, True, True)}"} for i in range(n)]}})
    ws.insert_chart(*at, ch)
    return g, y


# 1 summary
sh = "1 Summary"
ws = sheet(sh, "Energy and gain by wind type", "Left table drives the dot plot; the per-episode table further down drives the gain chart. Grey columns only position things.")
means = df.groupby("model")[["policy", "tracker", "tracker_fast"]].mean().loc[list(MODELS)]
count = df.model.value_counts()
dot_plot(ws, sh, 4, 0, "Mean farm energy per 800 s episode", "MWh", [f"{wm.LABELS[m]} (n={count[m]})" for m in MODELS],
         {c: means[c].to_numpy() for c in means}, (10, 0), (680, 360), .27, ("policy", "tracker", "tracker_fast"), marker=11, gain="Gain in total energy")
top, rng = 35, np.random.default_rng(0)
ws.set_row(top - 1, 42)
ws.write_row(top - 1, 0, ["Episode (gain chart)", "Gain over 3°/s tracker", "Row position"], HEAD)
ws.write_row(top - 1, 4, ["Wind type", "Mean gain per episode", "Row position", "Label position"], HEAD)
ch = chart("Policy gain over the 3°/s tracker, one dot per episode", "Gain", None, (680, 360), dict(min=-.1, max=.45, major_unit=.1, crossing=-.1), dict(min=.4, max=4.6, major_unit=1),
           "0%", legend=False, left=.24, ylabels=False)
r = top
for i, m in enumerate(MODELS):
    g, start = df[df.model == m], r
    for case, v in zip(g.case, g.gain_tracker / 100):
        ws.write(r, 0, f"{wm.LABELS[m]} {case}", TEXT); ws.write(r, 1, round(v, 5), PCT_IN); ws.write(r, 2, round(4 - i + rng.uniform(-.2, .2), 3), HELP); r += 1
    ch.add_series({"name": wm.LABELS[m], "categories": [sh, start, 1, r - 1, 1], "values": [sh, start, 2, r - 1, 2],
                   "marker": {"type": "circle", "size": 5, "fill": {"color": COLOR["policy"], "transparency": 60}, "border": {"none": True}}})
    ws.write(top + i, 4, wm.LABELS[m], TEXT)
    ws.write_formula(top + i, 5, f"=AVERAGE({cell(start, 1)}:{cell(r - 1, 1)})", PCT, g.gain_tracker.mean() / 100)
    ws.write(top + i, 6, 4 - i, HELP); ws.write(top + i, 7, -.1, HELP)
ch.add_series({"name": "Mean", "categories": [sh, top, 5, top + 3, 5], "values": [sh, top, 6, top + 3, 6],
               "marker": {"type": "diamond", "size": 10, "fill": {"color": "#191919"}, "border": {"color": "#ffffff"}},
               "data_labels": {"value": True, "position": "above", "font": FONT(10, bold=True), "custom": [{"value": f"='{sh}'!$F${top + 1 + i}"} for i in range(4)]}})
ch.add_series({"name": "Row labels", "categories": [sh, top, 7, top + 3, 7], "values": [sh, top, 6, top + 3, 6], "marker": {"type": "none"},
               "data_labels": {"value": True, "position": "left", "font": FONT(), "custom": [{"value": f"='{sh}'!$E${top + 1 + i}"} for i in range(4)]}})
ws.insert_chart(10, 7, ch)

# 2 constant wind
sh = "2 Constant wind"
ws = sheet(sh, "Constant wind: farm energy by direction, one chart per wind speed", "Edit the blue numbers and the charts follow. Grey columns only position things.")
con = df[df.model == "constant"].assign(v=lambda d: d.mean_speed.round(2), d=lambda d: d.mean_dir.round(2))
row = 4
for i, v in enumerate(wm.CONSTANT_SPEEDS):
    g = con[con.v == v].sort_values("d", ascending=False)
    ws.write(row - 2 if i else 2, 0, f"{v:g} m/s", F(bold=True))
    dot_plot(ws, sh, row, 0, f"{v:g} m/s" + (" (training speed)" if v == 8 else ""), "Farm energy (MWh)", [f"{d:g}°" for d in g.d],
             {c: g[c].to_numpy() for c in ("policy", "tracker")}, (3 + 24 * (i // 3), 9 + 5 * (i % 3)), (430, 460), .16)
    row += len(g) + 3

# 3 gain map
sh = "3 Constant gain map"
ws = sheet(sh, "Constant wind: policy gain over the 3°/s yaw tracker", "Colored cells instead of a chart. Change the colors under Home > Conditional Formatting > Manage Rules.")
table = con.pivot(index="v", columns="d", values="gain_tracker").sort_index(ascending=False) / 100
ws.set_column(1, 13, 8.5)
C = dict(align="center", valign="vcenter")
ws.write(3, 0, "Wind speed / wind from", F(bold=True)); ws.write_row(3, 1, [f"{d:g}°" for d in table.columns], F(bold=True, **C))
for i, (v, vals) in enumerate(table.iterrows()):
    ws.set_row(4 + i, 32); ws.write(4 + i, 0, f"{v:g} m/s", F(bold=True, valign="vcenter"))
    ws.write_row(4 + i, 1, [round(x, 4) for x in vals], F(num_format="+0%;-0%;0%", border=1, border_color="#ffffff", **C))
ws.conditional_format(4, 1, 8, 13, {"type": "3_color_scale", "min_type": "num", "mid_type": "num", "max_type": "num", "min_value": -.45, "mid_value": 0, "max_value": .45,
                                    "min_color": "#c22f30", "mid_color": "#f0efed", "max_color": "#5598e7"})

# 4-6 dynamic winds
for num, m in enumerate(wm.DYNAMIC, 4):
    sh = f"{num} {wm.LABELS[m]}"
    g = df[df.model == m].sort_values("gain_tracker", ascending=False)
    n = len(g)
    ws = sheet(sh, f"{wm.LABELS[m]} wind: every seed, sorted by gain", "Edit the blue numbers and the charts follow. Grey columns only position things.")
    gc, yc = dot_plot(ws, sh, 4, 0, "Farm energy per episode", "MWh", [f"seed {int(c[4:])}" for c in g.case], {c: g[c].to_numpy() for c in ("policy", "tracker")},
                      (3, 9), (640, 1080), .12, font=8, marker=6)
    ws.freeze_panes(4, 1)
    ch = chart("Policy gain over the 3°/s tracker", "Gain", None, (430, 1080), dict(min=0, max=.25, major_unit=.05), dict(min=.3, max=n + .7, major_unit=1), "0%", hide=[1], left=.05, ylabels=False)
    ch.add_series({"name": "Each seed", "categories": [sh, 4, gc, 3 + n, gc], "values": [sh, 4, yc, 3 + n, yc],
                   "marker": {"type": "circle", "size": 6, "fill": {"color": COLOR["policy"]}, "border": {"color": "#ffffff", "width": .5}},
                   "x_error_bars": {"type": "percentage", "value": 100, "direction": "minus", "end_style": 0, "line": {"color": "#bbbbbb", "width": 1.25}}})
    ws.insert_chart(3, 17, ch)

# 7 per turbine
sh = "7 Per turbine"
ws = sheet(sh, "Mean energy of each turbine", "Averages over all episodes of each wind type. Edit the blue numbers and the charts follow.")
row = 4
for i, m in enumerate(MODELS):
    mean = df[df.model == m].mean(numeric_only=True)
    ws.write(row - 2 if i else 2, 0, wm.LABELS[m], F(bold=True))
    dot_plot(ws, sh, row, 0, wm.LABELS[m], "Mean turbine energy (MWh)", ["T1 front", "T2 front", "T3 middle", "T4 middle", "T5 back", "T6 back"],
             {c: np.array([mean[f"{c}_T{j}"] for j in range(1, 7)]) for c in ("policy", "tracker")}, (3 + 18 * (i // 2), 9 + 6 * (i % 2)), (500, 340), .18, marker=10)
    row += 9

# 8 gain by condition (first 150 s dropped, as in the original)
steps = mr.steps(); late = steps[steps.t >= 150]
sh = "8 Gain by condition"
ws = sheet(sh, "Where the gain comes from in dynamic wind", "Policy power over tracker power in each bin of wind direction or speed. The first 150 s of each episode are left out.")
row = 4
for j, (key, edges, label, fmt) in enumerate((("d", np.arange(255, 286, 2.5), "Wind from (°)", "0"), ("v", np.arange(6, 10.1, .5), "Wind speed (m/s)", "0.0"))):
    mid = (edges[:-1] + edges[1:]) / 2
    ws.write_row(row - 1, 0, [label + ", bin centre", *(wm.LABELS[m] for m in wm.DYNAMIC)], HEAD)
    ws.write_column(row, 0, mid, F(num_format="0.00", align="left"))
    ch = chart(f"Gain by {'wind direction' if key == 'd' else 'wind speed'}", label, "Gain over the 3°/s tracker", (560, 400),
               dict(min=edges[0], max=edges[-1], major_unit=5 if key == "d" else 1), dict(min=0, max=.25, major_unit=.05), fmt, "0%", "straight_with_markers")
    for k, m in enumerate(wm.DYNAMIC, 1):
        g = late[late.model == m]
        q = g.groupby(pd.cut(g[key], edges, include_lowest=True), observed=False)[["policy", "tracker"]].sum()
        ws.write_column(row, k, (q.policy / q.tracker - 1).round(5), PCT_IN)
        color, shape = WIND[m]
        ch.add_series({"name": [sh, row - 1, k], "categories": [sh, row, 0, row + len(mid) - 1, 0], "values": [sh, row, k, row + len(mid) - 1, k],
                       "line": {"color": color, "width": 2}, "marker": {"type": shape, "size": 7, "fill": {"color": color}, "border": {"color": "#ffffff"}}})
    ws.insert_chart(3, 5 + 7 * j, ch)
    row += len(mid) + 3

# 9 wind profiles
sh = "9 Wind scenarios"
ws = sheet(sh, "Wind used in every dynamic episode (seed 0 highlighted)", "Each line is one seed. The numbers are on the '9 data' tab.")
dw = book.add_worksheet("9 data"); dw.freeze_panes(1, 1)
t = np.sort(steps.t.unique()); dw.write(0, 0, "Time (s)", HEAD); dw.write_column(1, 0, t)
col = 1
for j, m in enumerate(wm.DYNAMIC):
    for i, (key, label, rng_, unit) in enumerate((("v", "Wind speed (m/s)", (5.5, 10.5), 1), ("d", "Wind from (°)", (250, 290), 10))):
        wide = steps[steps.model == m].pivot(index="t", columns="case", values=key)
        ch = chart(f"{wm.LABELS[m]}: {'speed' if key == 'v' else 'direction'}", "Time (s)", label, (470, 320), dict(min=0, max=800, major_unit=200),
                   dict(min=rng_[0] if key == "d" else 5, max=rng_[1] if key == "d" else 11, major_unit=unit), "0", "0", "straight", legend=False)
        for k, case in enumerate([*wide.columns[1:], wide.columns[0]]):
            hot = k == wide.shape[1] - 1
            dw.write(0, col, f"{wm.LABELS[m]} {'speed' if key == 'v' else 'direction'} seed {int(case[4:])}", HEAD); dw.write_column(1, col, wide[case].round(3))
            ch.add_series({"name": ["9 data", 0, col], "categories": ["9 data", 1, 0, len(t), 0], "values": ["9 data", 1, col, len(t), col],
                           "line": {"color": COLOR["policy"], "width": 2.25} if hot else {"color": "#999999", "width": .5, "transparency": 50}, "marker": {"type": "none"}})
            col += 1
        ws.insert_chart(3 + 17 * i, 5 * j, ch, {"x_offset": 30 * j})
book.close()
