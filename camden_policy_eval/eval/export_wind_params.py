"""Export every random parameter of the gust and sine episodes, checked against the saved scenarios.

    uv run --no-project --with xlsxwriter --with numpy python export_wind_params.py
"""
import json
import numpy as np, xlsxwriter
import common
from wind_models import SPEED_MIN, SPEED_MAX, SPEED_MID, DIR_MID, HALF_WIDTH

T = np.arange(common.STEPS + 1) * common.DT
worst = 0.0


def check(model, seed, speed, direction):
    global worst
    s = json.loads((common.RESULTS / "episodes" / model / f"seed{seed:03d}" / "scenario.json").read_text())
    worst = max(worst, np.abs(speed - s["speeds_m_s"]).max(), np.abs(direction - s["directions_deg"]).max())


def scale(e, low, high):
    return min(1.0, high / e.max() if e.max() > 0 else 1.0, low / e.min() if e.min() < 0 else 1.0)


sine, gust, pulses = [], [], []
for k in range(60):
    rng = np.random.default_rng([3000, k])
    a_s, a_d = rng.uniform(0.5, 1, 2) * [(SPEED_MAX - SPEED_MIN) / 2, HALF_WIDTH]
    p_s, p_d = rng.uniform(200, 800, 2)
    f_s, f_d = rng.uniform(0, 2 * np.pi, 2)
    check("sine", k, SPEED_MID + a_s * np.sin(2 * np.pi * T / p_s + f_s), DIR_MID + a_d * np.sin(2 * np.pi * T / p_d + f_d))
    sine.append((k, a_s, p_s, f_s, a_d, p_d, f_d))

    rng = np.random.default_rng([2000, k])
    u0, d0 = rng.uniform(SPEED_MIN, SPEED_MID), rng.uniform(-HALF_WIDTH / 2, HALF_WIDTH / 2)
    n = int(rng.integers(2, 6))
    tc, sg = rng.uniform(50, 750, n), rng.uniform(20, 60, n)
    a = rng.uniform(0.4, 1.0, n) * (SPEED_MAX - u0)
    b = rng.choice([-1, 1], n) * rng.uniform(0.4, 1.0, n) * HALF_WIDTH
    g = np.exp(-0.5 * ((T[:, None] - tc) / sg) ** 2)
    cu, cd = scale(g @ a, 0.0, SPEED_MAX - u0), scale(g @ b, -HALF_WIDTH - d0, HALF_WIDTH - d0)
    check("gust", k, u0 + cu * (g @ a), DIR_MID + d0 + cd * (g @ b))
    gust.append((k, u0, DIR_MID + d0, n, cu, cd))
    pulses += [(k, i + 1, tc[i], sg[i], a[i], b[i], cu * a[i], cd * b[i]) for i in range(n)]
assert worst < 1e-9, worst

book = xlsxwriter.Workbook(common.RESULTS / "wind_parameters.xlsx")
F = lambda **k: book.add_format({"font_name": "Arial", "font_size": 10, **k})
head, num, whole, text, bold = F(bold=True, bottom=1, text_wrap=True, valign="top"), F(num_format="0.000"), F(num_format="0"), F(text_wrap=True, valign="top"), F(bold=True)


def sheet(name, columns, rows, ints):
    ws = book.add_worksheet(name); ws.set_row(0, 44); ws.set_column(0, len(columns), 15); ws.freeze_panes(1, 1)
    ws.write_row(0, 0, columns, head)
    for r, row in enumerate(rows, 1):
        for c, v in enumerate(row):
            ws.write_number(r, c, v, whole if c in ints else num)


ws = book.add_worksheet("Equations"); ws.set_column(0, 0, 30); ws.set_column(1, 1, 95)
lines = [
    ("SINUSOIDAL", None),
    ("Speed (m/s)", "U(t) = 8 + A_U sin(2 pi t / P_U + phi_U)"),
    ("Direction (deg)", "theta(t) = 270 + A_theta sin(2 pi t / P_theta + phi_theta)"),
    ("Speed amplitude A_U", "uniform 1 to 2 m/s (50-100% of the 2 m/s bound)"),
    ("Direction amplitude A_theta", "uniform 7.5 to 15 deg (50-100% of the 15 deg bound)"),
    ("Periods P_U, P_theta", "uniform 200 to 800 s, drawn separately"),
    ("Phases phi_U, phi_theta", "uniform 0 to 2 pi rad, drawn separately"),
    ("Random generator", "numpy default_rng([3000, seed])"),
    ("GAUSSIAN GUST", None),
    ("Pulse i", "g_i(t) = exp(-(t - t_i)^2 / (2 sigma_i^2))"),
    ("Speed (m/s)", "U(t) = U0 + c_U * sum_i a_i g_i(t)"),
    ("Direction (deg)", "theta(t) = theta0 + c_theta * sum_i b_i g_i(t)"),
    ("Base speed U0", "uniform 6 to 8 m/s"),
    ("Base direction theta0", "270 + uniform(-7.5, 7.5) deg"),
    ("Number of pulses N", "whole number 2 to 5, equally likely"),
    ("Pulse centre t_i", "uniform 50 to 750 s"),
    ("Pulse width sigma_i", "uniform 20 to 60 s"),
    ("Speed amplitude a_i", "(10 - U0) * uniform(0.4, 1.0) m/s, always positive"),
    ("Direction amplitude b_i", "random sign * 15 * uniform(0.4, 1.0) deg"),
    ("Scale factors c_U, c_theta", "Largest value up to 1 that keeps the 4 s samples within 6-10 m/s and 255-285 deg. "
                                   "Below 1 only when the raw pulses would leave those bounds."),
    ("Random generator", "numpy default_rng([2000, seed])"),
    ("BOTH", None),
    ("Sampling", "t = 0 to 800 s every 4 s. Seeds 0 to 59."),
]
for r, (a, b) in enumerate(lines):
    ws.write(r, 0, a, bold if b is None else text)
    if b: ws.write(r, 1, b, text)
sheet("Sinusoidal", ["Seed", "Speed amplitude A_U (m/s)", "Speed period P_U (s)", "Speed phase phi_U (rad)",
                     "Direction amplitude A_theta (deg)", "Direction period P_theta (s)", "Direction phase phi_theta (rad)"], sine, {0})
sheet("Gust episodes", ["Seed", "Base speed U0 (m/s)", "Base direction theta0 (deg)", "Number of pulses N", "Speed scale c_U", "Direction scale c_theta"], gust, {0, 3})
sheet("Gust pulses", ["Seed", "Pulse i", "Centre t_i (s)", "Width sigma_i (s)", "Speed amplitude a_i, as drawn (m/s)", "Direction amplitude b_i, as drawn (deg)",
                      "Speed amplitude after scaling (m/s)", "Direction amplitude after scaling (deg)"], pulses, {0, 1})
book.close()
s, g = np.array(sine), np.array(gust)
print("max mismatch", worst, "pulses", len(pulses)); print("sine min", s.min(0).round(2), "max", s.max(0).round(2))
print("gust scaled: speed", (g[:, 4] < 1).sum(), "dir", (g[:, 5] < 1).sum(), "min", g[:, 4:].min(0))
