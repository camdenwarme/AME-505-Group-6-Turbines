"""Build the CSVs and figures in ../results from the finished episodes."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common, wind_models as wm

OUT = common.RESULTS
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COLOR = {"policy": "#257de0", "tracker": "#f47230", "tracker_fast": "#00b894"}
MARK = {"policy": "o", "tracker": "s", "tracker_fast": "D"}
NAME = {"policy": "Camden policy", "tracker": "Yaw tracker, 3°/s (local wind)",
        "tracker_fast": "Yaw tracker, 6°/s (ambient wind)"}
MODELS = ("constant", *wm.DYNAMIC)
plt.rcParams.update({"svg.fonttype": "none", "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5b5b5", "axes.titlelocation": "left", "axes.titlesize": 11,
                     "text.color": "#191919", "axes.labelcolor": "#444444", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load():
    rows = []
    for model in MODELS:
        for folder in sorted((OUT / "episodes" / model).iterdir()):
            r = {c: json.loads((folder / f"{c}.json").read_text()) for c in common.CONTROLLERS}
            s = json.loads((folder / "scenario.json").read_text())
            t = np.arange(common.STEPS + 1) * common.DT
            v, d = np.interp(t, s["times_s"], s["speeds_m_s"]), np.interp(t, s["times_s"], s["directions_deg"])
            row = dict(model=model, case=folder.name, mean_speed=v.mean(), min_speed=v.min(), max_speed=v.max(),
                       mean_dir=d.mean(), min_dir=d.min(), max_dir=d.max())
            for c in common.CONTROLLERS:
                row[c] = r[c]["farm_energy_mwh"]
                for i in range(6):
                    row[f"{c}_T{i+1}"] = r[c][f"turbine{i}_energy_mwh"]
            rows.append(row)
    df = pd.DataFrame(rows)
    for b in ("tracker", "tracker_fast"):
        df[f"gain_{b}"] = 100 * (df.policy / df[b] - 1)
    return df


def ci(x, stat=np.mean):
    x = np.asarray(x); rng = np.random.default_rng(0)
    return np.percentile(stat(x[rng.integers(0, len(x), (10000, len(x)))], axis=1), [2.5, 97.5])


def csvs(df):
    out = pd.DataFrame({
        "Wind model": df.model.map(wm.LABELS), "Case": df.case,
        "Mean wind speed (m/s)": df.mean_speed.round(2), "Min wind speed (m/s)": df.min_speed.round(2),
        "Max wind speed (m/s)": df.max_speed.round(2), "Mean wind direction (deg)": df.mean_dir.round(1),
        "Min wind direction (deg)": df.min_dir.round(1), "Max wind direction (deg)": df.max_dir.round(1),
        "Policy energy (MWh)": df.policy.round(4), "Tracker 3 deg/s energy (MWh)": df.tracker.round(4),
        "Tracker 6 deg/s energy (MWh)": df.tracker_fast.round(4),
        "Policy gain over 3 deg/s tracker (%)": df.gain_tracker.round(2),
        "Policy gain over 6 deg/s tracker (%)": df.gain_tracker_fast.round(2)})
    for i in range(1, 7):
        out[f"Turbine {i} gain over 3 deg/s tracker (%)"] = (100 * (df[f"policy_T{i}"] / df[f"tracker_T{i}"] - 1)).round(1)
    out.to_csv(OUT / "results_by_episode.csv", index=False, encoding="utf-8-sig")
    groups = [(wm.LABELS[m], df[df.model == m]) for m in MODELS]
    groups.insert(1, ("Constant, 8 m/s only (training speed)", df[(df.model == "constant") & (df.mean_speed.round(3) == 8)]))
    rows = []
    for name, g in groups:
        lo, hi = ci(g.gain_tracker)
        rows.append({"Wind model": name, "Episodes": len(g),
                     "Mean policy energy (MWh)": round(g.policy.mean(), 4),
                     "Mean 3 deg/s tracker energy (MWh)": round(g.tracker.mean(), 4),
                     "Mean 6 deg/s tracker energy (MWh)": round(g.tracker_fast.mean(), 4),
                     "Total energy gain over 3 deg/s tracker (%)": round(100 * (g.policy.sum() / g.tracker.sum() - 1), 2),
                     "Mean gain per episode (%)": round(g.gain_tracker.mean(), 2),
                     # Constant winds are a fixed grid, not random draws, so no interval.
                     "95% interval of mean gain (%)": "" if name.startswith("Constant") else f"{lo:.1f} to {hi:.1f}",
                     "Median gain (%)": round(g.gain_tracker.median(), 2),
                     "Worst gain (%)": round(g.gain_tracker.min(), 2), "Best gain (%)": round(g.gain_tracker.max(), 2),
                     "Episodes where policy wins": f"{(g.gain_tracker > 0).sum()} of {len(g)}",
                     "Mean gain over 6 deg/s tracker (%)": round(g.gain_tracker_fast.mean(), 2)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "results_summary.csv", index=False, encoding="utf-8-sig")
    return s


def dumbbell(ax, y, g, controllers=("policy", "tracker"), prefix="", size=26):
    values = np.array([g[prefix.format(c) if prefix else c] for c in controllers])
    ax.hlines(y, values.min(0), values.max(0), color="#cccccc", lw=1.4, zorder=1)
    for c, v in reversed(list(zip(controllers, values))):
        ax.scatter(v, y, s=size, color=COLOR[c], marker=MARK[c], label=NAME[c], zorder=3,
                   edgecolor="white", linewidth=.6)
    ax.grid(axis="x", color="#e9e9e9", lw=.7)
    ax.tick_params(axis="y", length=0)


def legend(fig, ax, y=1.0):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower left", bbox_to_anchor=(.06, y), ncol=len(h), frameon=False)


def fig_summary(df):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(wspace=.08), sharey=True)
    y = np.arange(4)[::-1]
    means = df.groupby("model")[["policy", "tracker", "tracker_fast"]].mean().loc[list(MODELS)]
    dumbbell(a, y, means, ("policy", "tracker", "tracker_fast"), size=70)
    n = df.model.value_counts()
    a.set_yticks(y, [f"{wm.LABELS[m]} (n={n[m]})" for m in MODELS]); a.set_ylim(-.6, 3.6)
    a.set(xlabel="Mean farm energy per 800 s episode (MWh)", title="Energy")
    rng = np.random.default_rng(0)
    for yy, m in zip(y, MODELS):
        g = df[df.model == m].gain_tracker
        b.scatter(g, yy + rng.uniform(-.22, .22, len(g)), s=12, color="#257de0", alpha=.35, lw=0)
        b.scatter(g.mean(), yy, s=90, color="#191919", marker="|", lw=2.5, zorder=4)
        b.annotate(f"mean {g.mean():+.1f}%", (g.mean(), yy + .27), ha="center", va="bottom", fontsize=9)
    b.axvline(0, color="#888888", lw=1); b.grid(axis="x", color="#e9e9e9", lw=.7); b.tick_params(axis="y", length=0)
    b.set(xlabel="Policy gain over the 3°/s yaw tracker (%)", title="Gain, one dot per episode")
    legend(fig, a); save(fig, "1_summary_dot_plot")


def fig_constant(df):
    g0 = df[df.model == "constant"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.4), sharey=True, gridspec_kw=dict(wspace=.1))
    for ax, v in zip(axes, wm.CONSTANT_SPEEDS):
        g = g0[np.isclose(g0.mean_speed, v)]
        dumbbell(ax, g.mean_dir, g, size=34)
        ax.set(title=f"{v:g} m/s" + (" (training speed)" if v == 8 else ""), xlabel="Farm energy (MWh)")
    axes[0].set_yticks(wm.CONSTANT_DIRECTIONS, [f"{d:g}°" for d in wm.CONSTANT_DIRECTIONS])
    axes[0].set_ylabel("Wind from")
    legend(fig, axes[0], .97); save(fig, "2_constant_wind_dot_plot")
    table = g0.assign(v=g0.mean_speed.round(2), d=g0.mean_dir.round(2)).pivot(index="v", columns="d", values="gain_tracker")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    lim = np.nanmax(np.abs(table.values))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#c22f30", "#f0efed", "#1c5cab"])
    ax.imshow(table.values, origin="lower", aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
    for (i, j), x in np.ndenumerate(table.values):
        ax.text(j, i, f"{x:+.0f}", ha="center", va="center", fontsize=9, color="white" if abs(x) > .6 * lim else "#191919")
    ax.set_xticks(range(len(table.columns)), [f"{d:g}°" for d in table.columns]); ax.set_yticks(range(len(table)), [f"{v:g}" for v in table.index])
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set(xlabel="Wind from", ylabel="Wind speed (m/s)", title="Constant wind: policy gain over the 3°/s yaw tracker (%)")
    save(fig, "3_constant_wind_gain_map")


def fig_dynamic(df):
    for k, m in enumerate(wm.DYNAMIC, 4):
        g = df[df.model == m].sort_values("gain_tracker").reset_index(drop=True)
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, .165 * len(g) + 1.2), sharey=True, gridspec_kw=dict(wspace=.05, width_ratios=(1.6, 1)))
        y = np.arange(len(g)); dumbbell(a, y, g)
        a.set_yticks(y, g.case.str.replace("seed", "seed ").str.replace(" 0+(?=\\d)", " ", regex=True), fontsize=7)
        a.set(ylim=(-1, len(g)), xlabel="Farm energy per episode (MWh)", title=f"{wm.LABELS[m]} wind, sorted by gain")
        b.hlines(y, 0, g.gain_tracker, color="#cccccc", lw=1.2); b.axvline(0, color="#888888", lw=1)
        b.scatter(g.gain_tracker, y, s=22, color="#257de0", zorder=3)
        b.grid(axis="x", color="#e9e9e9", lw=.7); b.tick_params(axis="y", length=0)
        b.set(xlabel="Gain over 3°/s tracker (%)", title=f"Mean {g.gain_tracker.mean():+.1f}%")
        legend(fig, a, .9); save(fig, f"{k}_{m}_wind_dot_plot")


def fig_turbines(df):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True, gridspec_kw=dict(wspace=.08))
    rows = ["T1 front", "T2 front", "T3 middle", "T4 middle", "T5 back", "T6 back"]
    for ax, m in zip(axes, MODELS):
        mean = df[df.model == m].mean(numeric_only=True)
        g = pd.DataFrame({c: [mean[f"{c}_T{i}"] for i in range(1, 7)] for c in ("policy", "tracker")})
        dumbbell(ax, np.arange(6)[::-1], g, size=45)
        ax.set(title=wm.LABELS[m], xlabel="Mean turbine energy (MWh)")
    axes[0].set_yticks(np.arange(6)[::-1], rows)
    legend(fig, axes[0]); save(fig, "7_per_turbine_dot_plot")


def steps():
    frames = []
    for m in wm.DYNAMIC:
        for folder in sorted((OUT / "episodes" / m).iterdir()):
            p, t = (pd.read_csv(folder / f"{c}.csv.gz") for c in ("policy", "tracker"))
            frames.append(pd.DataFrame(dict(model=m, case=folder.name, t=p.time_s, v=p.ambient_wind_speed_m_s, d=p.ambient_wind_direction_deg,
                                            policy=p.farm_power_w / 1e6, tracker=t.farm_power_w / 1e6)))
    return pd.concat(frames)


def fig_conditions(s):
    """Where in the wind envelope the gain comes from; first 150 s dropped (wakes still filling)."""
    s = s[s.t >= 150]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, key, edges, label in ((axes[0], "d", np.arange(255, 286, 2.5), "Ambient wind direction (°)"),
                                  (axes[1], "v", np.arange(6, 10.1, .5), "Ambient wind speed (m/s)")):
        for m, c, mk in zip(wm.DYNAMIC, ("#ee7fac", "#008a17", "#6a4ce2"), "osD"):
            g = s[s.model == m]; b = pd.cut(g[key], edges, include_lowest=True)
            q = g.groupby(b, observed=False)[["policy", "tracker"]].sum()
            ax.plot((edges[:-1] + edges[1:]) / 2, 100 * (q.policy / q.tracker - 1), color=c, marker=mk, ms=6, lw=2, label=wm.LABELS[m])
        ax.axhline(0, color="#888888", lw=1); ax.grid(color="#e9e9e9", lw=.7); ax.set_xlabel(label)
    axes[0].set_ylabel("Policy power gain over\n3°/s tracker (%)"); axes[0].legend(frameon=False)
    save(fig, "8_gain_by_wind_condition")


def fig_wind(s):
    fig, axes = plt.subplots(2, 3, figsize=(13, 4.6), sharex=True, sharey="row", gridspec_kw=dict(wspace=.06, hspace=.12))
    for j, m in enumerate(wm.DYNAMIC):
        for i, key in enumerate("vd"):
            ax = axes[i, j]
            for k, (_, e) in enumerate(s[s.model == m].groupby("case")):
                ax.plot(e.t, e[key], color="#257de0" if k < 1 else "#bbbbbb", lw=2 if k < 1 else .6, alpha=1 if k < 1 else .5, zorder=3 if k < 1 else 1)
            ax.grid(color="#e9e9e9", lw=.7)
        axes[0, j].set_title(f"{wm.LABELS[m]} (seed 0 highlighted)"); axes[1, j].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Wind speed (m/s)"); axes[1, 0].set_ylabel("Wind from (°)")
    save(fig, "9_wind_scenarios")


if __name__ == "__main__":
    df = load()
    print(csvs(df).T.to_string())
    fig_summary(df); fig_constant(df); fig_dynamic(df); fig_turbines(df)
    s = steps(); fig_conditions(s); fig_wind(s)
    for m in wm.DYNAMIC:
        g = df[df.model == m]
        print(m, "seed nearest the median gain:", g.iloc[(g.gain_tracker - g.gain_tracker.median()).abs().argmin()].case)
