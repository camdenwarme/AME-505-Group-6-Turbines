"""Plot saved fixed-wind evaluation power across linked training continuations."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "rl_runs/sweeps/six_turbine_continue_20261124_190611_to50/manifest.json"


def plot_evaluation_over_updates(manifest_path=DEFAULT_MANIFEST, output_path=None, metric="power"):
    if metric not in ("power", "energy"):
        raise ValueError("metric must be power or energy")
    stages = []
    path = Path(manifest_path)
    while True:
        manifest = json.loads(path.read_text())
        stages.append(manifest)
        if not manifest.get("parent_manifest"):
            break
        path = Path(manifest["parent_manifest"])
    stages.reverse()
    series = {}
    scenarios = set()
    boundaries = set()
    durations = set()
    for manifest in stages:
        for run in manifest["runs"]:
            directory = Path(run["models"]).parent
            config = json.loads((directory / "config.json").read_text())
            offset = int(config.get("completed_update_start", config.get("wind_episode_start", 0)))
            duration = float(config["episode_length"]) * float(config["dt"])
            durations.add(duration)
            if offset:
                boundaries.add(offset + .5)
            workers = int(config["n_rollout_threads"])
            weight = float(run["shared_weight"])
            points = series.setdefault(weight, {})
            with (directory / "evaluation_metrics.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["policy"] != "greedy" or int(row["episode"]) == 0:
                        continue
                    scenarios.add(row["scenario_id"])
                    update, remainder = (int(row["update_round"]), 0) if row.get("update_round") else divmod(int(row["episode"]), workers)
                    if remainder:
                        raise ValueError("Evaluation is not at a completed update boundary.")
                    energy = float(row["farm_energy_mwh"])
                    points[offset + update] = energy if metric == "energy" else energy * 3600.0 / duration
    if len(scenarios) != 1:
        raise ValueError("The saved evaluations use different wind scenarios.")
    update_count = max((max(points, default=0) for points in series.values()), default=0)
    if not series or not update_count or any(set(points) != set(range(1, update_count+1)) for points in series.values()):
        raise ValueError("Expected matching saved evaluations at every update for each setup.")
    if len(durations) != 1:
        raise ValueError("Evaluation durations differ between training blocks.")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    columns = min(2, len(series))
    rows = (len(series) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12 if columns == 2 else 8, 3*rows+1),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (weight, points), color in zip(axes.flat, sorted(series.items()), plt.cm.tab10.colors):
        updates = sorted(points)
        ax.plot(updates, [points[u] for u in updates], color=color, marker="o", markersize=3, linewidth=1.5)
        ax.set_title(f"Individual {1-weight:.1f} / Shared {weight:.1f}", fontweight="bold")
        for boundary in sorted(boundaries):
            ax.axvline(boundary, color="0.6", linestyle="--", linewidth=.8)
        ax.grid(alpha=.2)
        ax.set_xlim(.5, update_count + .5)
        ax.set_xticks(range(1, update_count+1) if update_count <= 10
                      else [1] + list(range(10, update_count+1, 10)))
    for ax in list(axes.flat)[len(series):]:
        ax.set_visible(False)
    fig.suptitle(f"Six-turbine evaluation {metric} over {update_count} PPO updates", fontsize=16, fontweight="bold", y=.98)
    fig.supxlabel("Cumulative PPO update", y=.055)
    fig.supylabel(f"Farm energy over the {duration:g}-second evaluation (MWh)" if metric == "energy"
                 else f"Mean farm power over the {duration:g}-second evaluation (MW)")
    footer = "One fixed held-out wind trajectory; deterministic policies."
    if boundaries:
        footer += " Dashed lines mark training continuations."
    fig.text(.5, .015, footer,
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(rect=(.03, .08, 1, .95))
    output = Path(output_path) if output_path is not None else ROOT / f"plots/test_{metric}_over_{update_count}_updates.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metric", choices=("power", "energy"), default="power")
    args = parser.parse_args()
    plot_evaluation_over_updates(args.manifest, args.output, args.metric)
