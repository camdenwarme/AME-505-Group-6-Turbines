"""Plot one replayable example for each coupled-wind change count."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wind_profiles import WindProfileConfig, make_wind_scenario


def main():
    output = Path(__file__).resolve().parent
    config = WindProfileConfig(mode="coupled_steps", seed=123)
    examples = {}
    for episode_id in range(100):
        scenario = make_wind_scenario(config, 800, 8, 270, episode_id)
        examples.setdefault(len(scenario.times_s) - 2, scenario)
        if len(examples) == 4:
            break
    if len(examples) != 4:
        raise RuntimeError("Could not find all four change counts.")

    for count in range(1, 5):
        scenario = examples[count]
        times = np.arange(0, 801, 4)
        speed, direction = scenario.sample(times)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5.5), constrained_layout=True)
        axes[0].plot(times, speed, color="tab:blue", lw=2)
        axes[1].plot(times, direction, color="tab:orange", lw=2)
        for axis in axes:
            for change_time in scenario.times_s[1:-1]:
                axis.axvline(change_time, color="0.5", ls="--", lw=0.8)
            axis.grid(alpha=0.25)
            axis.set_xlim(0, 800)
        axes[0].set(ylabel="Speed (m/s)", ylim=(5.8, 10.2))
        axes[1].set(ylabel="Direction from (°)", xlabel="Time (s)", ylim=(252, 288))
        sharpness = 6 + 2 * (count - 1)
        fig.suptitle(f"Coupled smooth wind · {count} change point{'s' if count != 1 else ''} · sharpness {sharpness}")
        path = output / f"coupled_wind_logistic_sharp{sharpness}_{count}_changes.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
