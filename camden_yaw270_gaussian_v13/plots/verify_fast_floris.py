"""Compare the original and parallel FLORIS paths on one identical scenario."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wind_farm_env import WindFarmEnv
from wind_profiles import WindProfileConfig


def main():
    layout = json.loads((ROOT / "rl_runs/sweeps/upstream_global_fast_v2/layout_d.json").read_text())
    wind = WindProfileConfig(seed=123, mode="both", speed_min=6.0, speed_max=10.0,
                             direction_half_width=15.0, knot_interval_s=120.0)
    settings = dict(episode_length=200, dt=4.0, wind_speed=8.0, wind_direction=270.0,
                    layout=layout, wind_config=wind, wind_stream=0,
                    upstream_distance_m=50.0)
    original = WindFarmEnv(**settings, floris_query_workers=0)
    parallel = WindFarmEnv(**settings, floris_query_workers=2)
    try:
        scenario = original.make_scenario(episode_id=0)
        old_obs = original.reset(scenario=scenario)
        new_obs = parallel.reset(scenario=scenario)
        largest_observation_error = 0.0
        largest_power_error = 0.0
        for tick in range(4):
            largest_observation_error = max(
                largest_observation_error, float(np.max(np.abs(old_obs - new_obs))))
            largest_power_error = max(
                largest_power_error, float(np.max(np.abs(
                    original._turbine_power - parallel._turbine_power))))
            if tick < 3:
                actions = np.zeros((len(layout), 1), dtype=np.float32)
                old_obs, _, _, _ = original.step(actions)
                new_obs, _, _, _ = parallel.step(actions)
        print(f"Maximum observation difference: {largest_observation_error:.9g}")
        print(f"Maximum turbine power difference: {largest_power_error:.9g} W")
        if largest_observation_error > 1e-4 or largest_power_error > 1.0:
            raise AssertionError("Parallel FLORIS differs materially from the original solver.")
    finally:
        original.close()
        parallel.close()


if __name__ == "__main__":
    main()
