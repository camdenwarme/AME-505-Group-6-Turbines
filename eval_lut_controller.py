"""Evaluate a FLORIS lookup-table (LUT) yaw controller on the training evaluation episodes.

Every step each turbine's target misalignment is SIGN * LUT_i(ambient direction),
with the ambient (free-stream) direction env.wind_direction from the wind scenario,
interpolated linearly in direction and clamped to the table ends. Targets go
straight to WindFarmEnv.step in action_mode="offset" (no policy, so no tanh
squash): the env clips them to +/-max_yaw_offset and tracks them at
yaw_rate_limit, so the commanded target equals the table value.

The env is built like train_mappo's evaluation env: six_turbines_close,
episode_length 400, dt 4, 8 m/s / 270 deg base, wind_stream 1, scenario
make_scenario(episode_id=0) from WindProfileConfig(seed=1, ...).

python eval_lut_controller.py
"""

from pathlib import Path

import numpy as np

from evaluate_wind_farm import evaluate_episode
from turbine_graph import load_layout
from wind_farm_env import WindFarmEnv
from wind_profiles import WindProfileConfig
import yaw_prior
from yaw_prior import load_lut

ROOT = Path(__file__).resolve().parent

# FLORIS-optimal yaw (deg, FLORIS convention) at 8 m/s, TI 0.03, SerialRefine, +/-45 bounds.
LUT = load_lut(ROOT / "luts" / "six_turbines_close_floris_8ms.csv")


def lut_targets(direction_deg):
    """Per-turbine table yaw at this ambient direction (linear, clamped to the table ends)."""
    return yaw_prior.lut_targets(LUT, direction_deg)

def make_env(wind_mode, half_width=20.0):
    spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
    wind = WindProfileConfig(mode=wind_mode, seed=1, speed_min=6.0, speed_max=10.0,
                             direction_half_width=half_width, knot_interval_s=120.0)
    env = WindFarmEnv(400, 4.0, 8.0, 270.0, layout=spec.positions_d, wind_config=wind, wind_stream=1,
                      action_mode="offset", max_yaw_offset=45.0, yaw_rate_limit=3.0)
    env.seed(1)
    return env, env.make_scenario(episode_id=0)


def run_lut(env, scenario, sign):
    env.reset(scenario=scenario)
    abs_yaw, commanded = np.zeros(6), []
    for _ in range(env.episode_length):
        targets = sign * lut_targets(env.wind_direction)
        commanded.append(targets)
        obs, _, done, infos = env.step(targets[:, None])
        abs_yaw += np.abs(obs[:, 2])
        if np.all(done):
            break
    # The env never alters an in-range target: confirm the commanded values were applied.
    assert np.allclose([info["yaw_offset_target_deg"] for info in infos], commanded[-1])
    return (infos[0]["episode_energy_j"] / 3.6e9,
            np.array([info["turbine_episode_energy_j"] for info in infos]) / 3.6e9,
            abs_yaw / env.episode_length)


def report(label, energy, turbines, abs_yaw, base, base_turbines):
    print(f"{label}: {energy:.4f} MWh ({(energy / base - 1) * 100:+.2f}% vs {base:.4f})")
    print("   " + "  ".join(f"T{i + 1} {(t / b - 1) * 100:+6.1f}% |yaw| {y:4.1f}"
                         for i, (t, b, y) in enumerate(zip(turbines, base_turbines, abs_yaw))))


def main():
    results = {}
    for name, mode in (("dynamic", "both"), ("steady", "off")):
        env, scenario = make_env(mode)
        try:
            aligned = evaluate_episode(env, scenario=scenario, wind_aligned=True)
            base = aligned["farm_energy_mwh"]
            base_t = np.array([aligned[f"turbine{i}_energy_mwh"] for i in range(6)])
            print(f"== {name}: scenario {scenario.scenario_id}, wind-aligned {base:.4f} MWh")
            signs = (1, -1) if name == "dynamic" else (results["winner"],)
            for sign in signs:
                energy, turbines, abs_yaw = run_lut(env, scenario, sign)
                results[(name, sign)] = energy
                report(f"  LUT sign {sign:+d}", energy, turbines, abs_yaw, base, base_t)
            if name == "dynamic":
                results["winner"] = 1 if results[("dynamic", 1)] > results[("dynamic", -1)] else -1
        finally:
            env.close()


if __name__ == "__main__":
    main()
