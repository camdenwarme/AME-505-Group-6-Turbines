"""Replay a user-defined wind trajectory against V13 specialists and a baseline."""

import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from plots.angle_sweep_tools import ANGLES, _InterpolatedPolicy
from plots.interpolation_tools import checkpoint_fingerprint
from wind_profiles import WindScenario


def scenario_from_function(wind_function, duration_s=800.0, dt_s=4.0):
    """Sample f(t) -> (speed m/s, wind-from degrees) at every OFF time step."""
    if not callable(wind_function):
        raise TypeError("wind_function must accept time in seconds.")
    duration_s, dt_s = float(duration_s), float(dt_s)
    steps = round(duration_s / dt_s)
    if not np.isfinite([duration_s, dt_s]).all() or dt_s <= 0 or steps < 1 or not np.isclose(
            steps * dt_s, duration_s, rtol=0, atol=1e-8):
        raise ValueError("Duration and dt must be positive, with a whole number of steps.")
    times = np.arange(steps + 1, dtype=float) * dt_s
    samples = np.asarray([wind_function(float(t)) for t in times], dtype=float)
    if samples.shape != (steps + 1, 2) or not np.isfinite(samples).all():
        raise ValueError("f(t) must return a finite (speed_m_s, direction_deg) pair at every step.")
    if np.any(samples[:, 0] <= 0):
        raise ValueError("Wind speed must remain positive.")
    directions = np.rad2deg(np.unwrap(np.deg2rad(samples[:, 1])))
    return WindScenario(times_s=times, speeds_m_s=samples[:, 0],
                        directions_deg=directions, mode="both",
                        master_seed=0, episode_seed=0, episode_id=0,
                        stream_id=1, environment_id=0)


def selected_specialists(sweep_root, *, include_255=True):
    """Read selected V13 checkpoints; include yaw255 once it is available."""
    rows = []
    root = Path(sweep_root)
    angles = ((255,) + ANGLES if include_255 and
              (root / "yaw255/selected_policy.json").is_file() else ANGLES)
    for angle in angles:
        path = Path(sweep_root) / f"yaw{angle}" / "selected_policy.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing selected yaw{angle} checkpoint: {path}")
        row = json.loads(path.read_text())["selected"]
        models = Path(row["models"])
        if not models.is_absolute():
            row["models"] = str((path.parent / models).resolve())
        if int(row["angle"]) != angle or checkpoint_fingerprint(row["models"]) != row["actor_hash"]:
            raise ValueError(f"Selected yaw{angle} checkpoint changed since selection.")
        rows.append(row)
    return rows


def _evaluate_one(kind, selected, config, scenario, mappo_path, trajectory_path,
                  baseline_max_rate_deg_s, floris_query_workers):
    """Run one controller in its own OFF process and query-worker pool."""
    import torch
    from evaluate_wind_farm import evaluate_episode
    from plots.notebook_tools import load_actors
    from wind_farm_env import WindFarmEnv

    torch.set_num_threads(1)
    speed, direction = scenario.sample(0.0)
    env = WindFarmEnv(episode_length=len(scenario.times_s) - 1,
                      dt=float(config["dt"]),
                      wind_speed=speed, wind_direction=direction,
                      layout=config["layout_d"],
                      upstream_distance_m=float(config["upstream_distance_m"]),
                      rotor_diameter_m=float(config["rotor_diameter_m"]),
                      wind_state_mode=config["wind_state_mode"],
                      action_mode="yaw_target",
                      floris_query_workers=floris_query_workers)
    try:
        if kind == "policy":
            by_angle = [load_actors(row["models"], env, mappo_path)[0]
                        for row in selected]
            policies = [_InterpolatedPolicy(i, by_angle) for i in range(6)]
            return evaluate_episode(env, policies, scenario=scenario,
                                    trajectory_path=trajectory_path)
        if kind == "baseline":
            return evaluate_episode(env, scenario=scenario,
                                    trajectory_path=trajectory_path,
                                    baseline_max_rate_deg_s=baseline_max_rate_deg_s)
        raise ValueError(f"Unknown controller: {kind}")
    finally:
        env.close()


def evaluate_custom_scenario(scenario, sweep_root, mappo_path, output_root,
                             baseline_max_rate_deg_s=3.0,
                             floris_query_workers=12, parallel_episodes=True):
    """Run two matched OFF episodes, or reuse exact cached results."""
    cap = float(baseline_max_rate_deg_s)
    if not np.isfinite(cap) or not 0 < cap <= 6.0:
        raise ValueError("Baseline yaw cap must be in (0, 6] deg/s; OFF's actuator limit is 6.")
    query_workers = int(floris_query_workers)
    if query_workers != floris_query_workers or not 0 <= query_workers <= 12:
        raise ValueError("Use 0–12 FLORIS query workers; this farm makes 12 independent queries per step.")
    selected = selected_specialists(sweep_root)
    models = Path(selected[0]["models"])
    config = json.loads((models.parent / "config.json").read_text())
    for row in selected:
        other = json.loads((Path(row["models"]).parent / "config.json").read_text())
        for key in ("layout_d", "rotor_diameter_m", "upstream_distance_m",
                    "wind_state_mode", "action_mode", "dt"):
            if other[key] != config[key]:
                raise ValueError(f"Specialist configurations disagree on {key}.")
    if config["action_mode"] != "yaw_target" or config["wind_state_mode"] != "local_all_headings":
        raise ValueError("Expected the six V13 yaw-target specialists and their observation schema.")
    dt = float(config["dt"])
    if not np.isclose(np.diff(scenario.times_s), dt, rtol=0, atol=1e-8).all():
        raise ValueError(f"Sample f(t) at the trained timestep of {dt:g} s.")
    output = Path(output_root) / f"{scenario.scenario_id}_cap{cap:g}_q{query_workers}".replace(".", "p")
    output.mkdir(parents=True, exist_ok=True)
    policy_csv = output / "interpolated_policy.csv"
    baseline_csv = output / "baseline.csv"
    result_path = output / "results.json"
    signature = {
        "scenario": scenario.to_dict(),
        "specialists": [{key: row[key] for key in ("angle", "update", "actor_hash")}
                        for row in selected],
        "controller": "adjacent_greedy_wind_relative_yaw_targets_v1",
        "baseline": "local_wind_seeking",
        "baseline_max_rate_deg_s": cap,
        "floris_query_workers_per_episode": query_workers,
        "parallel_episodes": bool(parallel_episodes),
    }
    if result_path.is_file() and policy_csv.is_file() and baseline_csv.is_file():
        cached = json.loads(result_path.read_text())
        if cached.get("signature") == signature:
            print("Loaded cached matched comparison.")
            return cached
    (output / "scenario.json").write_text(json.dumps(scenario.to_dict(), indent=2))
    with (output / "wind_profile.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "speed_m_s", "direction_from_deg"))
        writer.writerows(zip(scenario.times_s, scenario.speeds_m_s,
                             scenario.directions_deg % 360.0))
    required_cpus = (2 if parallel_episodes else 1) * (1 + query_workers)
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < required_cpus:
        raise ValueError(f"This comparison needs {required_cpus} allocated CPUs; "
                         "reduce FLORIS_QUERY_WORKERS or disable PARALLEL_EPISODES.")
    policy_args = ("policy", selected, config, scenario, str(mappo_path),
                   str(policy_csv), cap, query_workers)
    baseline_args = ("baseline", selected, config, scenario, str(mappo_path),
                     str(baseline_csv), cap, query_workers)
    if parallel_episodes:
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
            policy_future = pool.submit(_evaluate_one, *policy_args)
            baseline_future = pool.submit(_evaluate_one, *baseline_args)
            policy = policy_future.result()
            baseline = baseline_future.result()
    else:
        policy = _evaluate_one(*policy_args)
        baseline = _evaluate_one(*baseline_args)
    result = {
        "signature": signature,
        "policy_mwh": float(policy["farm_energy_mwh"]),
        "baseline_mwh": float(baseline["farm_energy_mwh"]),
        "gain_percent": 100.0 * (float(policy["farm_energy_mwh"])
                                 / float(baseline["farm_energy_mwh"]) - 1.0),
        "baseline_max_rate_deg_s": cap,
        "floris_query_workers_per_episode": query_workers,
        "parallel_episodes": bool(parallel_episodes),
        "policy_trajectory": str(policy_csv),
        "baseline_trajectory": str(baseline_csv),
        "output_dir": str(output),
    }
    result_path.write_text(json.dumps(result, indent=2))
    return result
