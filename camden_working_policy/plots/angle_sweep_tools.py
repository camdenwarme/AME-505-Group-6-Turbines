"""Sequential, resumable fixed-angle yaw-target training and interpolation."""

import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from plots import sweep_tools as sweeps
from plots.interpolation_tools import checkpoint_fingerprint


ANGLES = (260, 265, 270, 275, 280, 285)
EXTENDED_ANGLES = (255,) + ANGLES
TARGET_UPDATES = 40
BLOCK_UPDATES = 4


def downstream_reward_links(layout_d, rotor_diameter_m, direction):
    """List all downstream pairs receiving Gaussian reward weight."""
    positions = np.asarray(layout_d, dtype=float)[:, :2] * float(rotor_diameter_m)
    radians = np.deg2rad(float(direction))
    flow = -np.array([np.sin(radians), np.cos(radians)])
    links = []
    for i in range(len(positions)):
        for j in range(len(positions)):
            if i == j:
                continue
            delta = positions[j] - positions[i]
            if delta @ flow > 1e-6:
                links.append((i + 1, j + 1))
    return links


def required_ghost_steps(layout_d, rotor_diameter_m, direction, speed, dt):
    """Longest credited wake travel time, rounded up to whole simulator steps."""
    positions = np.asarray(layout_d, dtype=float)[:, :2] * float(rotor_diameter_m)
    radians = np.deg2rad(float(direction))
    flow = -np.array([np.sin(radians), np.cos(radians)])
    delays = [
        int(np.ceil(((positions[j-1] - positions[i-1]) @ flow) / (speed * dt)))
        for i, j in downstream_reward_links(layout_d, rotor_diameter_m, direction)
    ]
    return max(delays, default=0)


def _manifest(path):
    return json.loads(Path(path).read_text())


def _total(manifest):
    return int(manifest.get("previous_updates", 0)) + int(manifest["update_rounds"])


def _check_settings(manifest, expected):
    saved = manifest["train"]
    for key, value in expected.items():
        if key == "num_env_steps":
            continue
        if saved.get(key) != value:
            raise ValueError(f"Saved {key}={saved.get(key)!r}; expected {value!r}. "
                             "Choose a new sweep folder instead of mixing settings.")


def _last_validation_mwh(manifest):
    run = manifest["runs"][0]
    path = Path(run["run_dir"]) / "evaluation_metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixed-angle validation metrics: {path}")
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("policy") == "greedy"
                and int(row.get("episode") or 0) > 0
                and int(row.get("wind_episode_id") or 0) == 0]
    if not rows:
        raise RuntimeError(f"No greedy validation score in {path}")
    return float(rows[-1]["farm_energy_mwh"])


def _block_manifests(directory):
    return sorted((Path(directory) / "blocks").glob("*/manifest.json"))


def _next_attempt(directory, angle, start, stop):
    prefix = f"yaw{angle}_u{start:03d}_{stop:03d}_a"
    existing = [p for p in (Path(directory) / "blocks").glob(prefix + "*")
                if p.is_dir()]
    used = {int(p.name[len(prefix):]) for p in existing
            if p.name[len(prefix):].isdigit()}
    attempt = next(i for i in range(1, 1000) if i not in used)
    return Path(directory) / "blocks" / f"{prefix}{attempt:02d}"


def _wait_for_manifest(path, *, poll_seconds=30):
    """Wait for a launched block; print progress only when an update completes."""
    last = -1
    while True:
        stage = sweeps.refresh_sweep(path)
        run = stage["runs"][0]
        completed = int(stage.get("previous_updates", 0)) + int(run.get("completed_updates", 0))
        if completed != last:
            print(f"{Path(path).parent.name}: {completed}/{_total(stage)} updates; "
                  f"{run['status']}", flush=True)
            last = completed
        if run["status"] == "completed":
            if completed < _total(stage):
                raise RuntimeError(f"Checkpoint is incomplete: {path}")
            return stage
        if run["status"] == "stopped/failed":
            raise RuntimeError(f"Training block failed; inspect {run['log']}. "
                               "Rerun cell 2 after fixing the cause to retry from the "
                               "previous completed 4-update checkpoint.")
        if run["status"] == "external / unverified":
            raise RuntimeError(f"Trainer status is unverified: {run['log']}. "
                               "If its allocation ended, rerun cell 2 in the new "
                               "allocation with RECOVER_STALE_ATTEMPTS=True.")
        time.sleep(poll_seconds)


def _chain(directory, base_manifest, expected, *, recover_stale,
           target_updates=TARGET_UPDATES):
    """Find a contiguous chain of completed blocks and any active next block."""
    completed = []
    current = None if base_manifest is None else Path(base_manifest).resolve()
    offset = 0
    if current is not None:
        stage = sweeps.refresh_sweep(current)
        _check_settings(stage, expected)
        if stage["runs"][0]["status"] != "completed":
            raise RuntimeError(f"Source checkpoint is not complete: {current}")
        completed.append((current, stage))
        offset = _total(stage)
    while offset < target_updates:
        candidates = []
        for path in _block_manifests(directory):
            stage = _manifest(path)
            parent = stage.get("parent_manifest")
            if ((Path(parent).resolve() if parent else None) != current
                    or int(stage.get("previous_updates", 0)) != offset):
                continue
            _check_settings(stage, expected)
            if _total(stage) > target_updates:
                raise ValueError(f"Block exceeds {target_updates} updates: {path}")
            stage = sweeps.refresh_sweep(path)
            candidates.append((path.resolve(), stage))
        finished = [(path, stage) for path, stage in candidates
                    if stage["runs"][0]["status"] == "completed"
                    and int(stage["runs"][0].get("completed_updates", 0))
                    >= int(stage["update_rounds"])]
        if finished:
            # A completed retry supersedes any earlier failed attempt.
            path, stage = max(finished, key=lambda item: (_total(item[1]), str(item[0])))
            completed.append((path, stage))
            current, offset = path, _total(stage)
            continue
        active = [(path, stage) for path, stage in candidates
                  if stage["runs"][0]["status"] == "training"]
        if active:
            return completed, active[-1]
        uncertain = [(path, stage) for path, stage in candidates
                     if stage["runs"][0]["status"] == "external / unverified"]
        if uncertain and not recover_stale:
            path, stage = uncertain[-1]
            raise RuntimeError(f"Unverified prior trainer: {stage['runs'][0]['log']}. "
                               "If the old allocation ended, set "
                               "RECOVER_STALE_ATTEMPTS=True and rerun cell 2.")
        return completed, None
    return completed, None


def _train_one(angle, directory, base_manifest, base_train, cpu_group, mappo_path,
               *, recover_stale):
    train = dict(base_train)
    train["wind_direction"] = float(angle)
    train["reward_wake_weight"] = "gaussian"
    train["ghost_steps"] = max(
        int(train["ghost_steps"]),
        required_ghost_steps(train["layout_d"], train["rotor_diameter_m"],
                             angle, train["wind_speed"], train["dt"]))
    train["save_interval"] = BLOCK_UPDATES
    train["num_env_steps"] = BLOCK_UPDATES * int(train["episode_length"]) * int(train["episode_workers"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        chain, active = _chain(directory, base_manifest, train,
                               recover_stale=recover_stale)
        current, offset = (chain[-1][0], _total(chain[-1][1])) if chain else (None, 0)
        if offset == TARGET_UPDATES:
            break
        if active is not None:
            print(f"yaw{angle}: waiting for existing block {active[0]}", flush=True)
            _wait_for_manifest(active[0])
            continue
        stop = min(offset + BLOCK_UPDATES, TARGET_UPDATES)
        if stop - offset != BLOCK_UPDATES:
            raise ValueError("Update target must be divisible by block size.")
        block = _next_attempt(directory, angle, offset + 1, stop)
        manifest_path = sweeps.launch_sweep(
            train, [0.0], [cpu_group], mappo_path, block,
            eval_every_updates=BLOCK_UPDATES, resume_manifest=current)
        sweeps._json(directory / "active_block.json",
                     {"manifest": str(manifest_path), "total_target_updates": TARGET_UPDATES})
        print(f"yaw{angle}: launched updates {offset + 1}–{stop}", flush=True)
        _wait_for_manifest(manifest_path)
    choices = []
    for path, stage in chain:
        run = stage["runs"][0]
        models = Path(run["models"])
        if not all((models / f"actor_agent{i}.pt").is_file() for i in range(6)):
            continue
        choices.append(dict(angle=angle, update=_total(stage),
                            validation_mwh=_last_validation_mwh(stage),
                            models=str(models.resolve()),
                            actor_hash=checkpoint_fingerprint(models),
                            manifest=str(path)))
    if not choices:
        raise RuntimeError(f"yaw{angle} has no retained scored checkpoints.")
    best = max(choices, key=lambda row: (row["validation_mwh"], row["update"]))
    (directory / "selected_policy.json").write_text(json.dumps(
        {"selected": best, "checkpoints": choices}, indent=2))
    sweeps._json(directory / "active_block.json",
                 {"manifest": str(chain[-1][0]), "total_target_updates": TARGET_UPDATES})
    print(f"yaw{angle}: selected update {best['update']} "
          f"({best['validation_mwh']:.4f} MWh fixed-wind validation)", flush=True)
    return best


def ramp_scenario():
    """8 m/s and a linear 260 -> 285 degree direction change over 800 s."""
    from wind_profiles import WindScenario
    return WindScenario(times_s=[0.0, 800.0],
                        speeds_m_s=[8.0, 8.0],
                        directions_deg=[260.0, 285.0],
                        mode="direction", master_seed=0, episode_seed=0,
                        episode_id=0, stream_id=1, environment_id=0)


class _InterpolatedPolicy:
    def __init__(self, agent_index, angle_policies):
        self.agent_index = agent_index
        self.angle_policies = angle_policies
        self.angles = EXTENDED_ANGLES if len(angle_policies) == len(EXTENDED_ANGLES) else ANGLES
        if len(angle_policies) != len(self.angles):
            raise ValueError("Interpolation expects six or seven angle-specialist policy sets.")
        self.actor = angle_policies[0][agent_index].actor

    def act(self, obs, states, masks, deterministic=True):
        if not deterministic:
            raise ValueError("The interpolation test uses greedy specialist actions.")
        direction = float(obs[0, 4])
        high = int(np.searchsorted(self.angles, direction, side="right"))
        low = max(0, min(high - 1, len(self.angles) - 1))
        high = min(high, len(self.angles) - 1)
        left, state = self.angle_policies[low][self.agent_index].act(
            obs, states, masks, deterministic=True)
        if high == low:
            return left, state
        right, _ = self.angle_policies[high][self.agent_index].act(
            obs, states, masks, deterministic=True)
        fraction = (direction - self.angles[low]) / (self.angles[high] - self.angles[low])
        return (1.0 - fraction) * left + fraction * right, state


def train_yaw255_until(base_train, mappo_path, cpu_group, output_root, *,
                       target_mwh=2.155, maximum_updates=16,
                       recover_stale_attempts=True):
    """Stop at the first score above target, or after at most 16 updates.

    Each update is independently saved and validated. A failed block can be
    retried from the previous completed update without retraining older ones.
    """
    if int(maximum_updates) != maximum_updates or maximum_updates < 1:
        raise ValueError("maximum_updates must be a positive integer.")
    workers = int(base_train["episode_workers"])
    if len(cpu_group) < workers:
        raise ValueError(f"Yaw255 training needs {workers} allocated CPU cores.")
    if (base_train.get("wind_mode") != "off" or base_train.get("action_mode") != "yaw_target"
            or base_train.get("use_recurrent_policy") or len(base_train["layout_d"]) != 6):
        raise ValueError("Expected V13's fixed-wind six-turbine feedforward yaw-target settings.")
    angle = 255
    directory = Path(output_root) / f"yaw{angle}"
    directory.mkdir(parents=True, exist_ok=True)
    expected = dict(base_train)
    expected.update(wind_direction=float(angle), reward_wake_weight="gaussian")
    expected["ghost_steps"] = max(
        int(expected["ghost_steps"]),
        required_ghost_steps(expected["layout_d"], expected["rotor_diameter_m"],
                             angle, expected["wind_speed"], expected["dt"]))
    expected.pop("num_env_steps", None)
    expected.pop("save_interval", None)  # each update gets its own checkpoint
    while True:
        chain, active = _chain(directory, None, expected,
                               recover_stale=recover_stale_attempts,
                               target_updates=maximum_updates)
        current, offset = (chain[-1][0], _total(chain[-1][1])) if chain else (None, 0)
        choices = []
        for path, stage in chain:
            models = Path(stage["runs"][0]["models"])
            if all((models / f"actor_agent{i}.pt").is_file() for i in range(6)):
                choices.append(dict(angle=angle, update=_total(stage),
                                    validation_mwh=_last_validation_mwh(stage),
                                    models=str(models.resolve()),
                                    actor_hash=checkpoint_fingerprint(models),
                                    manifest=str(path)))
        crossing = next((row for row in choices
                         if row["validation_mwh"] > target_mwh), None)
        if crossing is not None or offset >= maximum_updates:
            if not choices:
                raise RuntimeError("No completed yaw255 validation checkpoints were found.")
            selected = (crossing if crossing is not None else
                        max(choices, key=lambda row: row["validation_mwh"]))
            record = {"selected": selected, "checkpoints": choices,
                      "target_mwh": target_mwh, "target_met": crossing is not None,
                      "completed_updates": offset}
            (directory / "selected_policy.json").write_text(json.dumps(record, indent=2))
            sweeps._json(directory / "active_block.json",
                         {"manifest": str(current), "total_target_updates": maximum_updates})
            print(f"yaw255 selected update {selected['update']}: "
                  f"{selected['validation_mwh']:.6f} MWh; "
                  f"target {'met' if crossing else 'not met'}.", flush=True)
            return {"selected": selected, "target_met": crossing is not None,
                    "completed_updates": offset, "checkpoints": choices}
        if active is not None:
            print(f"yaw255: waiting for existing block {active[0]}", flush=True)
            _wait_for_manifest(active[0])
            continue
        block_updates = 1
        stop = min(offset + block_updates, maximum_updates)
        train = dict(expected)
        train["save_interval"] = block_updates
        train["num_env_steps"] = (stop - offset) * int(train["episode_length"]) * workers
        block = _next_attempt(directory, angle, offset + 1, stop)
        manifest = sweeps.launch_sweep(train, [0.0], [list(cpu_group)], mappo_path,
                                       block, eval_every_updates=block_updates,
                                       resume_manifest=current)
        sweeps._json(directory / "active_block.json",
                     {"manifest": str(manifest), "total_target_updates": maximum_updates})
        print(f"yaw255: launched updates {offset + 1}–{stop}", flush=True)
        _wait_for_manifest(manifest)


def evaluate_interpolation(selected, mappo_path, output_dir, base_train):
    """One matched OFF comparison, cached by the six exact actor checkpoints."""
    from plots.notebook_tools import load_actors
    from wind_farm_env import WindFarmEnv
    from evaluate_wind_farm import evaluate_episode

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario = ramp_scenario()
    signature = {
        "angles": list(ANGLES),
        "policies": [{key: row[key] for key in ("angle", "update", "models", "actor_hash")}
                     for row in selected],
        "scenario": scenario.to_dict(),
        "interpolation": "adjacent_greedy_wind_relative_yaw_targets_v1",
        "baseline": "local_wind_seeking_capped_0.597_deg_s",
    }
    path = output_dir / "results.json"
    policy_csv = output_dir / "interpolated_policy.csv"
    baseline_csv = output_dir / "baseline.csv"
    if path.is_file() and policy_csv.is_file() and baseline_csv.is_file():
        cached = json.loads(path.read_text())
        if cached.get("signature") == signature:
            print("Loaded cached matched evaluation.", flush=True)
            return cached
    env = WindFarmEnv(episode_length=int(base_train["episode_length"]),
                      dt=float(base_train["dt"]),
                      wind_speed=8.0, wind_direction=260.0,
                      layout=base_train["layout_d"],
                      upstream_distance_m=float(base_train["upstream_distance_m"]),
                      rotor_diameter_m=float(base_train["rotor_diameter_m"]),
                      wind_state_mode="local_all_headings",
                      action_mode="yaw_target")
    try:
        policies_by_angle = []
        for row in selected:
            policies, _ = load_actors(row["models"], env, mappo_path)
            policies_by_angle.append(policies)
        blended = [_InterpolatedPolicy(i, policies_by_angle) for i in range(6)]
        policy = evaluate_episode(env, blended, scenario=scenario,
                                  trajectory_path=policy_csv)
        baseline = evaluate_episode(env, scenario=scenario,
                                    trajectory_path=baseline_csv)
    finally:
        env.close()
    result = {
        "signature": signature,
        "policy_mwh": float(policy["farm_energy_mwh"]),
        "baseline_mwh": float(baseline["farm_energy_mwh"]),
        "gain_percent": 100.0 * (
            float(policy["farm_energy_mwh"]) / float(baseline["farm_energy_mwh"]) - 1.0),
        "policy_trajectory": str(policy_csv),
        "baseline_trajectory": str(baseline_csv),
    }
    path.write_text(json.dumps(result, indent=2))
    return result


def run_overnight(base_train, mappo_path, cpu_group, output_root,
                  *, recover_stale_attempts=False):
    """Train six angles sequentially to 40 updates, then run one interpolation test."""
    if len(cpu_group) < int(base_train["episode_workers"]):
        # A finished sweep only needs the two final evaluation episodes. Let
        # cell 2 complete those on a smaller allocation after training ends.
        finished = all(
            (Path(output_root) / f"yaw{angle}" / "selected_policy.json").is_file()
            for angle in ANGLES)
        if not finished:
            raise ValueError("The CPU allocation is smaller than the V12 worker count for training.")
    if (base_train.get("wind_mode") != "off"
            or base_train.get("action_mode") != "yaw_target"
            or base_train.get("use_recurrent_policy")):
        raise ValueError("Expected the fixed-wind V12 feedforward yaw-target setup.")
    if int(base_train["episode_length"]) * float(base_train["dt"]) != 800.0:
        raise ValueError("The interpolation scenario needs V12's 800-second episode.")
    if len(base_train["layout_d"]) != 6:
        raise ValueError("Expected six turbines.")
    selected = []
    for angle in ANGLES:
        print(f"\n=== yaw{angle}: target {TARGET_UPDATES} updates ===", flush=True)
        directory = Path(output_root) / f"yaw{angle}"
        source = None
        selected.append(_train_one(
            angle, directory, source, base_train, list(cpu_group), mappo_path,
            recover_stale=recover_stale_attempts))
    evaluation_dir = Path(output_root) / "interpolation_260_to_285"
    print("\n=== Matched 260° -> 285° interpolation test ===", flush=True)
    result = evaluate_interpolation(selected, mappo_path, evaluation_dir, base_train)
    summary = {"policies": selected, "evaluation": result,
               "output_dir": str(evaluation_dir)}
    (Path(output_root) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Interpolated policy: {result['policy_mwh']:.6f} MWh", flush=True)
    print(f"Capped local wind-seeking: {result['baseline_mwh']:.6f} MWh", flush=True)
    print(f"Gain: {result['gain_percent']:+.2f}%", flush=True)
    return summary


def plot_dashboard(output_root):
    """Four columns per angle: three training losses and fixed-wind MWh."""
    import pandas as pd
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator

    root = Path(output_root)
    figure = Figure(figsize=(18, 3.1 * len(ANGLES)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(ANGLES), 4, squeeze=False)
    panels = (
        ([f"actor{i}_policy_loss" for i in range(6)], "Actor PPO loss"),
        ([f"actor{i}_individual_value_loss" for i in range(6)], "Individual critic loss"),
        (["critic_value_loss"], "Farm critic loss"),
    )
    for row_index, angle in enumerate(ANGLES):
        manifest_path = sweeps.selected_manifest(root / f"yaw{angle}")
        training_rows = []
        validation = pd.DataFrame()
        if manifest_path is not None:
            for stage in sweeps._sweep_history(manifest_path):
                source = stage["runs"][0]
                offset = int(stage.get("previous_updates", 0))
                path = Path(source.get("run_dir", "/nonexistent")) / "training_metrics.csv"
                if path.is_file():
                    with path.open(newline="") as stream:
                        for value in csv.DictReader(stream):
                            if int(value["update_round"]) <= int(stage["update_rounds"]):
                                value["update_round"] = int(value["update_round"]) + offset
                                training_rows.append(value)
            validation = sweeps.checkpoint_profile_scores(manifest_path)
        table = (pd.DataFrame(training_rows).apply(pd.to_numeric, errors="coerce")
                 .groupby("update_round").mean(numeric_only=True)
                 if training_rows else pd.DataFrame())
        for column, (fields, title) in enumerate(panels):
            ax = axes[row_index, column]
            ax.set_title(f"yaw{angle} | {title}", fontsize=10)
            for i, field in enumerate(fields):
                if field in table:
                    ax.plot(table.index, table[field], lw=1.1,
                            label=f"T{i+1}" if len(fields) > 1 else "farm")
            if column < 2 and not table.empty:
                ax.legend(fontsize=6, ncol=3)
            ax.grid(alpha=.25)
            ax.set_xlabel("Update")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax = axes[row_index, 3]
        ax.set_title(f"yaw{angle} | fixed {angle}° greedy validation", fontsize=10)
        if not validation.empty:
            ax.plot(validation["update"], validation["energy_mwh"],
                    marker="o", markersize=3, color="#1768ac", label="Greedy policy")
            baselines = validation["baseline_mwh"].dropna()
            if not baselines.empty:
                ax.axhline(float(baselines.iloc[0]), color="#c44e52", ls="--",
                           lw=1.2, label=f"Aligned baseline {baselines.iloc[0]:.3f}")
            ax.legend(fontsize=7)
        ax.grid(alpha=.25)
        ax.set_xlabel("Update")
        ax.set_ylabel("MWh / 800 s")
        ax.set_xlim(0, TARGET_UPDATES)
        ax.set_xticks(np.arange(BLOCK_UPDATES, TARGET_UPDATES + 1, BLOCK_UPDATES))
        ax.tick_params(axis="x", labelsize=7)
    figure.suptitle("Six yaw-target specialists: training losses and matched fixed-angle validation",
                    fontsize=14)
    path = root / "training_and_validation.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=125)
    return path
