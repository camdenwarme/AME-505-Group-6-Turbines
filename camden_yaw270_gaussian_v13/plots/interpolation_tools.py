"""Compare two saved yaw-rate specialists on one replayable direction ramp."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def checkpoint_fingerprint(models):
    """Hash actor weights so cached energy/movie outputs name an exact policy."""
    models = Path(models)
    actors = [models / f"actor_agent{i}.pt" for i in range(6)]
    missing = [str(path) for path in actors if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing actor weights: " + ", ".join(missing))
    return hashlib.sha256(b"".join(
        hashlib.sha256(path.read_bytes()).digest() for path in actors)).hexdigest()[:16]


def ramp_scenario():
    """8 m/s, 270 -> 260 degrees in 400 s, then back in another 400 s."""
    from wind_profiles import WindScenario
    return WindScenario(times_s=[0.0, 400.0, 800.0],
                        speeds_m_s=[8.0, 8.0, 8.0],
                        directions_deg=[270.0, 260.0, 270.0],
                        mode="direction", master_seed=0, episode_seed=0,
                        episode_id=0, stream_id=1, environment_id=0)


class _BlendedPolicy:
    """Blend greedy yaw rates at the observed ambient direction."""

    def __init__(self, policy_260, policy_270):
        self.policy_260 = policy_260
        self.policy_270 = policy_270
        self.actor = policy_260.actor

    def act(self, obs, states, masks, deterministic=True):
        if not deterministic:
            raise ValueError("This comparison uses deterministic specialist actions.")
        # Actor observation index 4 is the global meteorological wind-from angle.
        direction = float(obs[0, 4])
        weight_260 = float(np.clip((270.0 - direction) / 10.0, 0.0, 1.0))
        action_260, next_states = self.policy_260.act(
            obs, states, masks, deterministic=True)
        action_270, _ = self.policy_270.act(
            obs, states, masks, deterministic=True)
        return weight_260 * action_260 + (1.0 - weight_260) * action_270, next_states


def evaluate_interpolation(models_260, models_270, mappo_path, output_dir):
    """Run one matched pair of OFF episodes, then cache trajectories and MWh."""
    from plots.notebook_tools import checkpoint_settings, load_actors
    from wind_farm_env import WindFarmEnv
    from evaluate_wind_farm import evaluate_episode

    models_260, models_270 = Path(models_260), Path(models_270)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    signature = {
        "models_260": str(models_260.resolve()),
        "models_270": str(models_270.resolve()),
        "actors_260": checkpoint_fingerprint(models_260),
        "actors_270": checkpoint_fingerprint(models_270),
        "scenario": ramp_scenario().to_dict(),
        "controller": "linear_greedy_yaw_rate_blend_v1",
        "baseline": "local_wind_seeking_capped_0.597_deg_s",
    }
    cache = output_dir / "results.json"
    policy_csv = output_dir / "interpolated_policy.csv"
    baseline_csv = output_dir / "baseline.csv"
    if cache.is_file() and policy_csv.is_file() and baseline_csv.is_file():
        saved = json.loads(cache.read_text())
        if saved.get("signature") == signature:
            return saved

    _, config_260, metadata_260, layout_260 = checkpoint_settings(models_260)
    _, config_270, metadata_270, layout_270 = checkpoint_settings(models_270)
    if not np.allclose(layout_260, layout_270):
        raise ValueError("The two checkpoints use different layouts.")
    for name, saved, meta in (("260", config_260, metadata_260),
                              ("270", config_270, metadata_270)):
        if saved.get("use_recurrent_policy") or saved.get("use_naive_recurrent_policy"):
            raise ValueError(f"The {name} specialist must be feedforward.")
        if saved.get("action_mode", "yaw_rate") != "yaw_rate" or (
                meta or {}).get("action_mode", "yaw_rate") != "yaw_rate":
            raise ValueError(f"The {name} specialist must command yaw rates.")
        if saved.get("wind_state_mode") != "local_all_headings":
            raise ValueError(f"The {name} specialist has incompatible observations.")
    if any(config_260.get(key) != config_270.get(key) for key in
           ("dt", "rotor_diameter_m", "upstream_distance_m")):
        raise ValueError("The specialists use different simulator geometry or timing.")
    if float(config_260["dt"]) != 4.0:
        raise ValueError("This 800-second test expects the specialists' 4-second timestep.")

    env = WindFarmEnv(episode_length=200, dt=4.0, layout=layout_260,
                      wind_speed=8.0, wind_direction=270.0,
                      upstream_distance_m=float(config_260["upstream_distance_m"]),
                      rotor_diameter_m=float(config_260["rotor_diameter_m"]),
                      wind_state_mode="local_all_headings", action_mode="yaw_rate")
    try:
        policies_260, _ = load_actors(models_260, env, mappo_path)
        policies_270, _ = load_actors(models_270, env, mappo_path)
        policies = [_BlendedPolicy(a, b)
                    for a, b in zip(policies_260, policies_270)]
        scenario = ramp_scenario()
        policy = evaluate_episode(env, policies, scenario=scenario,
                                  trajectory_path=policy_csv)
        baseline = evaluate_episode(env, scenario=scenario,
                                    trajectory_path=baseline_csv)
    finally:
        env.close()
    result = {"signature": signature,
              "policy_mwh": policy["farm_energy_mwh"],
              "baseline_mwh": baseline["farm_energy_mwh"],
              "gain_percent": 100.0 * (
                  policy["farm_energy_mwh"] / baseline["farm_energy_mwh"] - 1.0),
              "policy_trajectory": str(policy_csv),
              "baseline_trajectory": str(baseline_csv)}
    cache.write_text(json.dumps(result, indent=2))
    return result


def render_yaw_movie(result, output_path, *, frame_stride=2, fps=12):
    """Draw both saved trajectories on one canvas without rerunning OFF."""
    import imageio.v2 as imageio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if frame_stride < 1 or int(frame_stride) != frame_stride:
        raise ValueError("frame_stride must be a positive integer.")
    with Path(result["policy_trajectory"]).open(newline="") as stream:
        policy = list(csv.DictReader(stream))
    with Path(result["baseline_trajectory"]).open(newline="") as stream:
        baseline = list(csv.DictReader(stream))
    if len(policy) != len(baseline) or any(
            a["time_s"] != b["time_s"] or a["scenario_id"] != b["scenario_id"]
            for a, b in zip(policy, baseline)):
        raise ValueError("The policy and baseline trajectories do not match.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = list(range(0, len(policy), int(frame_stride)))
    if frames[-1] != len(policy) - 1:
        frames.append(len(policy) - 1)
    figure = Figure(figsize=(12, 4.6), dpi=90, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    with imageio.get_writer(
            output_path, format="FFMPEG", fps=fps, codec="libx264",
            quality=7, macro_block_size=16,
            ffmpeg_params=["-threads", "1"]) as writer:
        for tick in frames:
            figure.clear()
            for side, (rows, title) in enumerate(
                    ((policy, "INTERPOLATED RL POLICY"),
                     (baseline, "CAPPED LOCAL WIND-SEEKING BASELINE"))):
                row = rows[tick]
                ax = figure.add_subplot(1, 2, side + 1)
                ax.set_xlim(-180, 1180)
                ax.set_ylim(-370, 410)
                ax.set_aspect("equal", adjustable="box")
                ax.grid(alpha=0.2)
                ax.set_title(f"{title}\n{float(row['farm_energy_j']) / 3.6e9:.3f} MWh")
                for i in range(6):
                    center = np.array([float(row[f"turbine{i}_x_m"]),
                                       float(row[f"turbine{i}_y_m"])])
                    heading = np.deg2rad(float(row[f"turbine{i}_heading_deg"]))
                    front = np.array([np.sin(heading), np.cos(heading)])
                    span = np.array([np.cos(heading), -np.sin(heading)]) * 65.0
                    ax.plot([center[0] - span[0], center[0] + span[0]],
                            [center[1] - span[1], center[1] + span[1]],
                            lw=5, solid_capstyle="round", color=f"C{i}")
                    ax.annotate("", xy=center + 95.0 * front, xytext=center,
                                arrowprops=dict(arrowstyle="->", color=f"C{i}", lw=1.6))
                    ax.text(center[0], center[1] - 100, str(i + 1),
                            ha="center", fontsize=8)
                direction = float(row["ambient_wind_direction_deg"])
                flow = -np.array([np.sin(np.deg2rad(direction)),
                                  np.cos(np.deg2rad(direction))])
                origin = np.array([400.0, 315.0])
                ax.annotate("", xy=origin + flow * 180.0, xytext=origin,
                            arrowprops=dict(arrowstyle="->", color="teal", lw=3))
                ax.text(580, 305, f"Wind from {direction:.1f}°", color="teal")
                ax.set_xlabel("East (m)")
                if side == 0:
                    ax.set_ylabel("North (m)")
            figure.suptitle(f"8 m/s wind  |  t = {float(policy[tick]['time_s']):.0f} / 800 s")
            canvas.draw()
            writer.append_data(np.asarray(canvas.buffer_rgba())[:, :, :3].copy())
    return output_path
