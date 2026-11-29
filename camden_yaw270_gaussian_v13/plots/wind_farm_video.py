"""Render an evaluation rollout using the actors' greedy policy to MP4."""

from pathlib import Path

from plots.plot_evaluation_states import plot_evaluation_states
from plots.plot_evaluation_energy import plot_evaluation_energy
from plots.plot_rewards import plot_evaluation_rewards
from plots.training_report import write_evaluation_state_report
from evaluate_wind_farm import evaluation_snapshot, write_evaluation_trajectory, scenario_metadata

import imageio.v2 as imageio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import csv
import json
import torch


BACKGROUND = "#101b2b"
FOREGROUND = "#e6edf5"
COLORS = ("#69b9ff", "#ffc46b", "#dd95ff", "#ff8f98", "#96d885", "#78ded5")
WIND = "#5ce0c5"


class WindFarmVideo:
    def __init__(self, fps, episode=None):
        self.fps = fps
        self.episode = episode
        self.figure = Figure(figsize=(12.8, 8), dpi=100, facecolor=BACKGROUND)
        self.canvas = FigureCanvasAgg(self.figure)

    def frame(self, env, obs, rates, times, powers):
        fig = self.figure
        fig.clear()
        turbines = env.interface.wind_farm.turbines
        count = len(turbines)
        positions = np.array([t.base_location[:2] for t in turbines])
        headings = np.array([t.get_yaw_orientation() for t in turbines])
        title = "WIND FARM  /  POLICY EVALUATION"
        if self.episode is not None:
            title += f"  /  EPISODE {self.episode}"
        fig.text(0.055, 0.94, title,
                 color=FOREGROUND, fontsize=19, weight="bold")
        fig.text(0.055, 0.90,
                 f"Time {times[-1]:.0f} / {env.episode_length * env.dt:.0f} s"
                 f"     Farm power {powers[-1] / 1e6:.2f} MW"
                 f"     Energy {env.energy_j / 3.6e9:.3f} MWh",
                 color=FOREGROUND, fontsize=12)
        scenario_id = scenario_metadata(env)["scenario_id"]
        if scenario_id:
            fig.text(0.055, 0.865, f"Wind scenario: {scenario_id}",
                     color="#a5b4c8", fontsize=8)

        farm = fig.add_axes([0.065, 0.40, 0.65, 0.44], facecolor=BACKGROUND)
        farm.set_xlim(positions[:, 0].min() - 300, positions[:, 0].max() + 300)
        farm.set_ylim(positions[:, 1].min() - 290, positions[:, 1].max() + 370)
        farm.set_aspect("equal", adjustable="box")
        farm.set_xlabel("East / x (m)", color=FOREGROUND)
        farm.set_ylabel("North / y (m)", color=FOREGROUND)
        farm.tick_params(colors=FOREGROUND, labelsize=9)
        for spine in farm.spines.values():
            spine.set_color("#35465b")
        farm.grid(color="#26364b", linewidth=0.6)

        # Meteorological angles point toward the source; flow points opposite.
        ambient_radians = np.deg2rad(env.wind_direction)
        flow = -np.array([np.sin(ambient_radians), np.cos(ambient_radians)])
        anchor = np.array([positions[:, 0].mean(), positions[:, 1].max() + 250])
        farm.annotate("", xy=anchor + flow * 135, xytext=anchor - flow * 135,
                      arrowprops={"arrowstyle": "->", "color": WIND, "lw": 3})
        farm.text(anchor[0], anchor[1] + 60,
                  f"Ambient wind: {env.wind_speed:.1f} m/s from {env.wind_direction:.1f}°",
                  ha="center", color=WIND, fontsize=11)

        for i, (position, heading, turbine) in enumerate(zip(positions, headings, turbines)):
            angle = np.deg2rad(heading)
            front = np.array([np.sin(angle), np.cos(angle)])
            span = np.array([np.cos(angle), -np.sin(angle)]) * turbine.diameter / 2
            # Top-down rotor disk projected as a line, with an upstream-facing
            # arrow to distinguish front from back even after a half turn.
            farm.plot([position[0] - span[0], position[0] + span[0]],
                      [position[1] - span[1], position[1] + span[1]],
                      color=COLORS[i % len(COLORS)], linewidth=6, solid_capstyle="round")
            farm.scatter(*position, s=70, color=FOREGROUND, zorder=5)
            farm.annotate("", xy=position + front * 135, xytext=position,
                          arrowprops={"arrowstyle": "->", "color": COLORS[i % len(COLORS)], "lw": 2})
            local_angle = np.deg2rad(obs[i, 1])
            local_flow = -np.array([np.sin(local_angle), np.cos(local_angle)])
            sensors = getattr(env, "sensor_locations", None)
            start = sensors[i, :2] if sensors is not None else position + np.array([0, -170])
            if sensors is not None:
                farm.scatter(*start, marker="x", s=25, color=WIND, zorder=6)
            farm.annotate("", xy=start + local_flow * obs[i, 0] * 12, xytext=start,
                          arrowprops={"arrowstyle": "->", "color": WIND, "lw": 2})
            farm.text(position[0], position[1] - 240,
                      (f"Turbine {i + 1}\nlocal wind {obs[i, 0]:.2f} m/s" if count > 2 else
                       f"Turbine {i + 1}  |  local wind {obs[i, 0]:.2f} m/s"),
                      color=COLORS[i % len(COLORS)], ha="center", fontsize=8.5 if count > 2 else 10,
                      va="center", linespacing=1.2)

        panel = fig.add_axes([0.765, 0.12, 0.22, 0.72])
        panel.axis("off")
        compact = count > 2
        for i in range(count):
            y = 0.97 - i * (0.86 / count)
            panel.text(0, y, f"TURBINE {i + 1}", color=COLORS[i % len(COLORS)],
                       fontsize=12 if compact else 14, weight="bold")
            panel.text(0, y - (0.035 if compact else 0.055),
                       f"Heading      {headings[i]:7.1f}°\n"
                       f"Relative yaw {obs[i, 2]:+7.1f}°\n"
                       f"Yaw rate     {rates[i]:+7.2f}°/s\n"
                       f"Local wind   {obs[i, 0]:7.2f} m/s\n"
                       f"Wind from    {obs[i, 1]:7.1f}°",
                       color=FOREGROUND, fontsize=8.5 if compact else 11, family="monospace",
                       va="top", linespacing=1.3 if compact else 1.8)
        panel.text(0, 0.0 if compact else 0.08, "Rotor bar + front-facing arrow\nGreen arrows: wind travel direction\n"
                   "Headings: clockwise from north\nYaw = wind direction - heading",
                   color="#a5b4c8", fontsize=7.5 if compact else 9, linespacing=1.3 if compact else 1.7)

        power = fig.add_axes([0.08, 0.11, 0.62, 0.21], facecolor=BACKGROUND)
        power_mw = np.asarray(powers) / 1e6
        power.plot(times, power_mw, color=WIND, linewidth=2)
        power.set_xlim(0, env.episode_length * env.dt)
        # Zoom around the observed power history rather than the full farm rating.
        # Keep a small finite range for the initial frame or constant output.
        low, high = float(power_mw.min()), float(power_mw.max())
        padding = max((high - low) * 0.12, max(abs(low), abs(high)) * 0.001, 0.001)
        power.set_ylim(max(0, low - padding), high + padding)
        power.ticklabel_format(axis="y", style="plain", useOffset=False)
        power.set_xlabel("Simulation time (s)", color=FOREGROUND)
        power.set_ylabel("Farm power (MW)", color=FOREGROUND)
        power.tick_params(colors=FOREGROUND, labelsize=9)
        power.grid(color="#26364b", linewidth=0.6)
        for spine in power.spines.values():
            spine.set_color("#35465b")
        fig.text(0.055, 0.025,
                 f"Top view • evaluation (greedy policy, no exploration) • {env.dt * self.fps:g}× simulation speed • "
                 "wake field not drawn", color="#a5b4c8", fontsize=9)
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy()


class YawOnlyVideo:
    """Fast top-down yaw view with one live global wind vector."""

    def __init__(self, fps, caption="", dpi=80):
        self.fps = float(fps)
        self.caption = caption
        self.figure = Figure(figsize=(8, 4.8), dpi=dpi, facecolor=BACKGROUND)
        self.canvas = FigureCanvasAgg(self.figure)

    def frame(self, env, obs, rates, times, powers):
        fig = self.figure
        fig.clear()
        turbines = env.interface.wind_farm.turbines
        positions = np.asarray([t.base_location[:2] for t in turbines], dtype=float)
        headings = np.asarray([t.get_yaw_orientation() for t in turbines], dtype=float)
        direction = float(env.wind_direction)
        flow_angle = np.deg2rad(direction)
        flow = -np.array([np.sin(flow_angle), np.cos(flow_angle)])
        diameter = max(float(t.diameter) for t in turbines)
        ax = fig.add_axes([.08, .13, .86, .70], facecolor=BACKGROUND)
        ax.set_xlim(positions[:, 0].min() - 1.2 * diameter,
                    positions[:, 0].max() + 1.2 * diameter)
        ax.set_ylim(positions[:, 1].min() - 1.5 * diameter,
                    positions[:, 1].max() + 2.3 * diameter)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(colors=FOREGROUND, labelsize=8)
        ax.set_xlabel("East / x (m)", color=FOREGROUND)
        ax.set_ylabel("North / y (m)", color=FOREGROUND)
        ax.grid(color="#26364b", linewidth=.6)
        for spine in ax.spines.values():
            spine.set_color("#35465b")
        anchor = np.array([positions[:, 0].mean(), positions[:, 1].max() + 1.55 * diameter])
        ax.annotate("", xy=anchor + flow * .58 * diameter,
                    xytext=anchor - flow * .58 * diameter,
                    arrowprops={"arrowstyle": "->", "color": WIND, "lw": 3})
        ax.text(anchor[0], anchor[1] + .42 * diameter,
                f"GLOBAL WIND: {env.wind_speed:.1f} m/s from {direction:.1f}°",
                color=WIND, ha="center", fontsize=9, weight="bold")
        for i, (position, heading, turbine) in enumerate(zip(positions, headings, turbines)):
            angle = np.deg2rad(heading)
            front = np.array([np.sin(angle), np.cos(angle)])
            span = np.array([np.cos(angle), -np.sin(angle)]) * turbine.diameter / 2
            color = COLORS[i % len(COLORS)]
            ax.plot([position[0] - span[0], position[0] + span[0]],
                    [position[1] - span[1], position[1] + span[1]],
                    color=color, linewidth=5, solid_capstyle="round")
            ax.annotate("", xy=position + front * .57 * diameter, xytext=position,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8})
            yaw = (direction - heading + 180.0) % 360.0 - 180.0
            ax.text(position[0], position[1] - .83 * diameter,
                    f"T{i+1}  heading {heading:.1f}°  yaw {yaw:+.1f}°",
                    color=color, fontsize=7.5, ha="center")
        fig.text(.08, .93, self.caption, color=FOREGROUND, fontsize=13, weight="bold")
        fig.text(.08, .875,
                 f"Time {times[-1]:.0f} / {env.episode_length * env.dt:.0f} s"
                 f"     Power {powers[-1]/1e6:.2f} MW"
                 f"     Energy {env.energy_j/3.6e9:.3f} MWh",
                 color=FOREGROUND, fontsize=9)
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy()


@torch.no_grad()
def record_policy_video(env, policies, output_path, fps=None, episode=None, *,
                        scenario=None, renderer=None, encoder_threads=1, frame_stride=1,
                        wind_aligned=False, wind_seeking=False):
    """Simulate every tick; render only every frame_stride ticks plus endpoints.

    Interrupted renders close the encoder and retain completed frames and traces.
    The frame CSV maps sparse video frames to full-resolution simulation ticks.
    """
    if isinstance(frame_stride, bool) or int(frame_stride) != frame_stride or frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    frame_stride = int(frame_stride)
    if fps is None:
        fps = 10.0 / (env.dt * frame_stride)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS must be positive.")
    if encoder_threads < 1:
        raise ValueError("encoder_threads must be positive")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if wind_aligned and policies is not None:
        raise ValueError("Wind-aligned rendering cannot also use learned policies")
    if wind_seeking and (wind_aligned or policies is not None):
        raise ValueError("Capped wind-seeking rendering requires no learned policies or ideal alignment.")
    actors = [] if policies is None else policies
    training_modes = [policy.actor.training for policy in actors]
    interrupted = False
    frame_ticks = []
    try:
        for policy in actors:
            policy.actor.eval()
        if not wind_aligned and not wind_seeking and len(actors) != len(env.action_space):
            raise ValueError("Expected one policy per turbine.")
        obs = (env.reset(scenario=scenario, wind_aligned=True) if wind_aligned else
               env.reset() if scenario is None else env.reset(scenario=scenario))
        observations = [obs.copy()]
        states = [np.zeros((1, policy.actor._recurrent_N, policy.actor.hidden_size), np.float32)
                  for policy in actors]
        mask = np.ones((1, 1), np.float32)
        times, powers = [0.0], [env._power]
        reward_history, energy_history = [], [0.0]
        snapshots = [evaluation_snapshot(env, obs, 0, np.zeros(len(env.action_space)))]
        renderer = WindFarmVideo(fps, episode) if renderer is None else renderer
        try:
            with imageio.get_writer(
                    output_path, format="FFMPEG", fps=fps, codec="libx264",
                    quality=8, macro_block_size=16,
                    ffmpeg_params=["-threads", str(encoder_threads), "-tune", "zerolatency",
                                   "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                                   "-g", "1", "-flush_packets", "1"]) as writer:
                writer.append_data(renderer.frame(env, obs, np.zeros(len(env.action_space)), times, powers))
                frame_ticks.append(0)
                for step in range(env.episode_length):
                    actions = None
                    if wind_seeking:
                        from evaluate_wind_farm import wind_seeking_actions
                        actions = wind_seeking_actions(
                            obs, env.dt,
                            target="local" if getattr(env, "wind_state_mode", "legacy") in
                            ("local_direct", "local_all_headings") else "global")
                    elif not wind_aligned:
                        commands = []
                        for i, policy in enumerate(actors):
                            action, states[i] = policy.act(obs[i:i + 1], states[i], mask, deterministic=True)
                            commands.append(action.detach().cpu().numpy()[0])
                        actions = np.stack(commands)
                    obs, rewards, dones, infos = env.step(actions)
                    reward_history.append(float(infos[0]["team_reward"]))
                    energy_history.append(float(infos[0]["episode_energy_j"]))
                    observations.append(obs.copy())
                    times.append((step + 1) * env.dt)
                    powers.append(infos[0]["farm_power_w"])
                    rates = [item["yaw_rate_deg_s"] for item in infos]
                    commanded_rates = (env.controller.rates.reshape(-1, 1)
                                       if getattr(env, "action_mode", "yaw_rate") == "yaw_target"
                                       else actions)
                    snapshots.append(evaluation_snapshot(env, obs, step + 1, rates,
                                                         infos, commanded_rates))
                    if ((step + 1) % frame_stride == 0 or np.all(dones)
                            or step + 1 == env.episode_length):
                        writer.append_data(renderer.frame(env, obs, rates, times, powers))
                        frame_ticks.append(step + 1)
                    if np.all(dones):
                        break
        except KeyboardInterrupt:
            interrupted = True
            print(f"Interrupted: preserved {len(frame_ticks)} completed frames in {output_path}", flush=True)
            if not frame_ticks:
                raise
        write_evaluation_trajectory(output_path.with_name(output_path.stem + "_steps.csv"), snapshots)
        with output_path.with_name(output_path.stem + "_frames.csv").open("w", newline="") as stream:
            writer_csv = csv.DictWriter(stream, fieldnames=["frame", "tick", "time_s"])
            writer_csv.writeheader()
            writer_csv.writerows({"frame": i, "tick": tick, "time_s": tick*env.dt}
                                 for i, tick in enumerate(frame_ticks))
        output_path.with_name(output_path.stem + "_status.json").write_text(json.dumps({
            "interrupted": interrupted, "completed_steps": len(times)-1,
            "episode_length": env.episode_length, "frames": len(frame_ticks),
            "frame_stride": frame_stride, "fps": fps}, indent=2))
        plot_evaluation_states(times, observations, output_path.parent, episode)
        if episode is not None:
            plot_evaluation_rewards(times[1:], reward_history, output_path.parent, episode)
            plot_evaluation_energy(times, energy_history, output_path.parent, episode)
            write_evaluation_state_report(output_path.parent)
        return output_path
    finally:
        for policy, training in zip(actors, training_modes):
            policy.actor.train(training)
