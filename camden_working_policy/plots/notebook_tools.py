"""Checkpoint inspection and optional training for the three-cell notebook."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

ROOT = Path(__file__).resolve().parents[1]


def bootstrap_mappo(path):
    path = Path(path).expanduser().resolve()
    if not (path / "config.py").is_file():
        raise FileNotFoundError(f"MAPPO source not found at {path}")
    loaded = sys.modules.get("config")
    if loaded is not None and Path(loaded.__file__).resolve() != path / "config.py":
        raise RuntimeError("A different MAPPO config is loaded. Restart the kernel.")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def checkpoint_settings(checkpoint, layout_override=None):
    checkpoint = Path(checkpoint).expanduser().resolve()
    directory = checkpoint / "models" if (checkpoint / "models").is_dir() else checkpoint
    config_path = directory.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Keep config.json alongside the models directory: {config_path}")
    config = json.loads(config_path.read_text())
    metadata_path = directory / "checkpoint_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    actors = sorted(directory.glob("actor_agent*.pt"))
    count = len(actors)
    if not count or any(not (directory / f"actor_agent{i}.pt").is_file() for i in range(count)):
        raise ValueError("Expected contiguous actor_agent0.pt, actor_agent1.pt, ...")
    if config.get("num_agents", count) != count:
        raise ValueError("Actor count disagrees with config.json")
    if metadata and metadata.get("num_agents", count) != count:
        raise ValueError("Actor count disagrees with checkpoint metadata")
    saved_layout = (metadata or {}).get("layout_d", config.get("layout_d"))
    layout = layout_override if layout_override is not None else saved_layout
    if layout is None:
        raise ValueError("This older checkpoint has no saved layout. Set CHECKPOINT_LAYOUT_D explicitly in cell 1.")
    if len(layout) != count:
        raise ValueError(f"Checkpoint has {count} actors but the selected layout has {len(layout)} turbines")
    if saved_layout is not None and layout_override is not None:
        import numpy as np
        def xyz(value):
            value = np.asarray(value, dtype=float)
            return np.pad(value, ((0, 0), (0, 3-value.shape[1])))
        if not np.allclose(xyz(saved_layout), xyz(layout_override), atol=1e-9, rtol=0):
            raise ValueError("Layout override differs from the checkpoint's recorded layout")
    return directory, config, metadata, layout


def load_actors(checkpoint, env, mappo_path, *, legacy_action_head="gaussian"):
    """Restore actors only, with strict tensor checks; never restore/update critics."""
    import numpy as np
    import torch
    bootstrap_mappo(mappo_path)
    from config import get_config
    from algorithms.algorithm.r_actor_critic import R_Actor
    from bounded_action_head import install_bounded_action_head
    directory, saved, metadata, _ = checkpoint_settings(checkpoint, env.layout_d.tolist())
    schema = getattr(env, "observation_schema", None)
    if schema and (metadata or {}).get("observation_schema") != schema:
        raise ValueError("This checkpoint uses the old actor observations. Start fresh v2 training for the upstream-point/global-wind state.")
    if schema and not np.isclose(float((metadata or {}).get("upstream_distance_m", -1)),
                                 env.upstream_distance_m):
        raise ValueError("Sensor distance differs from the checkpoint's training settings.")
    env_action_mode = getattr(env, "action_mode", "yaw_rate")
    config_action_mode = saved.get("action_mode", "yaw_rate")
    if config_action_mode != env_action_mode:
        raise ValueError("Checkpoint config and evaluation environment use different yaw action modes.")
    if metadata and metadata.get("action_mode", "yaw_rate") != env_action_mode:
        # ProcessVecEnv omitted action_mode from its worker snapshot, so V12/V13
        # yaw-target checkpoints recorded the proxy's yaw_rate fallback. Their
        # saved training config contains the action mode actually used by OFF.
        legacy_proxy_label = (metadata.get("action_mode") == "yaw_rate"
                              and config_action_mode == "yaw_target"
                              and metadata.get("format_version") == 7)
        if not legacy_proxy_label:
            raise ValueError("Checkpoint and evaluation environment use different yaw action modes.")
    options = vars(get_config().parse_args([]))
    options.update(saved)
    args = SimpleNamespace(**options)
    if metadata is None:
        if legacy_action_head not in ("gaussian", "tanh_squashed_gaussian"):
            raise ValueError("Choose the documented legacy action head explicitly")
        head = legacy_action_head
        warnings.warn("Legacy checkpoint: original observation semantics are not recorded. "
                      "This evaluates its actors with CURRENT WindFarmEnv observations; "
                      "it does not reproduce the historical training environment.", stacklevel=2)
    else:
        head = metadata.get("action_head")
        if head != "tanh_squashed_gaussian":
            raise ValueError(f"Unsupported checkpoint action head: {head}")
    policies = []
    for i in range(env.num_agents):
        actor = R_Actor(args, env.observation_space[i], env.action_space[i], device=torch.device("cpu"))
        policy = SimpleNamespace(actor=actor)
        if head == "tanh_squashed_gaussian":
            install_bounded_action_head(policy, env.action_space[i])
        actor.load_state_dict(torch.load(directory / f"actor_agent{i}.pt",
                                        map_location="cpu", weights_only=True), strict=True)
        actor.eval()
        def act(obs, states, masks, deterministic=True, actor=actor):
            with torch.no_grad():
                action, _, state = actor(obs, states, masks, deterministic=deterministic)
            return action, state
        policy.act = act
        policies.append(policy)
    return policies, {"models": str(directory), "action_head": head,
                      "legacy_checkpoint": metadata is None, "saved_config": saved,
                      "observation_mode": "current WindFarmEnv; no observation/reward modifications"}


def train_from_settings(settings, mappo_path):
    """Launch fresh synchronous parallel training in a separate process."""
    import uuid
    experiment = settings.get("experiment_name", "notebook") + "_" + uuid.uuid4().hex[:8]
    allowed = {"episode_length", "num_env_steps", "dt", "wind_mode", "wind_state_mode", "rotor_diameter_m", "wind_speed",
               "wind_direction", "wind_seed", "eval_wind_seed", "wind_speed_min",
               "wind_speed_max", "wind_direction_half_width", "wind_knot_interval",
               "seed", "lr", "critic_lr", "ppo_epoch", "hidden_size", "layer_N",
               "gamma", "gae_lambda", "entropy_coef", "team_reward_weight",
               "numeric_eval_interval", "n_training_threads", "episode_workers", "threads_per_worker", "log_rollout_steps"}
    hyphenated = {"dt", "wind_mode", "wind_state_mode", "rotor_diameter_m", "wind_speed", "wind_direction", "wind_seed",
                  "eval_wind_seed", "wind_speed_min", "wind_speed_max",
                  "wind_direction_half_width", "wind_knot_interval",
                  "team_reward_weight", "numeric_eval_interval", "episode_workers", "threads_per_worker", "log_rollout_steps"}
    options = {key: value for key, value in settings.items() if key in allowed}
    workers = int(settings.get("episode_workers", 1))
    if workers < 1 or int(settings.get("threads_per_worker", 1)) < 1:
        raise ValueError("Workers and threads_per_worker must be positive")
    if int(options.get("num_env_steps", 20000)) % (int(options.get("episode_length", 200)) * workers):
        raise ValueError("num_env_steps must be divisible by episode_length * episode_workers")
    command = [sys.executable, "-u", str(ROOT / "train_mappo.py"),
               "--mappo-path", str(Path(mappo_path).resolve()), "--no-video",
               "--experiment_name", experiment]
    for key, value in options.items():
        flag = key.replace("_", "-") if key in hyphenated else key
        if isinstance(value, bool):
            command += ["--" + flag if value else "--no-" + flag]
        else:
            command += ["--" + flag, str(value)]
    layout = settings.get("layout_d")
    runs = ROOT / "rl_runs/notebook_inputs"
    runs.mkdir(parents=True, exist_ok=True)
    if layout is not None:
        path = runs / f"{experiment}_layout.json"
        path.write_text(json.dumps(layout))
        command += ["--layout-file", str(path)]
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(settings.get("threads_per_worker", 1))
    print(f"Starting fresh training with {workers} simulator workers, "
          f"{settings.get('n_training_threads', 2)} PyTorch threads.", flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)
    choices = sorted((ROOT / "rl_runs/mappo" / experiment).glob("*/models"))
    if len(choices) != 1:
        raise RuntimeError("Training ended without a uniquely identifiable models directory")
    return choices[0]


def render_checkpoint(checkpoint, mappo_path, wind, movie, *, layout_override=None,
                      legacy_action_head="gaussian", wind_aligned=False,
                      wind_seeking=False):
    import numpy as np
    import torch
    import importlib.util
    missing = [name for name in ("gym", "floris", "imageio_ffmpeg")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Missing movie dependencies: " + ", ".join(missing) +
                           f". Install into this kernel: {sys.executable} -m pip install -r "
                           f"'{ROOT / 'requirements-notebook.txt'}'. "
                           "Package downloads require a network-enabled node.")
    if wind_aligned and wind_seeking:
        raise ValueError("Select one baseline controller.")
    if wind_aligned:
        import importlib
        sys.modules["fdynsim"] = importlib.import_module("legacy.fdynsim")
        from wind_farm_env_jack import WindFarmEnv
    else:
        from wind_farm_env import WindFarmEnv
    from wind_profiles import WindScenario, WindProfileConfig, make_wind_scenario
    from plots.wind_farm_video import YawOnlyVideo, record_policy_video
    from plots.wake_video import WakeVideo
    directory, saved, metadata, layout = checkpoint_settings(checkpoint, layout_override)
    dt = float(wind.get("dt", saved.get("dt", 4.0)))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if wind.get("source") == "training_evaluation":
        profile = directory.parent / "evaluation_wind_scenario.json"
        if not profile.is_file():
            raise FileNotFoundError(f"Saved training-evaluation wind profile not found: {profile}")
        scenario = WindScenario.from_dict(json.loads(profile.read_text()))
    elif "format_version" in wind:
        scenario = WindScenario.from_dict({k: v for k, v in wind.items() if k != "dt"})
    elif "times_s" in wind:
        # Preserve explicit knot inputs for diagnostic/replay use.
        scenario = WindScenario(times_s=wind["times_s"], speeds_m_s=wind["speeds_m_s"],
                                directions_deg=np.rad2deg(np.unwrap(np.deg2rad(wind["directions_deg"]))),
                                mode=wind.get("mode", "both"), stream_id=1)
    else:
        # Same generator/distribution as training and held-out checkpoint evaluation.
        settings = WindProfileConfig(
            mode=wind.get("mode", saved.get("wind_mode", "both")),
            seed=int(wind.get("seed", saved.get("eval_wind_seed", saved.get("seed", 1)))),
            speed_min=float(wind.get("speed_min", saved.get("wind_speed_min", 6.0))),
            speed_max=float(wind.get("speed_max", saved.get("wind_speed_max", 10.0))),
            direction_half_width=float(wind.get("direction_half_width", saved.get("wind_direction_half_width", 15.0))),
            knot_interval_s=float(wind.get("knot_interval_s", saved.get("wind_knot_interval", 120.0))))
        duration = float(wind.get("duration_s", saved.get("episode_length", 200)*dt))
        scenario = make_wind_scenario(
            settings, duration,
            float(wind.get("base_speed", saved.get("wind_speed", 8.0))),
            float(wind.get("base_direction", saved.get("wind_direction", 270.0))),
            episode_id=int(wind.get("episode_id", 1)),
            stream_id=int(wind.get("stream_id", 1)),
            environment_id=int(wind.get("environment_id", 0)))
    intervals = scenario.duration_s / dt
    if scenario.times_s[0] != 0 or not np.isclose(intervals, round(intervals)):
        raise ValueError("Wind must start at t=0 and end at an integer multiple of dt")
    output_dir = Path(movie["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "checkpoint.mp4"
    status_path = output_dir / "checkpoint_status.json"
    trajectory_path = output_dir / "checkpoint_steps.csv"
    frames_path = output_dir / "checkpoint_frames.csv"
    inspection_path = output_dir / "inspection.json"
    wind_path = output_dir / "test_wind.json"
    if all(path.is_file() for path in (video_path, status_path, trajectory_path,
                                       frames_path, inspection_path, wind_path)):
        status = json.loads(status_path.read_text())
        inspection = json.loads(inspection_path.read_text())
        if (not status.get("interrupted")
                and status.get("completed_steps") == int(round(intervals))
                and status.get("episode_length") == int(round(intervals))
                and status.get("frame_stride") == int(movie.get("frame_stride", 1))
                and np.isclose(status.get("fps", 0), float(movie.get("fps", 8)))
                and inspection.get("renderer") == movie
                and inspection.get("checkpoint_metadata") == metadata
                and json.loads(wind_path.read_text()) == scenario.to_dict()):
            diagnostics = plot_directions(trajectory_path, output_dir / "wind_and_heading.png")
            return {"video": video_path, "trajectory": trajectory_path,
                    "diagnostics": diagnostics, "provenance": inspection_path}
    (output_dir / "test_wind.json").write_text(json.dumps(scenario.to_dict(), indent=2))
    env = WindFarmEnv(episode_length=int(round(intervals)), dt=dt, layout=layout,
                      wind_speed=float(scenario.speeds_m_s[0]),
                      wind_direction=float(scenario.directions_deg[0]),
                      **({} if wind_aligned else
                         {"upstream_distance_m": saved.get("upstream_distance_m", 50.0),
                          "wind_state_mode": saved.get("wind_state_mode", "legacy"),
                          "rotor_diameter_m": saved.get("rotor_diameter_m", 198.0),
                          "action_mode": ("yaw_rate" if wind_seeking else saved.get("action_mode", "yaw_rate"))}))
    try:
        if wind_aligned or wind_seeking:
            policies = None
            provenance = {"models": str(directory),
                          "controller": ("local_wind_seeking_capped_0.597_deg_s" if env.wind_state_mode in ("local_direct", "local_all_headings")
                                         else "global_wind_seeking_capped_0.597_deg_s") if wind_seeking else "ideal_wind_aligned",
                          "saved_config": saved, "legacy_checkpoint": False}
        else:
            policies, provenance = load_actors(directory, env, mappo_path,
                                              legacy_action_head=legacy_action_head)
        yaw_only = movie.get("renderer") == "yaw_only"
        provenance.update(layout_d=env.layout_d.tolist(), dt=dt,
                          episode_length=env.episode_length,
                          wake_field=("not rendered" if yaw_only else
                                      "independent steady FLORIS snapshot, NOT the transient FLORIDyn field"),
                          checkpoint_metadata=metadata, renderer=movie)
        (output_dir / "inspection.json").write_text(json.dumps(provenance, indent=2, default=str))
        caption = movie.get("caption", ("LOCAL WIND-SEEKING BASELINE" if env.wind_state_mode in ("local_direct", "local_all_headings")
                                        else "GLOBAL WIND-SEEKING BASELINE") if wind_seeking else
                            "WIND-ALIGNED BASELINE" if wind_aligned else
                            "Legacy actors / current environment" if metadata is None else "TRAINED POLICY")
        if yaw_only:
            renderer = YawOnlyVideo(float(movie.get("fps", 12)), caption=caption,
                                    dpi=float(movie.get("dpi", 80)))
        else:
            renderer = WakeVideo(float(movie.get("fps", 8)),
                                 resolution=movie.get("resolution", [100, 60]),
                                 wake_every=int(movie.get("wake_every", 1)),
                                 show_ops=movie.get("show_observation_points", True),
                                 max_speed=max(scenario.speeds_m_s)*1.05,
                                 caption=caption, dpi=float(movie.get("dpi", 100)))
        path = record_policy_video(env, policies, output_dir / "checkpoint.mp4",
                                   fps=renderer.fps, scenario=scenario, renderer=renderer,
                                   encoder_threads=int(movie.get("encoder_threads", 1)),
                                   frame_stride=int(movie.get("frame_stride", 1)),
                                   wind_aligned=wind_aligned, wind_seeking=wind_seeking)
    finally:
        env.close()
    csv = path.with_name(path.stem + "_steps.csv")
    diagnostics = plot_directions(csv, output_dir / "wind_and_heading.png")
    return {"video": path, "trajectory": csv, "diagnostics": diagnostics,
            "provenance": output_dir / "inspection.json"}


def plot_directions(csv_path, output):
    import numpy as np
    import pandas as pd
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    data = pd.read_csv(csv_path)
    agents = sorted(int(name[len("turbine"):-len("_heading_deg")])
                    for name in data.columns if name.startswith("turbine") and name.endswith("_heading_deg"))
    fig = Figure(figsize=(12, 3*len(agents)), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(agents), 2, squeeze=False)
    for row, agent in enumerate(agents):
        heading = data[f"turbine{agent}_heading_deg"].to_numpy()
        local = data[f"turbine{agent}_local_wind_direction_deg"].to_numpy()
        ambient = data["ambient_wind_direction_deg"].to_numpy()
        yaw = (local-heading+180)%360-180
        # Use a common heading branch so full turns remain visible.
        heading = np.rad2deg(np.unwrap(np.deg2rad(heading)))
        reference = heading[0]
        for values, label in ((heading, "Rotor heading"), (local, "Observed wind FROM"),
                              (ambient, "Ambient wind FROM")):
            angle = np.rad2deg(np.unwrap(np.deg2rad(values)))
            angle += 360*round((reference-angle[0])/360)
            axes[row, 0].plot(data.time_s, angle, label=label)
        axes[row, 0].set(title=f"Turbine {agent+1}: directions", ylabel="Degrees (unwrapped)")
        axes[row, 1].plot(data.time_s, yaw)
        axes[row, 1].axhline(0, color="gray", linewidth=.6)
        axes[row, 1].set(title=f"Turbine {agent+1}: observed relative yaw", ylabel="Degrees", ylim=(-180,180))
        for ax in axes[row]:
            ax.set_xlabel("Time (s)")
            ax.grid(alpha=.25)
        axes[row, 0].legend(fontsize=8)
    fig.savefig(output, dpi=130)
    return Path(output)


def _compare_energy_worker(kind, checkpoint, mappo_path, scenario_data, env_options):
    """One controller in its own process; no rendering or training."""
    from contextlib import redirect_stdout, redirect_stderr
    import io
    import importlib
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from wind_profiles import WindScenario
        scenario = WindScenario.from_dict(scenario_data)
        if kind in ("policy", "wind_seeking_capped"):
            import torch
            torch.set_num_threads(1)
            from wind_farm_env import WindFarmEnv
        else:
            # Compatibility for the uploaded file's pre-cleanup path import.
            sys.modules["fdynsim"] = importlib.import_module("legacy.fdynsim")
            from wind_farm_env_jack import WindFarmEnv
        options = dict(env_options)
        if kind in ("policy", "wind_seeking_capped"):
            _, saved, _, _ = checkpoint_settings(checkpoint)
            options["upstream_distance_m"] = saved.get("upstream_distance_m", 50.0)
            options["wind_state_mode"] = saved.get("wind_state_mode", "legacy")
            options["rotor_diameter_m"] = saved.get("rotor_diameter_m", 198.0)
            options["action_mode"] = (saved.get("action_mode", "yaw_rate")
                                      if kind == "policy" else "yaw_rate")
        env = WindFarmEnv(**options)
        try:
            if kind == "policy":
                from evaluate_wind_farm import evaluate_episode
                policies, _ = load_actors(checkpoint, env, mappo_path)
                return evaluate_episode(env, policies, scenario=scenario)["farm_energy_mwh"]
            if kind == "wind_seeking_capped":
                from evaluate_wind_farm import wind_seeking_actions
                obs = env.reset(scenario=scenario)
                for _ in range(env.episode_length):
                    obs, _, dones, infos = env.step(wind_seeking_actions(
                        obs, env.dt, target="local" if env.wind_state_mode in ("local_direct", "local_all_headings") else "global"))
                    if all(dones):
                        break
                return float(infos[0]["episode_energy_j"]) / 3.6e9
            env.reset(scenario=scenario, wind_aligned=True)
            for _ in range(env.episode_length):
                _, _, dones, infos = env.step(None)
                if all(dones):
                    break
            return float(infos[0]["episode_energy_j"]) / 3.6e9
        finally:
            env.close()


def compare_policy_baseline(checkpoint, mappo_path, *, direction_mid=270.,
                            direction_half_width=15., speed_mid=8.,
                            speed_half_width=2., seed=456, episode_id=3,
                            knot_interval_s=120., duration_s=800., dt=4.):
    """Generate one shared profile and evaluate both controllers concurrently."""
    import numpy as np
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from parallel_env import _thread_limits
    from wind_profiles import WindProfileConfig, make_wind_scenario
    if not np.isfinite([speed_mid, speed_half_width, direction_mid,
                        direction_half_width, duration_s, dt]).all():
        raise ValueError("Wind settings, duration and dt must be finite")
    if speed_half_width < 0 or direction_half_width < 0:
        raise ValueError("Half-widths must be nonnegative; zero gives constant wind")
    if dt <= 0 or duration_s <= 0 or not np.isclose(duration_s / dt, round(duration_s / dt)):
        raise ValueError("duration_s must be a positive integer multiple of dt")
    directory, saved, metadata, layout = checkpoint_settings(checkpoint)
    settings = WindProfileConfig(mode="both", seed=seed,
        speed_min=speed_mid-speed_half_width, speed_max=speed_mid+speed_half_width,
        direction_half_width=direction_half_width, knot_interval_s=knot_interval_s)
    scenario = make_wind_scenario(settings, duration_s, speed_mid, direction_mid,
                                 episode_id, stream_id=1, environment_id=0)
    options = dict(episode_length=int(round(duration_s/dt)), dt=dt, layout=layout,
                   wind_speed=speed_mid, wind_direction=direction_mid)
    with _thread_limits(1):
        pool = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))
        try:
            futures = [pool.submit(_compare_energy_worker, kind, str(directory),
                                   str(Path(mappo_path).resolve()), scenario.to_dict(), options)
                       for kind in ("policy", "baseline")]
            policy, baseline = [future.result() for future in futures]
        except BaseException:
            # Python 3.11 lacks terminate_workers(); avoid orphaned simulations
            # when the user interrupts the notebook.
            for process in list(pool._processes.values()):
                if process.is_alive():
                    process.terminate()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    return {"policy_mwh": float(policy), "baseline_mwh": float(baseline),
            "scenario": scenario.to_dict(), "models": str(directory), "dt": float(dt)}


def _comparison_movie_worker(kind, checkpoint, mappo_path, wind, movie):
    from contextlib import redirect_stdout, redirect_stderr
    import io
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        import torch
        torch.set_num_threads(1)
        result = render_checkpoint(checkpoint, mappo_path, wind, movie,
                                   wind_aligned=(kind == "baseline"),
                                   wind_seeking=(kind == "wind_seeking_capped"))
    return {key: str(value) for key, value in result.items()}


def render_policy_baseline_movies(checkpoint, mappo_path, comparison, movie,
                                  baseline_kind="baseline"):
    """Render the two controllers on cell 3's exact realized wind, then join frames."""
    import csv
    import json
    import multiprocessing as mp
    import numpy as np
    import imageio.v2 as imageio
    from concurrent.futures import ProcessPoolExecutor
    from parallel_env import _thread_limits
    comparison = dict(comparison)
    if baseline_kind not in ("baseline", "wind_seeking_capped"):
        raise ValueError("baseline_kind must be baseline or wind_seeking_capped.")
    if "scenario" not in comparison:
        raise ValueError("Run comparison cell 3 before making movies.")
    checkpoint = comparison.get("models", str(Path(checkpoint).resolve()))
    dt = float(comparison.get("dt", 4.0))
    wind = {**comparison["scenario"], "dt": dt}
    output = Path(movie["output_dir"]).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenario_path = output / "comparison_wind.json"
    scenario_path.write_text(json.dumps(comparison["scenario"], indent=2))
    _, saved, _, _ = checkpoint_settings(checkpoint)
    seeking_caption = ("LOCAL WIND-SEEKING BASELINE" if saved.get("wind_state_mode") in ("local_direct", "local_all_headings")
                       else "GLOBAL WIND-SEEKING BASELINE")
    with _thread_limits(1):
        pool = ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"))
        try:
            futures = []
            for kind, caption in (("policy", "TRAINED POLICY"),
                                  (baseline_kind, seeking_caption if baseline_kind == "wind_seeking_capped"
                                   else "WIND-ALIGNED BASELINE")):
                options = {**movie, "output_dir": str(output / kind), "caption": caption}
                futures.append(pool.submit(_comparison_movie_worker, kind, str(checkpoint),
                                           str(Path(mappo_path).resolve()), wind, options))
            results = [future.result() for future in futures]
        except BaseException:
            for process in list((pool._processes or {}).values()):
                if process.is_alive():
                    process.terminate()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    paths = [Path(result["video"]) for result in results]
    mappings = []
    for path in paths:
        with path.with_name(path.stem + "_frames.csv").open() as stream:
            mappings.append(list(csv.DictReader(stream)))
    if mappings[0] != mappings[1]:
        raise RuntimeError("The movies ended at different ticks; individual partial movies were retained.")
    for kind, result, key in zip(("policy", baseline_kind), results, ("policy_mwh", "baseline_mwh")):
        directory = Path(result["video"]).parent
        if json.loads((directory / "test_wind.json").read_text()) != comparison["scenario"]:
            raise RuntimeError("Movie wind differs from cell 3's wind.")
        with Path(result["trajectory"]).open() as stream:
            rows = list(csv.DictReader(stream))
        if float(rows[-1]["time_s"]) != float(comparison["scenario"]["times_s"][-1]):
            raise RuntimeError("A movie was interrupted; its partial output was retained.")
        energy = float(rows[-1]["farm_energy_j"])/3.6e9
        if key in comparison and not np.isclose(energy, comparison[key], rtol=1e-7, atol=1e-8):
            raise RuntimeError(f"{kind} movie energy differs from cell 3. Check whether the model files changed.")
        comparison[key] = float(energy)
    combined = output / "comparison.mp4"
    fps = float(movie.get("fps", .8))
    with imageio.get_reader(paths[0], input_params=["-threads", "1"]) as left, \
         imageio.get_reader(paths[1], input_params=["-threads", "1"]) as right, \
         imageio.get_writer(combined, format="FFMPEG", fps=fps, codec="libx264",
                            quality=8, macro_block_size=16,
                            ffmpeg_params=["-threads", "1", "-tune", "zerolatency",
                              "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                              "-g", "1", "-flush_packets", "1"]) as writer:
        for index in range(len(mappings[0])):
            writer.append_data(np.concatenate((left.get_data(index), right.get_data(index)), axis=1))
    summary = {"video": str(combined), "policy": results[0], "baseline": results[1],
               "scenario": comparison["scenario"], "dt": dt,
               "policy_mwh": comparison["policy_mwh"], "baseline_mwh": comparison["baseline_mwh"]}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2))
    return summary


def render_worst_gain_yaw_movie(result_dir, manifest_path, mappo_path):
    """Replay the exact worst saved final-test wind with a fast global-wind view."""
    import hashlib
    import pandas as pd
    result_dir = Path(result_dir)
    scores = pd.read_csv(result_dir / "per_profile.csv")
    worst = scores.loc[scores["gain_percent"].idxmin()]
    scenarios = json.loads((result_dir / "scenarios.json").read_text())
    scenario = next(s for s in scenarios if s["scenario_id"] == worst["scenario_id"])
    manifest = json.loads(Path(manifest_path).read_text())
    matches = [run for run in manifest["runs"] if int(run["setup"]) == int(worst["setup"])]
    if len(matches) != 1:
        raise ValueError("The saved final-test setup does not match this sweep.")
    run = matches[0]
    models = Path(run["models"])
    saved = json.loads((models.parent / "config.json").read_text())
    settings = json.loads((result_dir / "settings.json").read_text())
    expected_hashes = settings["models"][run["experiment"]]
    actor_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in models.glob("actor_agent*.pt")}
    if actor_hashes != expected_hashes:
        raise ValueError("Actor files differ from the checkpoint used for the final test.")
    movie = dict(renderer="yaw_only", fps=12, frame_stride=1, dpi=80,
                 encoder_threads=1, show_observation_points=False,
                 output_dir=str(result_dir / f"worst_gain_episode{int(worst['episode_id'])}_yaw_only"))
    comparison = dict(scenario=scenario, models=str(models), dt=float(saved["dt"]),
                      policy_mwh=float(worst["policy_mwh"]),
                      baseline_mwh=float(worst["baseline_mwh"]))
    output = Path(movie["output_dir"])
    request = dict(comparison=comparison, movie=movie, actor_hashes=actor_hashes,
                   baseline_kind="wind_seeking_capped")
    if ((output / "request.json").is_file() and (output / "comparison.json").is_file()
            and json.loads((output / "request.json").read_text()) == request):
        result = json.loads((output / "comparison.json").read_text())
    else:
        result = render_policy_baseline_movies(
            models, mappo_path, comparison, movie, baseline_kind="wind_seeking_capped")
        (output / "request.json").write_text(json.dumps(request, indent=2))
    return result, worst, scenario
