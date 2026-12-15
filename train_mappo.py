"""Train a configurable wind farm using an adjacent light_mappo checkout."""

import argparse
import csv
from importlib import metadata
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent


def make_wind_configs(args):
    """(training, evaluation) WindProfileConfig.

    --eval-wind-knot-interval (default: --wind-knot-interval) applies to the
    evaluation and benchmark scenarios only, so training can use slower wind
    while evaluation replays the usual scenarios.
    """
    from wind_profiles import WindProfileConfig
    wind_settings = dict(mode=args.wind_mode, speed_min=args.wind_speed_min,
                         speed_max=args.wind_speed_max,
                         direction_half_width=args.wind_direction_half_width,
                         knot_interval_s=args.wind_knot_interval)
    eval_interval = getattr(args, "eval_wind_knot_interval", None)
    eval_settings = (wind_settings if eval_interval is None
                     else {**wind_settings, "knot_interval_s": eval_interval})
    return (WindProfileConfig(seed=args.wind_seed, **wind_settings),
            WindProfileConfig(seed=args.eval_wind_seed, **eval_settings))


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--mappo-path", type=Path, default=ROOT.parent / "light_mappo")
    bootstrap.add_argument("--wind-speed", type=float, default=8.0)
    bootstrap.add_argument("--wind-direction", type=float, default=270.0)
    bootstrap.add_argument("--layout-file", type=Path, default=None,
                           help="Layout JSON in rotor diameters: a {\"turbines\", \"neighbors\"} object "
                                "(see README_GRAPH_LAYER.md) or a bare [[x, y], ...] array; default square4.")
    bootstrap.add_argument("--wind-mode", choices=("off", "speed", "direction", "both"), default="off",
                           help="Toggle seeded, time-varying wind inside every episode.")
    bootstrap.add_argument("--wind-seed", type=int, default=None,
                           help="Training wind seed; defaults to the model seed.")
    bootstrap.add_argument("--eval-wind-seed", type=int, default=None,
                           help="Evaluation wind seed; independent stream, defaults to the model seed.")
    bootstrap.add_argument("--wind-speed-min", type=float, default=6.0)
    bootstrap.add_argument("--wind-speed-max", type=float, default=10.0)
    bootstrap.add_argument("--wind-direction-half-width", type=float, default=15.0,
                           help="Random direction knot half-width around --wind-direction, in degrees.")
    bootstrap.add_argument("--wind-knot-interval", type=float, default=120.0,
                           help="Seconds between random wind knots, with linear interpolation.")
    bootstrap.add_argument("--dt", type=float, default=4.0)
    bootstrap.add_argument("--video-fps", type=float, default=None,
                           help="Override playback FPS; default is 10 / dt (10x simulation speed).")
    bootstrap.add_argument("--no-video", action="store_true",
                           help="Run numeric evaluations without rendering videos.")
    bootstrap.add_argument("--final-video", action="store_true",
                           help="Skip videos during training; after training, render the final policy "
                                "and the best greedy policy (models_best) once each.")
    bootstrap.add_argument("--evaluate-aligned-baseline", action="store_true",
                           help="Also simulate an aligned reference during evaluation.")
    bootstrap.add_argument("--wind-aligned-episode-zero", action=argparse.BooleanOptionalAction, default=True,
                           help="At episode 0, also evaluate the rate-limited benchmark in which every turbine "
                                "yaws toward its measured local wind (policy 'wind_aligned'). On by default.")
    bootstrap.add_argument("--numeric-eval-interval", type=int, default=10,
                           help="Evaluate the greedy policy after this many completed episodes.")
    bootstrap.add_argument("--team-reward-weight", type=float, default=0.5,
                           help="Weight of the farm advantage in each actor update, from 0 to 1.")
    # Multi-episode batches (CHANGELOG.md, 2026-11-15). Default 1 = original behaviour.
    bootstrap.add_argument("--episodes-per-update", type=int, default=1,
                           help="Complete training episodes per PPO update. Each runs in its own "
                                "simulator, stepped one after another in this process. 1 = original behaviour.")
    # Process-based episode workers (parallel_env.py, from mappo_4_turbines_jack). Off = DummyVecEnv.
    bootstrap.add_argument("--parallel-episodes", choices=("off", "on"), default="off",
                           help="With --episodes-per-update E > 1: on runs each of the E simulators in its "
                                "own process, so they step at the same time on separate cores. Same results "
                                "as off; uses about E cores.")
    bootstrap.add_argument("--threads-per-worker", type=int, default=1,
                           help="With --parallel-episodes on: NumPy/BLAS/torch threads in each worker.")
    # Neighbour-graph actor encoder (README_GRAPH_LAYER.md). Off = original actors.
    bootstrap.add_argument("--graph-layer", choices=("off", "on"), default="off",
                           help="Add a graph-attention encoder over neighbouring turbines in front of each actor.")
    bootstrap.add_argument("--graph-hops", type=int, default=1,
                           help="Each actor sees turbines up to this many neighbour links away.")
    bootstrap.add_argument("--graph-layers", type=int, default=None,
                           help="Message-passing layers; defaults to --graph-hops.")
    bootstrap.add_argument("--graph-hidden", type=int, default=64,
                           help="Graph embedding width (must be divisible by --graph-heads).")
    bootstrap.add_argument("--graph-heads", type=int, default=4)
    bootstrap.add_argument("--graph-messages", choices=("both", "upwind"), default="both",
                           help="both: every link carries messages both ways, weighted by wind-frame edge "
                                "features; upwind: drop messages from turbines downstream of the receiver.")
    # Yaw-offset actions (README_QUICKSTART.md). Default "rate" = original behaviour.
    bootstrap.add_argument("--action-mode", choices=("rate", "offset"), default="rate",
                           help="rate: actions are yaw rates in deg/s. offset: actions are target yaw "
                                "misalignments in degrees, tracked at up to --yaw-rate-limit deg/s; "
                                "offset 0 equals the wind-aligned benchmark.")
    bootstrap.add_argument("--max-yaw-offset", type=float, default=30.0,
                           help="With --action-mode offset, bound on the target misalignment (degrees).")
    bootstrap.add_argument("--yaw-rate-limit", type=float, default=3.0,
                           help="Actuator yaw-rate limit in deg/s (both action modes).")
    bootstrap.add_argument("--action-std-init", type=float, default=None,
                           help="Initial exploration std of each actor, in action units "
                                "(deg/s or degrees). Default: light_mappo's 1.0.")
    # Experimental delayed downstream reward (NOTES_PER_TURBINE_CREDIT.md, option 1
    # with delay crediting). Default "own" = original behaviour.
    bootstrap.add_argument("--individual-reward", choices=("own", "delayed_wake"), default="own",
                           help="own: each actor's individual reward is its own energy. delayed_wake: "
                                "own energy plus the energy of every turbine its wake reaches, credited "
                                "back to the step that wake left (delay and membership from OFF's wake "
                                "trail). Use with --team-reward-weight 0.")
    bootstrap.add_argument("--wake-margin-d", type=float, default=2.0,
                           help="With --individual-reward delayed_wake, sideways distance (rotor "
                                "diameters) from a wake trail within which a turbine counts as waked.")
    bootstrap.add_argument("--wake-weighting", choices=("binary", "gaussian"), default="binary",
                           help="With --individual-reward delayed_wake: binary credits a waked turbine's "
                                "full energy; gaussian weights it by the aligned FLORIS Gauss/Jimenez wake "
                                "profile at that turbine's distance from the wake trail (Camden's v13).")
    bootstrap.add_argument("--power-term", choices=("interval", "instantaneous"), default="interval",
                           help="interval: each reward is the turbine's trapezoid interval energy / (10 MW * dt). "
                                "instantaneous: its power just measured / 10 MW (Camden's v13 power term); "
                                "team reward likewise. Energy metrics are unchanged.")
    bootstrap.add_argument("--individual-reference", choices=("aligned", "zero"), default="aligned",
                           help="Reference the individual critics learn a residual from. aligned: analytic "
                                "aligned-power return. zero: none, each learns its whole return (Camden's v8).")
    bootstrap.add_argument("--eval-wind-knot-interval", type=float, default=None,
                           help="Seconds between wind knots in the evaluation/benchmark scenarios only. "
                                "Default: --wind-knot-interval.")
    bootstrap.add_argument("--actor-layers", type=int, default=None,
                           help="Hidden-to-hidden layers in each actor's MLP (light_mappo layer_N for the "
                                "actors only); critics keep --layer_N. Default: actors use --layer_N.")
    bootstrap.add_argument("--exploration-hold", type=int, default=1,
                           help="Training rollouts: keep each turbine's exploration draw for K steps "
                                "(redrawn every K steps and at each episode reset). 1 = a fresh draw every step.")
    bootstrap.add_argument("--lr-final-fraction", type=float, default=0.0,
                           help="With --use_linear_lr_decay: decay linearly from lr to this fraction of lr.")
    bootstrap.add_argument("--eval-scenarios", type=int, default=1,
                           help="Greedy evaluation (and the aligned benchmark) on this many fixed scenarios; "
                                "models_best uses the mean % gain over the wind-aligned benchmark when > 1.")
    bootstrap.add_argument("--yaw-prior", choices=("none", "lut"), default="none",
                           help="lut: each offset target is clip(LUT_i(ambient direction) + action_i), so the "
                                "policy learns a residual on the table in --yaw-prior-file (offset actions only).")
    bootstrap.add_argument("--yaw-prior-file", type=Path, default=None,
                           help="With --yaw-prior lut: CSV 'direction,T1,...,TN' of yaw targets (deg).")
    bootstrap.add_argument("--wake-credit-scale", type=float, default=1.0,
                           help="With --individual-reward delayed_wake: multiply the downstream credit "
                                "(and the matching aligned-reference term) by this factor K.")
    bootstrap.add_argument("--actor-wake-features", choices=("off", "on"), default="off",
                           help="on: each actor's own observation also gets, for every other turbine, its "
                                "current wake weight and the signed crosswind offset (D, +/-3) of that "
                                "turbine from this turbine's wake trail. Critic inputs unchanged.")
    bootstrap.add_argument("--ambient-wind-obs", choices=("off", "on"), default="off",
                           help="on: every actor's own observation and the critic state also get the farm's "
                                "ambient inflow [speed / 10 m/s, sin(direction), cos(direction)].")
    bootstrap.add_argument("--enable-feature-normalization", action="store_true",
                           help="Turn on light_mappo's input LayerNorm for actors and critics "
                                "(this script otherwise defaults it off).")
    bootstrap.add_argument("--delayed-tail-mask", choices=("on", "off"), default="on", help="With --individual-reward delayed_wake: on leaves the final steps whose wakes cannot arrive before the episode ends out of the actor update; off trains on them.")
    integration, _ = bootstrap.parse_known_args()
    mappo = integration.mappo_path.resolve()
    if not (mappo / "config.py").is_file():
        bootstrap.error("Set --mappo-path to your light_mappo checkout.")
    sys.path.insert(0, str(mappo))

    import numpy as np
    import torch
    from config import get_config
    from envs.env_wrappers import DummyVecEnv
    from shared_critic_runner import SharedCriticRunner as EnvRunner
    from train.train import setup_device
    from turbine_graph import TurbineGraph, load_layout
    from wind_farm_env import WindFarmEnv
    from wind_profiles import WindProfileConfig

    parser = argparse.ArgumentParser(parents=[bootstrap, get_config()], conflict_handler="resolve")
    parser.set_defaults(env_name="windfarm", experiment_name="square4",
                        num_env_steps=20000, episode_length=200, n_rollout_threads=1,
                        n_eval_rollout_threads=1, gamma=1.0,
                        use_feature_normalization=False, use_valuenorm=False,
                        lr=3.5e-4, critic_lr=3.5e-4,
                        ppo_epoch=10)
    args = parser.parse_args()
    args.share_policy = False
    if args.enable_feature_normalization:
        # light_mappo's own flag can only switch it off, and this script defaults it off.
        args.use_feature_normalization = True
    if not args.use_centralized_V:
        parser.error("The turbine setup requires a shared centralized critic.")
    if args.use_popart or args.use_valuenorm:
        parser.error("Horizon-scaled farm values use per-horizon loss scaling, not PopArt or ValueNorm.")
    if args.n_rollout_threads != 1 or args.use_eval:
        parser.error("This minimal integration supports one training environment and no --use_eval.")
    if args.episode_length < 1 or args.num_env_steps < args.episode_length:
        parser.error("num_env_steps must cover at least one positive-length episode.")
    if args.video_fps is not None and (not np.isfinite(args.video_fps) or args.video_fps <= 0):
        parser.error("video-fps must be positive.")
    if not np.isfinite(args.team_reward_weight) or not 0 <= args.team_reward_weight <= 1:
        parser.error("team-reward-weight must be between 0 and 1.")
    if not np.isfinite(args.gamma) or not 0 <= args.gamma <= 1:
        parser.error("gamma must be between 0 and 1.")
    if args.numeric_eval_interval < 1:
        parser.error("numeric-eval-interval must be positive.")
    # Multi-episode batches: light_mappo already stores one buffer column per
    # rollout environment, so E episodes per update = E sequential environments.
    # --n_rollout_threads stays rejected above; this flag is the only way in.
    if args.episodes_per_update < 1:
        parser.error("episodes-per-update must be at least 1.")
    if args.yaw_prior == "lut":
        if args.action_mode != "offset":
            parser.error("--yaw-prior lut requires --action-mode offset.")
        if args.yaw_prior_file is None:
            parser.error("--yaw-prior lut requires --yaw-prior-file.")
    elif args.yaw_prior_file is not None:
        parser.error("--yaw-prior-file is only used with --yaw-prior lut.")
    if args.actor_layers is not None and args.actor_layers < 1:
        parser.error("actor-layers must be at least 1.")
    if args.exploration_hold < 1:
        parser.error("exploration-hold must be at least 1.")
    if not 0.0 <= args.lr_final_fraction <= 1.0:
        parser.error("lr-final-fraction must be between 0 and 1.")
    if args.eval_scenarios < 1:
        parser.error("eval-scenarios must be at least 1.")
    if args.threads_per_worker < 1:
        parser.error("threads-per-worker must be at least 1.")
    if args.parallel_episodes == "on" and args.episodes_per_update < 2:
        parser.error("--parallel-episodes on needs --episodes-per-update 2 or more.")
    if args.episodes_per_update > 1:
        if args.num_env_steps % (args.episode_length * args.episodes_per_update):
            parser.error("With --episodes-per-update E, num_env_steps must be a multiple of "
                         "episode_length * E, so no collected episodes are dropped.")
        if args.numeric_eval_interval % args.episodes_per_update:
            parser.error("With --episodes-per-update E, numeric-eval-interval must be a multiple of E "
                         "(updates happen only every E episodes).")
    args.n_rollout_threads = args.episodes_per_update
    args.wind_seed = args.seed if args.wind_seed is None else args.wind_seed
    args.eval_wind_seed = args.seed if args.eval_wind_seed is None else args.eval_wind_seed
    try:
        train_wind, eval_wind = make_wind_configs(args)
        layout_spec = None if args.layout_file is None else load_layout(args.layout_file)
        layout = None if layout_spec is None else layout_spec.positions_d
        graph = None
        if args.graph_layer == "on":
            if layout_spec is None:
                default = ROOT / "layouts" / "square4.json"
                layout_spec = load_layout(default)
                if not np.allclose(layout_spec.positions_d[:, :2], WindFarmEnv.default_layout_d):
                    raise ValueError(f"{default} no longer matches the default square4 layout.")
            if args.graph_layers is not None and args.graph_layers < 1:
                raise ValueError("graph-layers must be positive.")
            if args.graph_hidden < 1 or args.graph_heads < 1 or args.graph_hidden % args.graph_heads:
                raise ValueError("graph-hidden must be a positive multiple of graph-heads.")
            graph = TurbineGraph.from_layout(layout_spec, hops=args.graph_hops,
                                             messages=args.graph_messages)
        # Multi-episode batches: environment_id gives each training simulator its
        # own seeded wind stream; environment 0 is the original single environment.
        # Shared by training and evaluation envs (the policy sees the same inputs in both).
        yaw_prior_table = None
        if args.yaw_prior == "lut":
            from yaw_prior import load_lut
            yaw_prior_table = load_lut(args.yaw_prior_file if args.yaw_prior_file.is_absolute()
                                       else ROOT / args.yaw_prior_file)
        action_settings = dict(action_mode=args.action_mode, max_yaw_offset=args.max_yaw_offset,
                               yaw_prior_table=yaw_prior_table,
                               yaw_rate_limit=args.yaw_rate_limit,
                               ambient_wind_obs=args.ambient_wind_obs == "on",
                               actor_wake_features=args.actor_wake_features == "on")
        if args.action_std_init is not None and not (np.isfinite(args.action_std_init)
                                                     and args.action_std_init > 0):
            raise ValueError("action-std-init must be positive.")
        # Only the training environments report wake membership; evaluation
        # scores farm energy and is unchanged.
        train_env_args = (args.episode_length, args.dt, args.wind_speed, args.wind_direction)

        def train_env_kwargs(index):
            return dict(layout=layout, wind_config=train_wind, wind_stream=0, environment_id=index,
                        graph=graph, individual_reward=args.individual_reward,
                        wake_margin_d=args.wake_margin_d, wake_weighting=args.wake_weighting,
                        power_term=args.power_term, wake_credit_scale=args.wake_credit_scale,
                        **action_settings)

        train_envs = [WindFarmEnv(*train_env_args, **train_env_kwargs(index))
                      for index in range(args.episodes_per_update)]
        env = train_envs[0]
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    args.num_agents = env.num_agents
    args.scenario_name = "square4" if layout is None else f"farm_{args.num_agents}"
    args.layout_d = env.layout_d.tolist()
    if graph is not None:
        args.graph = graph.describe()
        args.turbine_names = layout_spec.names
    args.remaining_time_index = env.remaining_time_index
    args.total_rated_power_w = env.total_rated_power_w
    args.training_wind_config = train_wind.to_dict()
    args.evaluation_wind_config = eval_wind.to_dict()
    recurrent = args.use_recurrent_policy or args.use_naive_recurrent_policy
    if (args.algorithm_name == "rmappo") != recurrent:
        parser.error("Use --algorithm_name rmappo with a recurrent-policy flag, or mappo without one.")
    if args.use_recurrent_policy and args.episode_length % args.data_chunk_length:
        parser.error("episode_length must be divisible by data_chunk_length for recurrent training.")
    if args.use_recurrent_policy and args.episode_length // args.data_chunk_length < max(2, args.num_mini_batch):
        parser.error("Recurrent training needs at least two sequence chunks and one per minibatch.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = setup_device(args)
    # Keep artifacts in the turbine repository, regardless of launch directory.
    run_dir = ROOT / "rl_runs" / "mappo" / args.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    import uuid
    run_dir = run_dir / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    versions = {"python": sys.version}
    for package in ("floris", "numpy", "torch", "gym", "tensorboardX"):
        versions[package] = metadata.version(package)
    (run_dir / "runtime_versions.json").write_text(json.dumps(versions, indent=2))

    for index, train_env in enumerate(train_envs):
        # Seeds only the (unused) gym action-space samplers; environment 0 keeps the old seed.
        train_env.seed(args.seed + index * train_env.num_agents)
    if args.parallel_episodes == "on":
        # Each worker builds and seeds the same environment as train_envs[index];
        # the parent's copies only provide metadata and are never stepped.
        from parallel_env import ProcessVecEnv, WindFarmFactory
        envs = ProcessVecEnv([WindFarmFactory(train_env_args, train_env_kwargs(index),
                                              args.seed + index * env.num_agents)
                              for index in range(args.episodes_per_update)],
                             gamma=args.gamma, threads=args.threads_per_worker)
        print(f"Episode worker processes: {envs.worker_pids}", flush=True)
    else:
        # Default arguments bind each environment now, not the loop's last value.
        envs = DummyVecEnv([lambda train_env=train_env: train_env for train_env in train_envs])
    # models/ is overwritten every episode. Keep a separate copy of the policy
    # with the highest greedy-evaluation farm energy seen so far.
    best_evaluation = {"episode": None, "farm_energy_mwh": float("-inf")}
    # --eval-scenarios > 1: wind-aligned benchmark energy per extra scenario index.
    scenario_benchmarks = {}
    evaluation_videos = not (args.no_video or args.final_video)

    def make_evaluation_env():
        return WindFarmEnv(args.episode_length, args.dt, args.wind_speed,
                           args.wind_direction, layout=env.layout_d,
                           wind_config=eval_wind, wind_stream=1, graph=graph, **action_settings)

    def refresh_charts():
        """Rebuild every chart and the HTML report from the CSVs written so far.

        A plotting failure is reported but never stops training.
        """
        from plot_training_energy import plot_training_energy
        from plot_training_loss import plot_training_loss
        from plot_rewards import plot_reward_summary
        from plot_training_diagnostics import make_diagnostics
        from plot_evaluation_turbines import plot_evaluation_turbines
        from training_report import write_training_report
        steps = ((plot_training_energy, run_dir / "training_metrics.csv"),
                 (plot_training_loss, run_dir / "training_metrics.csv"),
                 (plot_reward_summary, run_dir), (make_diagnostics, run_dir),
                 (plot_evaluation_turbines, run_dir), (write_training_report, run_dir))
        for function, argument in steps:
            try:
                function(argument)
            except Exception as error:  # noqa: BLE001 -- charts must not end a long run
                print(f"Chart refresh skipped {function.__name__}: {error}", flush=True)

    def evaluate_extra_scenarios(evaluation_env, policies, episode, records):
        """Scenarios 1..N-1 plus the mean % gain; returns True for a new best mean gain.

        Scenario 0 is the one evaluated above (unchanged files and charts).
        Everything here goes to evaluation_scenarios.csv.
        """
        from evaluate_wind_farm import evaluate_episode, evaluation_scenarios
        scenarios = evaluation_scenarios(evaluation_env, args.eval_scenarios)
        rows = []
        for k, scenario in enumerate(scenarios):
            if k == 0:
                greedy = records[-1]
                if 0 not in scenario_benchmarks:
                    aligned = [r for r in records if r["policy"] == "wind_aligned"]
                    evaluation_env.yaw_prior_active = False
                    scenario_benchmarks[0] = float(
                        aligned[0]["farm_energy_mwh"] if aligned else
                        evaluate_episode(evaluation_env, scenario=scenario, wind_aligned=True)["farm_energy_mwh"])
                    evaluation_env.yaw_prior_active = True
            else:
                path = run_dir / f"evaluation_wind_scenario{k}.json"
                if not path.exists():
                    path.write_text(json.dumps(scenario.to_dict(), indent=2))
                if k not in scenario_benchmarks:
                    evaluation_env.yaw_prior_active = False
                    aligned = evaluate_episode(evaluation_env, scenario=scenario, wind_aligned=True,
                                               trajectory_path=run_dir / f"wind_aligned_scenario{k}_steps.csv")
                    evaluation_env.yaw_prior_active = True
                    scenario_benchmarks[k] = float(aligned["farm_energy_mwh"])
                    rows.append({"episode": episode, "scenario_index": k, "policy": "wind_aligned",
                                 "scenario_id": aligned["scenario_id"],
                                 "farm_energy_mwh": aligned["farm_energy_mwh"], "gain_pct": 0.0})
                greedy = evaluate_episode(
                    evaluation_env, policies, scenario=scenario,
                    trajectory_path=run_dir / f"evaluation_episode{episode}_scenario{k}_steps.csv")
            gain = (float(greedy["farm_energy_mwh"]) / scenario_benchmarks[k] - 1.0) * 100.0
            rows.append({"episode": episode, "scenario_index": k, "policy": "greedy",
                         "scenario_id": greedy["scenario_id"], "farm_energy_mwh": greedy["farm_energy_mwh"],
                         "gain_pct": gain})
        gains = [row["gain_pct"] for row in rows if row["policy"] == "greedy"]
        mean_gain = float(np.mean(gains))
        rows.append({"episode": episode, "scenario_index": "mean", "policy": "greedy",
                     "scenario_id": "", "farm_energy_mwh": float(np.mean(
                         [row["farm_energy_mwh"] for row in rows if row["policy"] == "greedy"])),
                     "gain_pct": mean_gain})
        path = run_dir / "evaluation_scenarios.csv"
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            if new_file:
                writer.writeheader()
            writer.writerows(rows)
        print(f"Evaluation episode {episode} greedy over {len(gains)} scenarios: "
              + ", ".join(f"{g:+.2f}%" for g in gains) + f"; mean {mean_gain:+.2f}%", flush=True)
        if mean_gain > best_evaluation.get("mean_gain_pct", float("-inf")):
            best_evaluation["mean_gain_pct"] = mean_gain
            best_evaluation["scenario_gain_pct"] = gains
            return True
        return False

    def record_evaluation(episode, policies):
        from evaluate_wind_farm import WIND_ALIGNED_POLICY, evaluate_episode
        # Separate simulator: evaluation must not reset the training environment
        # or invalidate the observations/recurrent states carried in its buffer.
        evaluation_env = make_evaluation_env()
        try:
            evaluation_env.seed(args.seed)
            # One held-out profile is replayed at every checkpoint and by the
            # optional baseline/video. Explicit reset does not advance training
            # wind counters or draw from policy/global RNGs.
            scenario = evaluation_env.make_scenario(episode_id=0)
            scenario_path = run_dir / "evaluation_wind_scenario.json"
            if not scenario_path.exists():
                scenario_path.write_text(json.dumps(scenario.to_dict(), indent=2))
            # A physically simulated aligned benchmark is optional; individual
            # GAE baseline values are computed analytically without that rollout.
            records = []
            # The aligned benchmarks never use the yaw prior (zero offsets = wind-aligned).
            evaluation_env.yaw_prior_active = False
            if episode == 0 and args.wind_aligned_episode_zero:
                records.append({"episode": episode, "policy": WIND_ALIGNED_POLICY,
                                **evaluate_episode(evaluation_env, scenario=scenario, wind_aligned=True,
                                  trajectory_path=run_dir / f"{WIND_ALIGNED_POLICY}_steps.csv")})
            if episode == 0 and args.evaluate_aligned_baseline:
                kind = "aligned_baseline" if args.wind_mode == "off" else "yaw_tracking_baseline"
                records.append({"episode": episode, "policy": kind,
                                **evaluate_episode(evaluation_env, scenario=scenario,
                                  trajectory_path=run_dir / f"{kind}_steps.csv")})
            evaluation_env.yaw_prior_active = True
            if episode == 0 and args.yaw_prior == "lut":
                # LUT-only controller (zero residual) on the same scenario.
                records.append({"episode": episode, "policy": "lut_baseline",
                                **evaluate_episode(evaluation_env, scenario=scenario, wind_aligned=True,
                                  trajectory_path=run_dir / "lut_baseline_steps.csv")})
                best_evaluation["lut_baseline_mwh"] = float(records[-1]["farm_energy_mwh"])
                if runner is not None:
                    runner.lut_baseline_mwh = best_evaluation["lut_baseline_mwh"]
            records.append({"episode": episode, "policy": "greedy",
                            **evaluate_episode(evaluation_env, policies, scenario=scenario,
                              trajectory_path=run_dir / f"evaluation_episode{episode}_steps.csv")})
            path = run_dir / "evaluation_metrics.csv"
            new_file = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                if new_file:
                    writer.writeheader()
                writer.writerows(records)
            for record in records:
                print(f"Evaluation episode {episode} {record['policy']}: "
                      f"{record['farm_energy_mwh']:.6f} MWh", flush=True)
            greedy_energy = float(records[-1]["farm_energy_mwh"])
            improved = greedy_energy > best_evaluation["farm_energy_mwh"]
            if args.eval_scenarios > 1:
                improved = evaluate_extra_scenarios(evaluation_env, policies, episode, records)
            if runner is not None and improved:
                best_evaluation.update(episode=episode, farm_energy_mwh=greedy_energy)
                best_dir = run_dir / "models_best"
                runner.save(best_dir)
                (best_dir / "best_evaluation.json").write_text(json.dumps(best_evaluation, indent=2))
                print(f"New best greedy policy (episode {episode}, {greedy_energy:.6f} MWh) "
                      f"saved to {best_dir}", flush=True)
            if episode > 0:
                refresh_charts()
            if evaluation_videos:
                from wind_farm_video import record_policy_video
                video = record_policy_video(evaluation_env, policies,
                                            run_dir / f"wind_farm_episode{episode}.mp4",
                                            args.video_fps, episode=episode, scenario=scenario)
                print(f"Evaluation video: {video}", flush=True)
        finally:
            evaluation_env.close()

    runner = None
    try:
        runner = EnvRunner({"all_args": args, "envs": envs, "eval_envs": None,
                            "num_agents": env.num_agents, "device": device, "run_dir": run_dir,
                            "episode_callback": record_evaluation})
        runner.run()
        if args.final_video:
            from wind_farm_video import record_policy_video
            final_episode = runner._completed_episodes
            # Final policy first: loading the best weights afterwards replaces it.
            videos = [("final", final_episode, None)]
            if best_evaluation["episode"] not in (None, final_episode):
                videos.append(("best", best_evaluation["episode"], run_dir / "models_best"))
            for label, episode, weights in videos:
                if weights is not None:
                    for i, policy in enumerate(runner.policy):
                        policy.actor.load_state_dict(torch.load(
                            weights / f"actor_agent{i}.pt", map_location=device, weights_only=True))
                video_env = make_evaluation_env()
                try:
                    video_env.seed(args.seed)
                    video = record_policy_video(video_env, runner.policy,
                                                run_dir / f"wind_farm_{label}_episode{episode}.mp4",
                                                args.video_fps, episode=episode,
                                                scenario=video_env.make_scenario(episode_id=0))
                    print(f"{label.capitalize()} policy video: {video}", flush=True)
                finally:
                    video_env.close()
        from plot_training_energy import plot_training_energy
        print(f"Training energy plot: {plot_training_energy(runner.metrics_path)}", flush=True)
        from plot_training_loss import plot_training_loss
        print(f"Training loss plot: {plot_training_loss(runner.metrics_path)}", flush=True)
        from plot_rewards import plot_reward_summary
        print(f"Episode reward plot: {plot_reward_summary(run_dir)}", flush=True)
        from plot_training_diagnostics import make_diagnostics
        diagnostics_plot, diagnostics_summary = make_diagnostics(run_dir)
        print(f"Training diagnostics: {diagnostics_plot} and {diagnostics_summary}", flush=True)
        from plot_evaluation_turbines import plot_evaluation_turbines
        print(f"Per-turbine evaluation plot: {plot_evaluation_turbines(run_dir)}", flush=True)
        from training_report import write_training_report, write_evaluation_state_report
        print(f"Training plots report: {write_training_report(run_dir)}", flush=True)
        if not args.no_video or args.final_video:
            print(f"Evaluation report: {write_evaluation_state_report(run_dir)}", flush=True)
    finally:
        envs.close()
        if runner is not None:
            runner.writter.export_scalars_to_json(str(run_dir / "logs" / "summary.json"))
            runner.writter.close()
    print(f"Checkpoints and logs: {run_dir}")


if __name__ == "__main__":
    main()
