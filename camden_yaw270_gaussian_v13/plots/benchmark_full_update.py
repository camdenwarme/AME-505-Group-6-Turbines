"""Time equal-transition, one-update PPO runs with original and parallel FLORIS."""

import csv
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "rl_runs" / "benchmarks" / ("full_update_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
LAYOUT = ROOT / "rl_runs" / "sweeps" / "upstream_global_fast_v2" / "layout_d.json"


def run_case(label, *, rollout_steps, episode_workers, query_workers,
             transitions, include_evaluation):
    experiment = RESULTS.name + "_" + label
    command = [sys.executable, "-B", str(ROOT / "train_mappo_rollout.py"),
        "--mappo-path", str(ROOT / "vendor/light_mappo"),
        "--experiment_name", experiment,
        "--layout-file", str(LAYOUT),
        "--episode_length", "200", "--rollout-length", str(rollout_steps),
        "--num_env_steps", str(transitions), "--benchmark-one-update",
        "--episode-workers", str(episode_workers),
        "--floris-query-workers", str(query_workers),
        "--threads-per-worker", "1", "--n_training_threads", "8",
        "--ppo_epoch", "5", "--num_mini_batch", "1",
        "--hidden_size", "64", "--layer_N", "1",
        "--lr", "0.0001", "--critic_lr", "0.0001",
        "--gamma", "1", "--gae_lambda", "0.95",
        "--entropy_coef", "0.01", "--clip_param", "0.2",
        "--value_loss_coef", "1", "--max_grad_norm", "10",
        "--team-reward-weight", "0.6", "--seed", "1",
        "--dt", "4", "--upstream-distance-m", "50",
        "--wind-mode", "both", "--wind-seed", "123", "--eval-wind-seed", "456",
        "--wind-speed", "8", "--wind-direction", "270",
        "--wind-speed-min", "6", "--wind-speed-max", "10",
        "--wind-direction-half-width", "15", "--wind-knot-interval", "120",
        "--no-log-rollout-steps", "--skip-initial-eval",
        "--no-video", "--cuda"]
    command += (["--numeric-eval-interval", "1"] if include_evaluation
                else ["--no-numeric-eval"])
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    log = RESULTS / (label + ".log")
    print(f"Starting {label}: {episode_workers} rollout × {rollout_steps} steps; "
          f"{query_workers} FLORIS query processes per rollout worker", flush=True)
    start = time.perf_counter()
    with log.open("w") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT)
    whole_process_seconds = time.perf_counter() - start
    if completed.returncode:
        raise RuntimeError(f"{label} exited {completed.returncode}; inspect {log}")
    metric_files = list((ROOT / "rl_runs" / "mappo" / experiment).glob("*/training_metrics.csv"))
    if len(metric_files) != 1:
        raise RuntimeError(f"Expected one metrics file for {label}: {metric_files}")
    with metric_files[0].open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != episode_workers or any(int(row["environment_steps"]) != transitions for row in rows):
        raise RuntimeError(f"Unexpected transition count or worker rows for {label}")
    result = dict(label=label, rollout_steps=rollout_steps, episode_workers=episode_workers,
                  floris_query_workers=query_workers, transitions=transitions,
                  includes_evaluation=include_evaluation,
                  process_wall_seconds=whole_process_seconds,
                  update_wall_seconds=float(rows[0]["elapsed_seconds"]),
                  metrics=str(metric_files[0]), log=str(log))
    print(f"Finished {label}: update {result['update_wall_seconds']:.2f} s; "
          f"whole process {whole_process_seconds:.2f} s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-evaluation", action="store_true")
    parser.add_argument("--original-workers", type=int, default=48)
    parser.add_argument("--original-rollout", type=int, default=40)
    parser.add_argument("--parallel-workers", type=int, default=16)
    parser.add_argument("--parallel-rollout", type=int, default=120)
    parser.add_argument("--query-workers", type=int, default=2)
    args = parser.parse_args()
    transitions = args.original_workers * args.original_rollout
    if (transitions != args.parallel_workers * args.parallel_rollout
            or not 1 <= args.original_rollout <= 200
            or not 1 <= args.parallel_rollout <= 200
            or args.query_workers < 1):
        parser.error("Both cases must have equal transitions and rollouts of 1–200 steps.")
    available = len(os.sched_getaffinity(0))
    if max(args.original_workers,
           args.parallel_workers * (1 + args.query_workers)) > available:
        parser.error(f"Requested processes exceed {available} available CPUs.")
    RESULTS.mkdir(parents=True)
    results = [run_case("original", rollout_steps=args.original_rollout,
                        episode_workers=args.original_workers, query_workers=0,
                        transitions=transitions,
                        include_evaluation=args.include_evaluation)]
    (RESULTS / "summary.json").write_text(json.dumps(results, indent=2))
    results.append(run_case(f"parallel{args.query_workers}",
                            rollout_steps=args.parallel_rollout,
                            episode_workers=args.parallel_workers,
                            query_workers=args.query_workers,
                            transitions=transitions,
                            include_evaluation=args.include_evaluation))
    (RESULTS / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {RESULTS / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
