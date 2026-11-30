"""V2: independent CPU-pinned training runs, training-loss plots and final tests.

Importing this module never starts training or evaluation.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
_LIVE = globals().get("_LIVE", {})


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def _rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def selected_manifest(directory):
    """Resolve a stable sweep selection to its latest training block, if any."""
    directory = Path(directory).expanduser().resolve()
    pointer = directory / "active_block.json"
    if pointer.exists():
        path = Path(json.loads(pointer.read_text())["manifest"])
        if not path.is_file():
            raise FileNotFoundError(f"Selected sweep's active manifest is missing: {path}")
        return path
    path = directory / "manifest.json"
    return path if path.is_file() else None


def _sweep_history(manifest_path):
    stages, seen = [], set()
    path = Path(manifest_path).resolve()
    while True:
        if path in seen:
            raise ValueError("Circular sweep continuation history.")
        seen.add(path)
        manifest = json.loads(path.read_text())
        stages.append(manifest)
        if not manifest.get("parent_manifest"):
            return list(reversed(stages))
        path = Path(manifest["parent_manifest"])


def _update_offset(manifest):
    if "previous_updates" in manifest:
        return int(manifest["previous_updates"])
    models = manifest["runs"][0].get("models")
    if models:
        config = Path(models).parent / "config.json"
        if config.exists():
            saved = json.loads(config.read_text())
            return int(saved.get("completed_update_start", saved.get("wind_episode_start", 0)))
    return 0


def available_sweeps(directory=None):
    """List selectable sweeps without starting or modifying runs."""
    import pandas as pd
    directory = ROOT / "rl_runs/sweeps" if directory is None else Path(directory)
    rows = []
    for folder in sorted(directory.iterdir()) if directory.exists() else []:
        if not folder.is_dir():
            continue
        path = selected_manifest(folder)
        if path is None:
            continue
        manifest = json.loads(path.read_text())
        counts = []
        schemas = set()
        for record in manifest["runs"]:
            models = Path(record.get("models", "/nonexistent"))
            metrics = _rows(models.parent / "training_metrics.csv")
            count = max((int(r.get("update_round") or 0) for r in metrics), default=0)
            counts.append(_update_offset(manifest) + count)
            metadata = models / "checkpoint_metadata.json"
            if metadata.exists():
                schemas.add(json.loads(metadata.read_text()).get("observation_schema", "old rotor state"))
        rows.append(dict(sweep=folder.name, completed_updates=min(counts, default=0),
                         mode=manifest["train"].get("training_mode", "full_episode"),
                         state=", ".join(sorted(str(s) for s in schemas)) or "not checkpointed",
                         active_manifest=str(path)))
    return pd.DataFrame(rows, columns=["sweep", "completed_updates", "mode", "state", "active_manifest"])


def train_more(directory, train, weights, cpu_groups, mappo_path,
               additional_updates=10, eval_every_updates=1):
    """Start a selected sweep or add one block, without duplicate trainers."""
    import fcntl
    tuning = {key: train[key] for key in (
        "lr", "critic_lr", "ppo_epoch", "training_mode", "rollout_length",
        "episode_workers", "n_training_threads", "threads_per_worker",
        "floris_query_workers", "save_interval") if key in train}
    if int(additional_updates) != additional_updates or additional_updates < 1:
        raise ValueError("additional_updates must be a positive integer.")
    directory = Path(directory).expanduser().resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = directory.parent / ("." + directory.name + ".launch.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = selected_manifest(directory)
        if source is not None:
            previous = refresh_sweep(source)
            if previous["train"].get("delay_reward_mode") != train.get("delay_reward_mode"):
                raise ValueError("Reward mode changed; choose a new sweep name.")
            if previous["train"].get("reward_wake_weight", "hard") != train.get("reward_wake_weight", "hard"):
                raise ValueError("Wake reward weighting changed; choose a new sweep name.")
            if previous["train"].get("action_mode", "yaw_rate") != train.get("action_mode", "yaw_rate"):
                raise ValueError("Yaw action mode changed; choose a new sweep name.")
            if (previous["train"].get("wind_state_mode", "legacy") !=
                    train.get("wind_state_mode", "legacy")):
                raise ValueError("Wind observation/reward semantics changed; choose a new sweep name.")
            if float(previous["train"].get("rotor_diameter_m", 198.0)) != float(train.get("rotor_diameter_m", 198.0)):
                raise ValueError("Rotor diameter changed; choose a new sweep name.")
            if bool(previous["train"].get("enable_feature_normalization", False)) != bool(train.get("enable_feature_normalization", False)):
                raise ValueError("Actor input normalization changed; choose a new sweep name.")
            if any(r["status"] == "training" for r in previous["runs"]):
                print("This sweep is already training; no duplicate block launched.")
                return source
            if any(r["status"] != "completed" for r in previous["runs"]):
                raise RuntimeError("The previous block is incomplete or its process status is unverified. Inspect status/logs before continuing.")
            mode = train.get("wind_state_mode", "legacy")
            expected_schema = ("upstream_point_guarded_global_penalty_v2" if mode == "ambient_guarded" else
                               "upstream_point_local_all_headings_v4" if mode == "local_all_headings" else
                               "upstream_point_local_penalty_v3" if mode == "local_direct" else
                               "upstream_point_local_yaw_global_v1")
            for record in previous["runs"]:
                metadata = json.loads((Path(record["models"]) / "checkpoint_metadata.json").read_text())
                if metadata.get("observation_schema") != expected_schema:
                    raise ValueError("Checkpoint observation schema differs from this sweep's wind-state mode. Choose a new sweep name.")
            train = dict(previous["train"])
            train.update(tuning)
            weights = [r["shared_weight"] for r in previous["runs"]]
            completed = _update_offset(previous) + previous["update_rounds"]
            target = completed + int(additional_updates)
            block = directory / "blocks" / f"{directory.name}_updates{completed+1:04d}_{target:04d}"
        else:
            train = dict(train)
            completed, target, block = 0, int(additional_updates), directory
        rollout = (int(train["rollout_length"]) if train.get("training_mode") == "persistent_rollout"
                   else int(train["episode_length"]))
        train["num_env_steps"] = int(additional_updates) * rollout * train["episode_workers"]
        manifest = launch_sweep(train, weights, cpu_groups, mappo_path, block,
                                eval_every_updates=eval_every_updates, resume_manifest=source)
        _json(directory / "active_block.json", dict(manifest=str(manifest), total_target_updates=target))
        print(f"Selected sweep: {directory.name}; training cumulative updates {completed+1}–{target}.")
        return manifest


def resume_interrupted(directory, interrupted_manifest, train, weights, cpu_groups,
                       mappo_path, additional_updates, eval_every_updates=10):
    """Start a new sweep from the last saved optimizer checkpoint of an interrupted run."""
    import pickletools
    import zipfile
    directory = Path(directory).resolve()
    if selected_manifest(directory) is not None:
        return train_more(directory, train, weights, cpu_groups, mappo_path,
                          additional_updates=additional_updates,
                          eval_every_updates=eval_every_updates)
    original = json.loads(Path(interrupted_manifest).read_text())
    if len(original["runs"]) != len(weights):
        raise ValueError("Recovery needs one saved run per requested weight.")
    saved_rounds = set()
    recovered = []
    for record in original["runs"]:
        models = Path(record["models"])
        checkpoint = models / "training_state.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No optimizer checkpoint: {checkpoint}")
        with zipfile.ZipFile(checkpoint) as archive:
            data = archive.read(next(name for name in archive.namelist()
                                     if name.endswith("data.pkl")))
        ops = list(pickletools.genops(data))
        index = next(i for i, (_, value, _) in enumerate(ops)
                     if value == "completed_rounds")
        saved = int(ops[index + 2][1])  # pickle memo index follows the key
        if saved < 1 or saved > int(record.get("completed_updates", 0)):
            raise ValueError("Saved checkpoint count disagrees with the training log.")
        required = ([models / f"actor_agent{i}.pt" for i in range(len(train["layout_d"]))]
                    + [models / f"individual_critic_agent{i}.pt" for i in range(len(train["layout_d"]))]
                    + [models / "critic.pt"])
        if not all(path.is_file() for path in required):
            raise FileNotFoundError("The interrupted checkpoint is incomplete.")
        saved_rounds.add(saved)
        recovered.append({**record, "completed_updates": saved, "status": "completed"})
    if len(saved_rounds) != 1:
        raise ValueError("All setups must have checkpoints at the same update.")
    saved = saved_rounds.pop()
    source = directory.parent / f".{directory.name}.recovery_source.json"
    _json(source, dict(train=original["train"], update_rounds=saved, runs=recovered,
                       checkpoint_eval_every_updates=original.get("checkpoint_eval_every_updates", 10)))
    resumed_train = dict(train)
    resumed_train["num_env_steps"] = (int(additional_updates) * int(train["episode_length"])
                                       * int(train["episode_workers"]))
    path = launch_sweep(resumed_train, weights, cpu_groups, mappo_path, directory,
                        eval_every_updates=eval_every_updates, resume_manifest=source)
    _json(directory / "active_block.json", dict(manifest=str(path),
                                                total_target_updates=saved + additional_updates))
    print(f"Recovered update {saved}; {additional_updates} more updates target {saved + additional_updates}. "
          f"Updates {saved + 1}–{original['runs'][0]['completed_updates']} will be replayed.")
    return path


def launch_sweep(train, weights, cpu_groups, mappo_path, directory, eval_every_updates=1, resume_manifest=None):
    """Launch independent trainers in the background; return the manifest path."""
    import psutil
    train = dict(train)
    train.setdefault("algorithm_name", "rmappo" if train.get("use_recurrent_policy") or
                     train.get("use_naive_recurrent_policy") else "mappo")
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError("This sweep already exists. Use the status/loss cell; choose a new SWEEP_DIR for new training.")
    if shutil.which("taskset") is None:
        raise RuntimeError("CPU pinning requires Linux taskset.")
    weights = [float(w) for w in weights]
    cpus = [cpu for group in cpu_groups for cpu in group]
    if len(weights) != len(cpu_groups) or len(cpus) != len(set(cpus)):
        raise ValueError("Give each setup a separate, disjoint CPU group.")
    if not weights or any(not 0 <= w <= 1 for w in weights) or len(weights) != len(set(weights)):
        raise ValueError("Use distinct shared-advantage weights in [0,1].")
    if not set(cpus).issubset(os.sched_getaffinity(0)):
        raise ValueError("Requested CPUs are outside the current allocation/affinity.")
    workers = int(train["episode_workers"])
    mode = train.get("training_mode", "full_episode")
    if mode not in ("full_episode", "persistent_rollout"):
        raise ValueError("training_mode must be full_episode or persistent_rollout.")
    rollout = int(train.get("rollout_length", 40)) if mode == "persistent_rollout" else int(train["episode_length"])
    if not 1 <= rollout <= int(train["episode_length"]):
        raise ValueError("Rollout length must be between 1 and episode_length.")
    rounds, remainder = divmod(int(train["num_env_steps"]), rollout*workers)
    if rounds < 1 or remainder or int(eval_every_updates) != eval_every_updates or eval_every_updates < 0:
        raise ValueError("Use complete update rounds and a nonnegative evaluation interval.")
    if mode == "persistent_rollout" and rounds*rollout % int(train["episode_length"]):
        raise ValueError("End each training block on a real episode boundary: updates × rollout length must be divisible by episode_length.")
    query_workers = int(train.get("floris_query_workers", 0))
    if query_workers < 0:
        raise ValueError("floris_query_workers cannot be negative.")
    for group in cpu_groups:
        if (not group or workers * (1 + query_workers) > len(group)
                or int(train["n_training_threads"]) > len(group)):
            raise ValueError("Episode workers × (1 + FLORIS query workers) and learner threads must fit each CPU group.")
    sources = {}
    if resume_manifest is not None:
        previous = json.loads(Path(resume_manifest).read_text())
        if (previous["train"].get("wind_state_mode", "legacy") !=
                train.get("wind_state_mode", "legacy")):
            raise ValueError("Cannot resume with different wind observation/reward semantics.")
        for record in previous["runs"]:
            models = Path(record["models"])
            if record.get("completed_updates", 0) < previous["update_rounds"]:
                raise ValueError("Continue only a completed sweep.")
            required = ([models / f"actor_agent{i}.pt" for i in range(len(train["layout_d"]))]
                        + [models / f"individual_critic_agent{i}.pt" for i in range(len(train["layout_d"]))]
                        + [models / "critic.pt"])
            if not all(p.is_file() for p in required):
                raise FileNotFoundError(f"Incomplete checkpoint: {models}")
            sources[float(record["shared_weight"])] = record
        if any(weight not in sources for weight in weights):
            raise ValueError("Each weight needs its own source checkpoint.")
    directory.mkdir(parents=True)
    (directory / "logs").mkdir()
    layout_path = directory / "layout_d.json"
    _json(layout_path, train["layout_d"])
    manifest = dict(created_at=time.time(), train=train, update_rounds=rounds,
                    checkpoint_eval_every_updates=eval_every_updates, runs=[])
    if resume_manifest is not None:
        manifest["parent_manifest"] = str(Path(resume_manifest).resolve())
        prior_counts = {_update_offset(previous) + int(r["completed_updates"]) for r in sources.values()}
        if len(prior_counts) != 1:
            raise ValueError("All setups must have the same prior update count.")
        manifest["previous_updates"] = prior_counts.pop()
        manifest["total_target_updates"] = manifest["previous_updates"] + rounds
    hyphenated = {"rollout_length", "upstream_distance_m", "wind_state_mode", "rotor_diameter_m", "action_mode", "fixed_global_tail", "delay_reward_mode", "ghost_steps", "init_actors_from", "validation_profiles", "evaluate_aligned_baseline", "enable_feature_normalization", "wind_episode_start", "dt", "wind_mode", "wind_speed", "wind_direction", "wind_seed",
        "reward_wake_weight",
        "eval_wind_seed", "wind_speed_min", "wind_speed_max", "wind_direction_half_width",
        "wind_knot_interval", "episode_workers", "threads_per_worker", "floris_query_workers",
        "log_rollout_steps"}
    for index, (weight, group) in enumerate(zip(weights, cpu_groups)):
        experiment = f"{directory.name}_setup{index+1}_shared{weight:.2f}".replace(".", "p")
        if train.get("delay_reward_mode") and mode != "full_episode":
            raise ValueError("V8 delayed rewards require full_episode training.")
        entrypoint = ("train_mappo_v8.py" if train.get("delay_reward_mode") else
                      "train_mappo_rollout.py" if mode == "persistent_rollout" else "train_mappo.py")
        command = ["taskset", "--cpu-list", ",".join(map(str, group)), sys.executable, "-u",
                   str(ROOT / entrypoint),
                   "--mappo-path", str(Path(mappo_path).resolve()),
                   "--experiment_name", experiment, "--layout-file", str(layout_path),
                   "--team-reward-weight", str(weight), "--no-video", "--cuda",
                   "--skip-initial-eval", "--numeric-eval-interval",
                   str(max(1, eval_every_updates) * (workers if mode == "full_episode" else 1))]
        # Upstream --cuda is store_false: including it forces CPU training.
        if eval_every_updates == 0:
            command.append("--no-numeric-eval")
        for key, value in train.items():
            if key in {"layout_d", "experiment_name", "team_reward_weight", "numeric_eval_interval", "training_mode"}:
                continue
            if key == "init_actors_from" and sources:
                # Continuations restore their own actors, critics and optimizer states.
                continue
            if key in ("use_recurrent_policy", "use_naive_recurrent_policy") and not value:
                # light_mappo declares these as store_true flags, with no --no-* form.
                continue
            if key == "rollout_length" and mode == "full_episode":
                continue
            if key == "enable_feature_normalization":
                if value:
                    command.append("--enable-feature-normalization")
                continue
            flag = key.replace("_", "-") if key in hyphenated else key
            command += (["--"+flag if value else "--no-"+flag] if isinstance(value, bool)
                        else ["--"+flag, str(value)])
        if sources:
            source = sources[weight]
            models = Path(source["models"])
            saved = json.loads((models.parent / "config.json").read_text())
            source_rollout = int(saved.get("rollout_length") or saved["episode_length"])
            steps_per_worker = int(source["completed_updates"]) * source_rollout
            episodes_used = (steps_per_worker + int(saved["episode_length"]) - 1) // int(saved["episode_length"])
            next_episode = int(saved.get("wind_episode_start", 0)) + episodes_used
            command += ["--model_dir", str(models), "--wind-episode-start", str(next_episode)]
        command += ["--completed-update-start", str(manifest.get("previous_updates", 0))]
        manifest["runs"].append(dict(setup=index+1, shared_weight=weight,
            individual_weight=1-weight, cpus=list(group), experiment=experiment,
            command=command, log=str(directory / "logs" / f"setup{index+1}.log"), status="pending"))
    _json(manifest_path, manifest)
    started = []
    try:
        for record in manifest["runs"]:
            environment = os.environ.copy()
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                environment[name] = str(train["threads_per_worker"])
            with Path(record["log"]).open("w") as log:
                process = subprocess.Popen(record["command"], cwd=ROOT, env=environment,
                                            stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            _LIVE[process.pid] = process
            started.append(process)
            record.update(pid=process.pid, process_started=psutil.Process(process.pid).create_time(),
                          started_at=time.time(), status="training")
            _json(manifest_path, manifest)
            print(f"Setup {record['setup']}: shared={record['shared_weight']:.1f}, "
                  f"{len(record['cpus'])} CPUs; log: {record['log']}")
    except BaseException:
        for process in started:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        raise
    print("Runs are in the background. Cell 3 can display progress/losses while they train.")
    return manifest_path


def refresh_sweep(manifest_path):
    import psutil
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for record in manifest["runs"]:
        choices = list((ROOT / "rl_runs/mappo" / record["experiment"]).glob("*/config.json"))
        if choices:
            run = choices[0].parent
            record["run_dir"] = str(run)
            record["models"] = str(run / "models")
            rows = _rows(run / "training_metrics.csv")
            record["completed_updates"] = max(
                (int(row["update_round"]) for row in rows if str(row.get("update_round") or "").isdigit()), default=0)
        process = _LIVE.get(record.get("pid"))
        code = process.poll() if process is not None else None
        alive = False
        if record.get("pid"):
            try:
                observed = psutil.Process(record["pid"])
                alive = (abs(observed.create_time()-record["process_started"]) < .01
                         and observed.status() != psutil.STATUS_ZOMBIE)
            except psutil.NoSuchProcess:
                pass
        if process is not None:
            alive = code is None
        if alive:
            record["status"] = "training"
        elif record.get("pid"):
            expected = len(manifest["train"]["layout_d"])
            models = Path(record.get("models", "/nonexistent"))
            files = ([models / f"actor_agent{i}.pt" for i in range(expected)] +
                     [models / f"individual_critic_agent{i}.pt" for i in range(expected)] +
                     [models / "critic.pt"])
            complete = (record.get("completed_updates", 0) >= manifest["update_rounds"]
                        and all(path.is_file() for path in files))
            if complete:
                metrics = Path(record["run_dir"]) / "training_metrics.csv"
                complete = min(path.stat().st_mtime_ns for path in files) >= metrics.stat().st_mtime_ns
            if complete and code in (0, None):
                record["status"] = "completed"
            elif code is None:
                # Notebook and tool sessions can have separate PID namespaces.
                # An invisible PID does not establish that the trainer stopped.
                record["status"] = "external / unverified"
            else:
                record["status"] = "stopped/failed"
            if code is not None:
                record["exit_code"] = code
    _json(manifest_path, manifest)
    return manifest


def sweep_status(manifest_path):
    import pandas as pd
    manifest = refresh_sweep(manifest_path)
    return pd.DataFrame([dict(setup=r["setup"], individual=r["individual_weight"],
        shared=r["shared_weight"], cpus=len(r["cpus"]),
        workers=manifest["train"]["episode_workers"],
        mode=manifest["train"].get("training_mode", "full_episode"),
        rollout_steps=(manifest["train"]["rollout_length"] if manifest["train"].get("training_mode") == "persistent_rollout"
                       else manifest["train"]["episode_length"]),
        updates=manifest.get("previous_updates", 0) + r.get("completed_updates", 0),
        target=manifest.get("total_target_updates", manifest.get("previous_updates", 0) + manifest["update_rounds"]),
        status=r["status"], log=r["log"]) for r in manifest["runs"]])


def stop_sweep(manifest_path):
    """Explicit user control: stop only the process groups recorded for this sweep."""
    import psutil
    manifest = refresh_sweep(manifest_path)
    for record in manifest["runs"]:
        if record["status"] != "training":
            continue
        process = psutil.Process(record["pid"])
        if abs(process.create_time()-record["process_started"]) < .01:
            os.killpg(process.pid, signal.SIGTERM)
    return sweep_status(manifest_path)


def plot_training_losses(manifest_path):
    """Only read training metrics; this function never evaluates a policy."""
    import pandas as pd
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    manifest = refresh_sweep(manifest_path)
    history = _sweep_history(manifest_path)
    figure = Figure(figsize=(16, 3.1*len(manifest["runs"])), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(manifest["runs"]), 3, squeeze=False)
    for row_index, record in enumerate(manifest["runs"]):
        data = []
        for stage in history:
            source = next(r for r in stage["runs"] if r["shared_weight"] == record["shared_weight"])
            offset = _update_offset(stage)
            for value in _rows(Path(source.get("run_dir", "/nonexistent")) / "training_metrics.csv"):
                if int(value["update_round"]) > stage["update_rounds"]:
                    continue
                value["update_round"] = int(value["update_round"]) + offset
                data.append(value)
        panels = [
            ([f"actor{i}_policy_loss" for i in range(6)], "Actor PPO losses"),
            ([f"actor{i}_individual_value_loss" for i in range(6)], "Individual critic losses"),
            (["critic_value_loss"], "Shared farm critic loss")]
        for column_index, (fields, label) in enumerate(panels):
            axis = axes[row_index, column_index]
            axis.set_title(f"Setup {record['setup']} | shared {record['shared_weight']:.1f} | {label}", fontsize=9)
            if data:
                table = pd.DataFrame(data)
                table = table.apply(pd.to_numeric, errors="coerce")
                # Each round logs one row per worker; losses are the common round average.
                table = table.groupby("update_round").mean(numeric_only=True)
                for i, field in enumerate(fields):
                    if field in table:
                        axis.plot(table.index, table[field], marker="o", markersize=3,
                                  label=f"Turbine {i+1}" if len(fields)>1 else "Farm")
                axis.legend(fontsize=6, ncol=3)
            else:
                axis.text(.5, .5, "No completed updates yet", ha="center", transform=axis.transAxes)
            axis.set_xlabel("Cumulative update")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.25)
            axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)
    figure.suptitle("Training losses only — averages over PPO epochs/minibatches", fontsize=13)
    path = Path(manifest_path).parent / "training_loss_grid.png"
    figure.savefig(path, dpi=140)
    return path


def checkpoint_profile_scores(manifest_path):
    """Read each saved validation profile and its cached baseline; no simulations."""
    import pandas as pd
    refresh_sweep(manifest_path)
    rows = []
    baselines = {}
    for manifest in _sweep_history(manifest_path):
        offset = _update_offset(manifest)
        for record in manifest["runs"]:
            for value in _rows(Path(record.get("run_dir", "/nonexistent")) / "evaluation_metrics.csv"):
                if value.get("update_round") and int(value["update_round"]) > manifest["update_rounds"]:
                    continue
                profile_id = int(value.get("wind_episode_id") or 0)
                key = (record["setup"], profile_id)
                if value["policy"] != "greedy":
                    baselines[key] = float(value["farm_energy_mwh"])
                if value["policy"] == "greedy" and int(value["episode"]) > 0:
                    rows.append(dict(setup=record["setup"], shared_weight=record["shared_weight"],
                        update=offset + (int(value["update_round"]) if value.get("update_round") else
                                         int(value["episode"]) // manifest["train"]["episode_workers"]),
                        profile_id=profile_id, energy_mwh=float(value["farm_energy_mwh"])))
    for row in rows:
        row["baseline_mwh"] = baselines.get((row["setup"], row["profile_id"]), float("nan"))
    return pd.DataFrame(rows, columns=["setup", "shared_weight", "update", "profile_id",
                                       "energy_mwh", "baseline_mwh"])


def checkpoint_scores(manifest_path):
    """Mean saved validation MWh across fixed profiles at each checkpoint."""
    import pandas as pd
    profiles = checkpoint_profile_scores(manifest_path)
    columns = ["setup", "shared_weight", "update", "energy_mwh"]
    if profiles.empty:
        return pd.DataFrame(columns=columns)
    return profiles.groupby(columns[:3], as_index=False)["energy_mwh"].mean()[columns]


def training_rollout_power(manifest_path):
    """Mean farm power by update from saved exploratory rollouts; no simulation."""
    import numpy as np
    import pandas as pd
    rows = []
    for stage in _sweep_history(manifest_path):
        offset = _update_offset(stage)
        train = stage["train"]
        steps = (int(train.get("rollout_length", train["episode_length"]))
                 if train.get("training_mode") == "persistent_rollout"
                 else int(train["episode_length"]))
        duration_s = steps * float(train["dt"])
        for record in stage["runs"]:
            for value in _rows(Path(record.get("run_dir", "/nonexistent")) / "training_metrics.csv"):
                if int(value["update_round"]) > stage["update_rounds"]:
                    continue
                energy = value.get("rollout_energy_mwh", value.get("episode_energy_mwh", ""))
                if not energy or not np.isfinite(float(energy)):
                    continue
                rows.append(dict(setup=record["setup"], shared_weight=record["shared_weight"],
                                 update=offset + int(value["update_round"]),
                                 power_mw=float(energy) * 3600.0 / duration_s))
    columns = ["setup", "shared_weight", "update", "mean_power_mw", "std_power_mw", "workers"]
    if not rows:
        return pd.DataFrame(columns=columns)
    table = pd.DataFrame(rows)
    return table.groupby(["setup", "shared_weight", "update"], as_index=False).agg(
        mean_power_mw=("power_mw", "mean"),
        std_power_mw=("power_mw", lambda x: float(x.std(ddof=0))),
        workers=("power_mw", "size"))[columns]


def _test_job(kind, models, mappo_path, scenario, options, cpus):
    os.sched_setaffinity(0, set(cpus))
    from plots.notebook_tools import _compare_energy_worker
    return _compare_energy_worker(kind, models, mappo_path, scenario, options)


def final_evaluation(manifest_path, test, mappo_path, max_workers=6):
    """Matched held-out ensemble; baseline once per wind; completed tasks are cached."""
    import numpy as np
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from parallel_env import _thread_limits
    from wind_profiles import WindProfileConfig, make_wind_scenario
    manifest = refresh_sweep(manifest_path)
    if any(record["status"] != "completed" for record in manifest["runs"]):
        raise RuntimeError("All training setups must finish before final evaluation. Inspect cell 3 status/logs.")
    config = WindProfileConfig(mode=test.get("mode", "both"), seed=test["seed"],
        speed_min=test["speed_mid"]-test["speed_half_width"],
        speed_max=test["speed_mid"]+test["speed_half_width"],
        direction_half_width=test["direction_half_width"], knot_interval_s=test["knot_interval_s"])
    duration, dt = float(test["duration_s"]), float(test["dt"])
    if test["speed_half_width"] < 0 or dt <= 0 or not np.isclose(duration/dt, round(duration/dt)):
        raise ValueError("Use nonnegative speed half-width and a duration divisible by dt.")
    if not test["episode_ids"] or len(set(test["episode_ids"])) != len(test["episode_ids"]):
        raise ValueError("Use distinct test episode IDs.")
    scenarios = [make_wind_scenario(config, duration, test["speed_mid"], test["direction_mid"],
                   episode_id=episode, stream_id=1, environment_id=0).to_dict()
                 for episode in test["episode_ids"]]
    hashes = {record["experiment"]: {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(record["models"]).glob("actor_agent*.pt")} for record in manifest["runs"]}
    baseline_kind = test.get("baseline_kind", "baseline")
    if baseline_kind not in ("baseline", "wind_seeking_capped"):
        raise ValueError("baseline_kind must be baseline or wind_seeking_capped.")
    baseline_source = ROOT / ("wind_farm_env_jack.py" if baseline_kind == "baseline"
                              else "evaluate_wind_farm.py")
    identity = dict(test=test, models=hashes, layout=manifest["train"]["layout_d"],
                    baseline_sha256=hashlib.sha256(baseline_source.read_bytes()).hexdigest(),
                    environment_sha256=hashlib.sha256((ROOT/"wind_farm_env.py").read_bytes()).hexdigest(),
                    wind_generator_sha256=hashlib.sha256((ROOT/"wind_profiles.py").read_bytes()).hexdigest())
    tag = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    output = Path(manifest_path).parent / f"final_test_{tag}"
    output.mkdir(exist_ok=True)
    _json(output / "scenarios.json", scenarios)
    _json(output / "settings.json", identity)
    cache_path = output / "energies.json"
    # Profile counts can grow without repeating completed simulations for the
    # same checkpoint, wind distribution, and environment implementation.
    shared_identity = dict(identity, test={k: v for k, v in test.items() if k != "episode_ids"})
    shared_tag = hashlib.sha256(json.dumps(shared_identity, sort_keys=True).encode()).hexdigest()[:12]
    shared_cache_path = output.parent / f"final_test_cache_{shared_tag}.json"
    cache = json.loads(shared_cache_path.read_text()) if shared_cache_path.exists() else {}
    if cache_path.exists():
        cache.update(json.loads(cache_path.read_text()))
    options = dict(episode_length=int(round(duration/dt)), dt=dt,
        layout=manifest["train"]["layout_d"], wind_speed=test["speed_mid"],
        wind_direction=test["direction_mid"])
    jobs = []
    for index, scenario in enumerate(scenarios):
        key = f"baseline:{scenario['scenario_id']}"
        jobs.append((key, baseline_kind, manifest["runs"][0]["models"], scenario,
                     manifest["runs"][index % len(manifest["runs"])]["cpus"]))
    for record in manifest["runs"]:
        for scenario in scenarios:
            jobs.append((f"{record['setup']}:{scenario['scenario_id']}", "policy",
                         record["models"], scenario, record["cpus"]))
    pending = [job for job in jobs if job[0] not in cache]
    if int(max_workers) != max_workers or max_workers < 1:
        raise ValueError("max_workers must be a positive integer.")
    if pending:
        with _thread_limits(1):
            pool = ProcessPoolExecutor(max_workers=min(int(max_workers), len(pending),
                                                       len(os.sched_getaffinity(0))),
                                       mp_context=mp.get_context("spawn"))
            try:
                futures = {pool.submit(_test_job, kind, models, str(Path(mappo_path).resolve()),
                           scenario, options, cpus): key
                           for key, kind, models, scenario, cpus in pending}
                for future in as_completed(futures):
                    cache[futures[future]] = float(future.result())
                    _json(cache_path, cache)
                    _json(shared_cache_path, cache)
                    complete = sum(key in cache for key, *_ in jobs)
                    print(f"Final tests: {complete}/{len(jobs)} complete", flush=True)
            except BaseException:
                for process in list((pool._processes or {}).values()):
                    if process.is_alive():
                        process.terminate()
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
    # Keep each ensemble's artifact complete and share its completed profiles
    # with later, larger ensembles using the same checkpoint and wind settings.
    _json(cache_path, {key: cache[key] for key, *_ in jobs})
    _json(shared_cache_path, cache)
    trials, summary = [], []
    baseline = np.array([cache[f"baseline:{s['scenario_id']}"] for s in scenarios])
    for record in manifest["runs"]:
        energies = np.array([cache[f"{record['setup']}:{s['scenario_id']}"] for s in scenarios])
        gains = 100*(energies/baseline-1)
        for scenario, energy, reference, gain in zip(scenarios, energies, baseline, gains):
            trials.append(dict(setup=record["setup"], shared_weight=record["shared_weight"],
                scenario_id=scenario["scenario_id"], episode_id=scenario["episode_id"],
                policy_mwh=float(energy), baseline_mwh=float(reference), gain_percent=float(gain)))
        summary.append(dict(setup=record["setup"], individual_weight=record["individual_weight"],
            shared_weight=record["shared_weight"], test_profiles=len(scenarios),
            mean_policy_mwh=float(energies.mean()),
            std_policy_mwh=float(energies.std(ddof=1)) if len(energies)>1 else 0.,
            mean_baseline_mwh=float(baseline.mean()), mean_gain_percent=float(gains.mean()),
            worst_gain_percent=float(gains.min())))
    for name, values in (("per_profile.csv", trials), ("summary.csv", summary)):
        with (output/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    return {"summary": summary, "trials": trials, "output_dir": str(output)}


def continue_sweep(manifest_path, additional_updates=10, directory=None):
    """Continue every completed setup into a new sweep; keep source checkpoints."""
    from datetime import datetime
    source = Path(manifest_path).resolve()
    previous = json.loads(source.read_text())
    if int(additional_updates) != additional_updates or additional_updates < 1:
        raise ValueError("additional_updates must be a positive integer.")
    train = dict(previous["train"])
    rollout = int(train["rollout_length"]) if train.get("training_mode") == "persistent_rollout" else int(train["episode_length"])
    train["num_env_steps"] = int(additional_updates) * rollout * train["episode_workers"]
    if directory is None:
        directory = source.parent.parent / ("six_turbine_continue_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    return launch_sweep(
        train, [r["shared_weight"] for r in previous["runs"]],
        [r["cpus"] for r in previous["runs"]], ROOT / "vendor/light_mappo", directory,
        eval_every_updates=previous.get("checkpoint_eval_every_updates", 1),
        resume_manifest=source)
