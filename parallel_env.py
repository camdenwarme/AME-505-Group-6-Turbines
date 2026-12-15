"""Run each training episode's simulator in its own process (--parallel-episodes on).

Adapted from Jack's ProcessVecEnv (branch mappo_4_turbines_jack, parallel_env.py):
spawn context, one worker process per environment, a barrier after every step
(every worker gets its action before any result is read) and per-worker thread
limits. Unlike that version, a worker resets its environment as soon as the
episode ends, exactly like light_mappo's DummyVecEnv. SharedCriticRunner and
light_mappo's run loop are therefore unchanged, and a run gives the same results
as the sequential DummyVecEnv path; only the wall time differs.

The operating system schedules the workers across the cores the parent process
may use (child processes inherit its CPU affinity).
"""

from contextlib import contextmanager
from dataclasses import dataclass
import multiprocessing as mp
import os
import time
import traceback

_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS")
# Attributes the runner and train_mappo.py read from envs.envs[i].
_METADATA = ("action_space", "observation_space", "share_observation_space", "dt",
             "episode_length", "num_agents", "remaining_time_index", "layout_d",
             "total_rated_power_w", "graph", "individual_reward", "action_mode",
             "max_yaw_offset", "yaw_rate_limit", "wake_weighting", "power_term",
             "ambient_wind_obs", "local_features",
             "actor_wake_features", "wake_credit_scale",
             "yaw_prior", "yaw_prior_table")


@contextmanager
def _thread_limits(threads):
    # Set before spawning: unpickling the factory can import NumPy before the
    # worker function starts. Restore the parent's environment afterwards.
    previous = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = str(threads)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@dataclass
class WindFarmFactory:
    """Builds and seeds one training WindFarmEnv inside a worker."""
    args: tuple
    kwargs: dict
    seed: int

    def __call__(self):
        from wind_farm_env import WindFarmEnv
        env = WindFarmEnv(*self.args, **self.kwargs)
        env.seed(self.seed)
        return env


def _worker(connection, factory, gamma, threads):
    env = None
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = str(threads)
        try:
            import torch
            torch.set_num_threads(threads)
        except ImportError:
            pass
        env = factory()

        def snapshot():
            scenario = getattr(env, "wind_scenario", None)
            return (env.get_centralized_obs(), env.get_individual_baseline_values(gamma),
                    None if scenario is None else scenario.to_dict())

        metadata = {name: getattr(env, name) for name in _METADATA if hasattr(env, name)}
        metadata["pid"] = os.getpid()
        connection.send((True, metadata))
        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            if command == "reset":
                result = (env.reset(), snapshot())
            elif command == "step":
                import numpy as np
                obs, reward, done, info = env.step(payload)
                # Same rule as DummyVecEnv: reset once every agent is done.
                if np.all(done):
                    obs = env.reset()
                result = (obs, reward, done, info, snapshot())
            else:
                raise ValueError(f"Unknown worker command: {command}")
            connection.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            connection.send((False, traceback.format_exc()))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class _WindScenarioView:
    def __init__(self, scenario):
        self._scenario = scenario

    def to_dict(self):
        return self._scenario


class _EnvSnapshot:
    """Parent-side read-only view of one worker's environment."""

    def __init__(self, metadata, gamma):
        self.__dict__.update(metadata)
        self._gamma = gamma
        self._central = self._reference = None
        self.wind_scenario = None

    def update(self, snapshot):
        self._central, self._reference, scenario = snapshot
        self.wind_scenario = None if scenario is None else _WindScenarioView(scenario)

    def get_centralized_obs(self):
        return self._central

    def get_individual_baseline_values(self, gamma):
        if gamma != self._gamma:
            raise ValueError("Worker baseline values were computed for a different gamma.")
        return self._reference


class ProcessVecEnv:
    """DummyVecEnv-compatible environments, one spawned process each."""

    def __init__(self, factories, gamma=1.0, threads=1, timeout=600.0):
        if not factories or threads < 1 or timeout <= 0:
            raise ValueError("Use at least one environment, positive threads and timeout.")
        self.timeout = timeout
        self.connections, self.processes, self.envs = [], [], []
        self.closed = False
        context = mp.get_context("spawn")
        try:
            with _thread_limits(threads):
                for factory in factories:
                    parent, child = context.Pipe()
                    process = context.Process(target=_worker, args=(child, factory, gamma, threads),
                                              daemon=True)
                    try:
                        process.start()
                    except BaseException:
                        parent.close()
                        raise
                    finally:
                        child.close()
                    self.connections.append(parent)
                    self.processes.append(process)
            for i in range(len(factories)):
                self.envs.append(_EnvSnapshot(self._receive(i), gamma))
            env = self.envs[0]
            self.num_envs = len(self.envs)
            self.observation_space = env.observation_space
            self.share_observation_space = env.share_observation_space
            self.action_space = env.action_space
            self.worker_pids = [env.pid for env in self.envs]
        except BaseException:
            self.close()
            raise

    def _receive(self, index):
        connection, process = self.connections[index], self.processes[index]
        deadline = time.monotonic() + self.timeout
        while not connection.poll(0.1):
            if not process.is_alive():
                raise RuntimeError(f"Episode worker {index} exited with code {process.exitcode}.")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Episode worker {index} exceeded {self.timeout:g} seconds.")
        try:
            ok, result = connection.recv()
        except EOFError as exc:
            raise RuntimeError(f"Episode worker {index} disconnected.") from exc
        if not ok:
            raise RuntimeError(f"Episode worker {index} failed:\n{result}")
        return result

    def reset(self):
        import numpy as np
        for connection in self.connections:
            connection.send(("reset", None))
        results = [self._receive(i) for i in range(self.num_envs)]
        for env, (_, snapshot) in zip(self.envs, results):
            env.update(snapshot)
        return np.array([obs for obs, _ in results])

    def step(self, actions):
        import numpy as np
        if len(actions) != self.num_envs:
            raise ValueError("Provide actions for every episode worker.")
        for connection, action in zip(self.connections, actions):
            connection.send(("step", action))
        results = [self._receive(i) for i in range(self.num_envs)]
        for env, result in zip(self.envs, results):
            env.update(result[4])
        # Same conversion as DummyVecEnv.step_wait.
        return tuple(map(np.array, zip(*(result[:4] for result in results))))

    def close(self):
        if self.closed:
            return
        self.closed = True
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (OSError, EOFError):
                pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        for connection in self.connections:
            connection.close()
