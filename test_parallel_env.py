"""ProcessVecEnv (--parallel-episodes on) must match DummyVecEnv step for step.

python -m unittest test_parallel_env -v
"""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
from envs.env_wrappers import DummyVecEnv
from parallel_env import ProcessVecEnv, WindFarmFactory
from turbine_graph import TurbineGraph, load_layout
from wind_farm_env import WindFarmEnv
from wind_profiles import WindProfileConfig


class ParallelMatchesSequentialTests(unittest.TestCase):
    def test_steps_auto_resets_and_snapshots_match(self):
        steps, workers, gamma, seed = 6, 2, 0.99, 3
        spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
        graph = TurbineGraph.from_layout(spec, hops=1, messages="upwind")
        wind = WindProfileConfig(seed=seed, mode="both", direction_half_width=45.0)
        args = (steps, 4.0, 8.0, 270.0)

        def kwargs(index):
            return dict(layout=spec.positions_d, wind_config=wind, wind_stream=0,
                        environment_id=index, graph=graph, individual_reward="delayed_wake",
                        wake_margin_d=1.0, action_mode="offset", max_yaw_offset=30.0,
                        yaw_rate_limit=6.0)

        local = [WindFarmEnv(*args, **kwargs(i)) for i in range(workers)]
        for i, env in enumerate(local):
            env.seed(seed + i * env.num_agents)
        sequential = DummyVecEnv([lambda env=env: env for env in local])
        parallel = ProcessVecEnv([WindFarmFactory(args, kwargs(i), seed + i * local[0].num_agents)
                                  for i in range(workers)], gamma=gamma)
        try:
            self.assertEqual(len(set(parallel.worker_pids)), workers)
            for name in ("dt", "episode_length", "num_agents", "remaining_time_index",
                         "individual_reward", "action_mode", "max_yaw_offset"):
                self.assertEqual(getattr(parallel.envs[0], name), getattr(local[0], name), name)
            self.assertEqual(parallel.envs[0].graph.describe(), graph.describe())

            def check_snapshots():
                for mine, theirs in zip(parallel.envs, sequential.envs):
                    np.testing.assert_array_equal(mine.get_centralized_obs(), theirs.get_centralized_obs())
                    np.testing.assert_array_equal(mine.get_individual_baseline_values(gamma),
                                                  theirs.get_individual_baseline_values(gamma))
                    self.assertEqual(mine.wind_scenario.to_dict(), theirs.wind_scenario.to_dict())

            np.testing.assert_array_equal(parallel.reset(), sequential.reset())
            check_snapshots()
            rng = np.random.default_rng(0)
            # Two and a half episodes: covers both auto-resets.
            for _ in range(steps * 2 + 3):
                actions = rng.uniform(-30, 30, size=(workers, local[0].num_agents, 1))
                ours, reference = parallel.step(actions), sequential.step(actions)
                for mine, theirs in zip(ours[:3], reference[:3]):
                    np.testing.assert_array_equal(mine, theirs)
                self.assertEqual(ours[3].shape, reference[3].shape)
                for env_index in range(workers):
                    for mine, theirs in zip(ours[3][env_index], reference[3][env_index]):
                        self.assertEqual(mine.keys(), theirs.keys())
                        for key in ("team_reward", "farm_power_w", "scenario_id", "wake_sources",
                                    "episode_energy_j", "wind_scenario"):
                            if key in theirs:
                                self.assertEqual(mine[key], theirs[key], key)
                check_snapshots()
        finally:
            parallel.close()
            sequential.close()
        self.assertTrue(all(not process.is_alive() for process in parallel.processes))


if __name__ == "__main__":
    unittest.main()
