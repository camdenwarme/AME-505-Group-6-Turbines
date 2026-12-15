"""--ambient-wind-obs: ambient inflow in each actor's local block and in the critic state.

python -m unittest test_ambient_wind_obs -v
"""

import dataclasses
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
from turbine_graph import TurbineGraph, load_layout
from wind_farm_env import WindFarmEnv
from wind_profiles import WindScenario

STEPS = 3
SCENARIO = WindScenario([0, 4, STEPS * 4.0], [8, 9, 9], [270, 300, 300], mode="both")


def run(graph, ambient):
    spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
    env = WindFarmEnv(episode_length=STEPS, layout=spec.positions_d, graph=graph,
                      individual_reward="delayed_wake", action_mode="offset", max_yaw_offset=45.0,
                      ambient_wind_obs=ambient)
    try:
        out = [(env.reset(SCENARIO), env.get_centralized_obs(), None)]
        for _ in range(STEPS):
            obs, _, _, infos = env.step(np.full((6, 1), 5.0))
            out.append((obs, env.get_centralized_obs(), infos))
        return env, out
    finally:
        env.close()


class AmbientWindObsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
        cls.graph = TurbineGraph.from_layout(spec, hops=1, messages="both")
        cls.runs = {(g, a): run(cls.graph if g else None, a) for g in (False, True) for a in (False, True)}

    def test_sizes_on_off_with_and_without_graph(self):
        n_central = 6 * (4 + len(WindFarmEnv.critic_yaw_history_lags)) + 1 + 36
        for graph_on in (False, True):
            base = self.graph.spec.size if graph_on else 3
            for ambient in (False, True):
                env, out = self.runs[(graph_on, ambient)]
                extra = 3 if ambient else 0
                self.assertEqual(env.observation_space[0].shape, (base + extra,))
                self.assertEqual(env.local_features, 3 + extra)
                self.assertEqual(env.share_observation_space[0].shape, (n_central + extra,))
                for obs, central, _ in out:
                    self.assertEqual(obs.shape, (6, base + extra))
                    self.assertEqual(central.shape, (n_central + extra,))

    def test_values_match_the_scenario_and_default_is_unchanged(self):
        for graph_on in (False, True):
            _, plain = self.runs[(graph_on, False)]
            _, amb = self.runs[(graph_on, True)]
            for (obs_p, cen_p, _), (obs_a, cen_a, infos) in zip(plain, amb):
                np.testing.assert_array_equal(obs_a[:, :3], obs_p[:, :3])
                np.testing.assert_array_equal(obs_a[:, 6:], obs_p[:, 3:])
                time_s = 0.0 if infos is None else infos[0]["time_s"]
                speed, direction = SCENARIO.sample(time_s)
                expected = [speed / 10.0, np.sin(np.deg2rad(direction)), np.cos(np.deg2rad(direction))]
                np.testing.assert_allclose(obs_a[:, 3:6], np.tile(expected, (6, 1)), rtol=1e-5, atol=1e-6)
                if infos is not None:
                    self.assertAlmostEqual(infos[0]["ambient_wind_speed_m_s"], speed, places=5)
                k = 6 * (4 + len(WindFarmEnv.critic_yaw_history_lags)) + 1
                np.testing.assert_array_equal(cen_a[:k], cen_p[:k])
                np.testing.assert_allclose(cen_a[k:k + 3], expected, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(cen_a[k + 3:], cen_p[k:])
        # The scenario turns to 300 deg: the features must follow it.
        _, amb = self.runs[(True, True)]
        self.assertGreater(amb[-1][0][0, 5], amb[0][0][0, 5] + 0.3)  # cos(300) = 0.5 vs cos(270) = 0

    def test_graph_actor_reads_ambient_as_local(self):
        from graph_actor import GraphActorBase
        args = SimpleNamespace(hidden_size=16, layer_N=1, use_ReLU=True, use_orthogonal=True,
                               use_feature_normalization=True, gain=0.01, stacked_frames=1)
        spec = dataclasses.replace(self.graph.spec, local_features=6)
        base = GraphActorBase(args, spec, 16, 2, 1)
        obs = torch.as_tensor(self.runs[(True, True)][1][-1][0], dtype=torch.float32)
        local, nodes, _, adjacency = spec.split(obs)
        self.assertEqual(tuple(local.shape), (6, 6))
        np.testing.assert_array_equal(adjacency.numpy(), self.graph.observe(
            self.runs[(True, False)][1][-1][0][:, :3])[:, -spec.slots ** 2:].reshape(6, spec.slots, spec.slots))
        self.assertEqual(base.local_norm.normalized_shape, (6,))
        out = base(obs)
        self.assertEqual(tuple(out.shape), (6, 16))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
