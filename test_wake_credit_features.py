"""--wake-credit-scale and --actor-wake-features.

python -m unittest test_wake_credit_features -v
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
from shared_critic_runner import _delayed_wake_rewards
from turbine_graph import TurbineGraph, load_layout
from wind_farm_env import WindFarmEnv
from wind_profiles import WindScenario

SIX = load_layout(ROOT / "layouts" / "six_turbines_close.json")
GRAPH = TurbineGraph.from_layout(SIX, hops=1, messages="both")


def six_env(**kwargs):
    return WindFarmEnv(episode_length=4, layout=SIX.positions_d, individual_reward="delayed_wake",
                       wake_weighting="gaussian", wake_margin_d=1.0, action_mode="offset",
                       max_yaw_offset=45.0, **kwargs)


class CreditScaleTests(unittest.TestCase):
    def test_scale_two_doubles_the_downstream_credit_exactly(self):
        rng = np.random.default_rng(0)
        own = rng.random((12, 2, 3, 1)).astype(np.float32)
        sources = [[[[] for _ in range(3)] for _ in range(2)] for _ in range(12)]
        sources[7][0][1] = [(0, 3.4, 0.6)]
        sources[9][1][2] = [(0, 5.0, 0.25), (1, 2.0, 1.0)]
        one, tail1 = _delayed_wake_rewards(own, sources)
        two, tail2 = _delayed_wake_rewards(own, sources, scale=2.0)
        np.testing.assert_array_equal(tail1, tail2)
        np.testing.assert_allclose(two - own, 2.0 * (one - own), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(_delayed_wake_rewards(own, sources, scale=1.0)[0], one)

    def test_scale_two_doubles_the_baseline_downstream_term(self):
        scenario = WindScenario([0, 16.0], [8, 8], [270, 270], mode="direction")
        values = {}
        for name, kwargs in (("own", dict(individual_reward="own")), ("k1", {}), ("k2", dict(wake_credit_scale=2.0))):
            env = six_env(**kwargs) if name != "own" else WindFarmEnv(
                episode_length=4, layout=SIX.positions_d, action_mode="offset", max_yaw_offset=45.0)
            try:
                env.reset(scenario)
                for _ in range(4):
                    env.step(np.zeros((6, 1)))
                    values.setdefault(name, []).append(env.get_individual_baseline_values(0.99))
            finally:
                env.close()
        for own, k1, k2 in zip(values["own"], values["k1"], values["k2"]):
            np.testing.assert_allclose(k2 - own, 2.0 * (k1 - own), rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            WindFarmEnv(episode_length=4, wake_credit_scale=2.0)  # requires delayed_wake


class WakeFeatureTests(unittest.TestCase):
    def test_sizes_with_flags_and_graph(self):
        base_central = None
        for graph in (None, GRAPH):
            base = 3 if graph is None else GRAPH.spec.size
            for ambient in (False, True):
                for wake in (False, True):
                    env = six_env(graph=graph, ambient_wind_obs=ambient, actor_wake_features=wake)
                    try:
                        extra = 3 * ambient + 10 * wake
                        self.assertEqual(env.local_features, 3 + extra)
                        self.assertEqual(env.observation_space[0].shape, (base + extra,))
                        obs = env.reset(WindScenario([0, 16.0], [8, 8], [270, 270], mode="direction"))
                        self.assertEqual(obs.shape, (6, base + extra))
                        central = env.get_centralized_obs().size - 3 * ambient
                        base_central = central if base_central is None else base_central
                        self.assertEqual(central, base_central)  # wake features never reach the critic
                    finally:
                        env.close()

    def test_default_off_is_unchanged(self):
        scenario = WindScenario([0, 16.0], [8, 9], [270, 280], mode="both")
        outs = []
        for kwargs in ({}, dict(actor_wake_features=False, wake_credit_scale=1.0)):
            env = six_env(graph=GRAPH, **kwargs)
            try:
                rows = [env.reset(scenario)]
                for _ in range(4):
                    obs, reward, _, infos = env.step(np.full((6, 1), 5.0))
                    rows += [obs, reward, env.get_centralized_obs(), env.get_individual_baseline_values(0.99)]
                outs.append(rows)
            finally:
                env.close()
        for a, b in zip(*outs):
            np.testing.assert_array_equal(a, b)

    def _two_turbine(self, direction, steps=40):
        env = WindFarmEnv(episode_length=steps, layout=((0, 0), (5, 0)), individual_reward="own",
                          wake_weighting="gaussian", wake_margin_d=2.0, actor_wake_features=True)
        try:
            env.reset(WindScenario([0, steps * 4.0], [8, 8], [direction, direction], mode="direction"))
            for _ in range(steps):
                obs, _, _, _ = env.step(np.zeros((2, 1)))
            return obs, env._wake_weight.copy(), env._wake_offset_d.copy()
        finally:
            env.close()

    def test_waked_turbine_weight_and_offset_sign_flips_when_mirrored(self):
        obs, weight, offset = self._two_turbine(270.0)
        self.assertGreater(weight[0, 1], 0.5)
        self.assertLess(abs(offset[0, 1]), 0.05)
        np.testing.assert_allclose(obs[0, 3:5], [weight[0, 1], offset[0, 1]], rtol=1e-6, atol=1e-7)
        self.assertEqual(float(obs[1, 3]), 0.0)  # T2's wake never reaches T1 (upstream)
        self.assertEqual(float(obs[1, 4]), 0.0)
        _, w260, o260 = self._two_turbine(260.0)
        _, w280, o280 = self._two_turbine(280.0)
        self.assertGreater(abs(o260[0, 1]), 0.3)
        self.assertLess(o260[0, 1] * o280[0, 1], 0.0)
        self.assertAlmostEqual(abs(o260[0, 1]), abs(o280[0, 1]), delta=0.05)
        self.assertAlmostEqual(w260[0, 1], w280[0, 1], delta=0.02)

    def test_graph_actor_reads_wake_features_as_local(self):
        from graph_actor import GraphActorBase
        env = six_env(graph=GRAPH, ambient_wind_obs=True, actor_wake_features=True)
        try:
            obs = env.reset(WindScenario([0, 16.0], [8, 8], [270, 270], mode="direction"))
        finally:
            env.close()
        spec = dataclasses.replace(GRAPH.spec, local_features=env.local_features)
        args = SimpleNamespace(hidden_size=16, layer_N=1, use_ReLU=True, use_orthogonal=True,
                               use_feature_normalization=True, gain=0.01, stacked_frames=1)
        base = GraphActorBase(args, spec, 16, 2, 1)
        local, _, _, adjacency = spec.split(torch.as_tensor(obs))
        self.assertEqual(tuple(local.shape), (6, 16))
        np.testing.assert_array_equal(adjacency.numpy().reshape(6, -1), obs[:, -spec.slots ** 2:])
        out = base(torch.as_tensor(obs, dtype=torch.float32))
        self.assertEqual(tuple(out.shape), (6, 16))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
