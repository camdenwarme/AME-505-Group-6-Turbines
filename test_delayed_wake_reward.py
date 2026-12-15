"""Checks for the experimental delayed downstream reward (--individual-reward delayed_wake).

python -m unittest test_delayed_wake_reward -v
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "light_mappo"))
from shared_critic_runner import _delayed_wake_rewards
from wind_farm_env import WindFarmEnv
from wind_profiles import WindScenario


class DelayedCreditTests(unittest.TestCase):
    def test_downstream_energy_is_credited_to_release_step(self):
        steps, envs, n = 10, 1, 3
        own = np.zeros((steps, envs, n, 1), np.float32)
        own[:, 0, 0, 0], own[:, 0, 1, 0], own[:, 0, 2, 0] = 1.0, 0.5, 0.25
        sources = [[[[] for _ in range(n)]] for _ in range(steps)]
        sources[6][0][1] = [(0, 3.6)]          # 0's wake reaches 1 at step 6, left at step 2
        sources[1][0][2] = [(0, 2.2), (1, 1.0)]  # released before step 0 for 0 -> no credit
        rewards, tail = _delayed_wake_rewards(own, sources)
        expected = own.copy()
        expected[2, 0, 0, 0] += 0.5
        expected[0, 0, 1, 0] += 0.25
        np.testing.assert_allclose(rewards, expected)
        np.testing.assert_array_equal(tail, [4])
        # The input is not modified.
        self.assertEqual(float(own[2, 0, 0, 0]), 1.0)

    def test_weights_multiply_the_credit_and_pairs_count_as_one(self):
        steps, envs, n = 10, 1, 3
        own = np.zeros((steps, envs, n, 1), np.float32)
        own[:, 0, 1, 0], own[:, 0, 2, 0] = 0.5, 0.25
        weighted = [[[[] for _ in range(n)]] for _ in range(steps)]
        weighted[6][0][1] = [(0, 3.6, 0.4)]
        weighted[7][0][2] = [(0, 3.0, 0.2), (1, 2.0, 1.0)]
        rewards, tail = _delayed_wake_rewards(own, weighted)
        expected = own.copy()
        expected[2, 0, 0, 0] += 0.4 * 0.5
        expected[4, 0, 0, 0] += 0.2 * 0.25
        expected[5, 0, 1, 0] += 0.25
        np.testing.assert_allclose(rewards, expected, rtol=1e-6)
        np.testing.assert_array_equal(tail, [4])
        # (i, age, 1.0) gives exactly the same result as the older (i, age) pairs.
        pairs = [[[[s[:2] for s in sources] for sources in env] for env in step] for step in weighted]
        ones = [[[[(*s[:2], 1.0) for s in sources] for sources in env] for env in step] for step in weighted]
        np.testing.assert_array_equal(_delayed_wake_rewards(own, pairs)[0],
                                      _delayed_wake_rewards(own, ones)[0])

    def test_zero_individual_reference(self):
        from types import SimpleNamespace
        from shared_critic_runner import SharedCriticRunner
        runner = SimpleNamespace(individual_reference_mode="zero", n_rollout_threads=2, num_agents=3)
        references = SharedCriticRunner._individual_references(runner)
        np.testing.assert_array_equal(references, np.zeros((2, 3, 1), np.float32))

    def test_no_contact_means_own_reward_and_no_tail(self):
        own = np.random.default_rng(0).random((5, 2, 2, 1)).astype(np.float32)
        sources = [[[[], []] for _ in range(2)] for _ in range(5)]
        rewards, tail = _delayed_wake_rewards(own, sources)
        np.testing.assert_allclose(rewards, own)
        np.testing.assert_array_equal(tail, [0, 0])


class WakeMembershipTests(unittest.TestCase):
    def _run(self, scenario, steps, actions=None, **kwargs):
        env = WindFarmEnv(episode_length=steps, individual_reward="delayed_wake", **kwargs)
        masks, ages, infos, rewards = [], [], [], []
        try:
            env.reset(scenario)
            for step in range(steps):
                act = np.zeros((env.num_agents, 1)) if actions is None else actions(step)
                _, reward, _, info = env.step(act)
                masks.append(env._wake_mask.copy())
                ages.append(env._wake_age.copy())
                infos.append(info)
                rewards.append(reward)
            central = env.get_centralized_obs()
        finally:
            env.close()
        return env, masks, ages, infos, rewards, central

    def test_constant_west_wind_pairs_age_and_critic_state(self):
        steps = 6
        scenario = WindScenario([0, steps * 4.0], [8, 8], [270, 270], mode="direction")
        env, masks, ages, infos, rewards, central = self._run(scenario, steps)
        expected = np.zeros((4, 4), bool)
        expected[0, 2] = expected[1, 3] = True
        np.testing.assert_array_equal(masks[-1], expected)
        # 5 D (990 m) at 8 m/s in 4 s steps is about 31 steps.
        self.assertAlmostEqual(ages[-1][0, 2], 990 / 8 / 4, delta=1.5)
        self.assertEqual(infos[-1][2]["wake_sources"][0][0], 0)
        self.assertEqual(infos[-1][0]["wake_sources"], [])
        self.assertEqual(central.shape, env.share_observation_space[0].shape)
        np.testing.assert_array_equal(central[-16:], expected.reshape(-1).astype(np.float32))

    def test_south_wind_pairs_and_own_rewards_unchanged(self):
        steps = 4
        scenario = WindScenario([0, steps * 4.0], [8, 8], [180, 180], mode="direction")
        _, masks, _, _, delayed_rewards, _ = self._run(scenario, steps)
        expected = np.zeros((4, 4), bool)
        expected[0, 1] = expected[2, 3] = True
        np.testing.assert_array_equal(masks[-1], expected)
        own = WindFarmEnv(episode_length=steps)
        try:
            own.reset(scenario)
            for step in range(steps):
                _, reward, _, info = own.step(np.zeros((4, 1)))
                np.testing.assert_allclose(reward, delayed_rewards[step])
                self.assertNotIn("wake_sources", info[0])
        finally:
            own.close()

    def test_direction_change_moves_contact_after_travel_time(self):
        steps = 80
        scenario = WindScenario([0, 8, steps * 4.0], [8, 8, 8], [270, 180, 180], mode="direction")
        _, masks, _, _, _, _ = self._run(scenario, steps)
        # Right after the change the old west-wind wake is still on its way to T3.
        self.assertTrue(masks[4][0, 2])
        # Long after it, only the south-wind pairs remain.
        self.assertFalse(masks[-1][0, 2])
        self.assertTrue(masks[-1][0, 1])

    def test_baseline_value_adds_waked_turbines(self):
        steps = 3
        scenario = WindScenario([0, steps * 4.0], [8, 8], [270, 270], mode="direction")
        env = WindFarmEnv(episode_length=steps, individual_reward="delayed_wake")
        plain = WindFarmEnv(episode_length=steps)
        try:
            env.reset(scenario)
            plain.reset(scenario)
            delayed, own = env.get_individual_baseline_values(1.0), plain.get_individual_baseline_values(1.0)
            # West wind: 0 wakes 2 and 1 wakes 3; the downstream pair is unchanged.
            np.testing.assert_allclose(delayed[[2, 3]], own[[2, 3]])
            np.testing.assert_allclose(delayed[0], own[0] + own[2], rtol=1e-6)
            np.testing.assert_allclose(delayed[1], own[1] + own[3], rtol=1e-6)
        finally:
            env.close()
            plain.close()

    def test_binary_weights_are_the_mask(self):
        steps = 6
        scenario = WindScenario([0, steps * 4.0], [8, 8], [270, 270], mode="direction")
        env, masks, _, infos, _, central = self._run(scenario, steps)
        np.testing.assert_array_equal(env._wake_weight, masks[-1].astype(float))
        self.assertEqual(infos[-1][2]["wake_sources"][0][2], 1.0)


class GaussianWeightTests(unittest.TestCase):
    def test_profile_centreline_decay_and_narrow_near_wake(self):
        env = WindFarmEnv(episode_length=2, individual_reward="delayed_wake", wake_weighting="gaussian")
        d = 198.0
        ct = float(np.interp(8.0, env._ct_speeds, env._ct_values))
        along = 2.5 * d
        self.assertAlmostEqual(float(env._gaussian_weight(along, 0.0, ct, d)), 1.0)
        gaps = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * d
        weights = env._gaussian_weight(along, gaps, ct, d)
        self.assertTrue(np.all(np.diff(weights) < 0))
        self.assertLess(float(weights[-1]), 0.05)

    def test_gaussian_weights_ignore_the_source_yaw(self):
        steps = 12
        scenario = WindScenario([0, steps * 4.0], [8, 8], [270, 270], mode="direction")
        results = []
        for offset in (0.0, 25.0):
            env = WindFarmEnv(episode_length=steps, individual_reward="delayed_wake",
                              wake_weighting="gaussian", action_mode="offset", wake_margin_d=1.0)
            try:
                env.reset(scenario)
                for _ in range(steps):
                    _, _, _, infos = env.step(np.array([[offset], [0.0], [0.0], [0.0]]))
                results.append((env._wake_mask.copy(), env._wake_weight.copy(), env.get_centralized_obs()[-16:],
                                env.get_individual_baseline_values(1.0), infos))
            finally:
                env.close()
        (mask, weight, central, _, infos), (mask_yawed, weight_yawed, _, _, _) = results
        self.assertTrue(mask[0, 2])
        np.testing.assert_array_equal(mask, mask_yawed)
        np.testing.assert_allclose(weight, weight_yawed)
        self.assertTrue(np.all((weight > 0) == mask) and np.all(weight <= 1.0))
        np.testing.assert_allclose(central, weight.reshape(-1), rtol=1e-6)
        self.assertAlmostEqual(infos[2]["wake_sources"][0][2], weight[0, 2])


class PowerTermTests(unittest.TestCase):
    def test_instantaneous_rewards_are_measured_power(self):
        steps = 3
        scenario = WindScenario([0, steps * 4.0], [8, 8], [270, 270], mode="direction")
        actions = np.array([[2.0], [-1.0], [0.0], [1.0]])
        out = {}
        for term in ("interval", "instantaneous"):
            env = WindFarmEnv(episode_length=steps, power_term=term)
            try:
                env.reset(scenario)
                rows = []
                for _ in range(steps):
                    _, reward, _, infos = env.step(actions)
                    rows.append((reward.copy(), infos))
                out[term] = rows
            finally:
                env.close()
        for (interval, i_infos), (instant, infos) in zip(out["interval"], out["instantaneous"]):
            power = np.array([info["turbine_power_w"] for info in infos])
            np.testing.assert_allclose(instant[:, 0], power / 10e6, rtol=1e-6)
            self.assertAlmostEqual(infos[0]["team_reward"], infos[0]["farm_power_w"] / 40e6)
            # Energy bookkeeping is the same in both modes.
            self.assertEqual(infos[0]["episode_energy_j"], i_infos[0]["episode_energy_j"])
            np.testing.assert_allclose(interval[:, 0], [info["turbine_interval_energy_j"] / 40e6
                                                        for info in i_infos], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
