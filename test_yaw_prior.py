"""--yaw-prior lut: residual offset targets on a FLORIS yaw lookup table.

python -m unittest test_yaw_prior -v
"""

from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
import eval_lut_controller
from turbine_graph import TurbineGraph, load_layout
from wind_farm_env import WindFarmEnv
from wind_profiles import WindScenario
from yaw_prior import load_lut

SIX = load_layout(ROOT / "layouts" / "six_turbines_close.json")
GRAPH = TurbineGraph.from_layout(SIX, hops=1, messages="both")
TABLE = load_lut(ROOT / "luts" / "six_turbines_close_floris_8ms.csv")
STEPS = 12
SCENARIO = WindScenario([0, 24.0, STEPS * 4.0], [8, 7, 9], [262, 278, 285], mode="both")


def env_six(**kwargs):
    return WindFarmEnv(episode_length=STEPS, layout=SIX.positions_d, action_mode="offset",
                       max_yaw_offset=45.0, yaw_rate_limit=3.0, **kwargs)


def rollout(env, policy):
    rows = []
    try:
        obs = env.reset(SCENARIO)
        for _ in range(STEPS):
            obs, reward, _, infos = env.step(policy(env))
            rows.append((obs[:, :3].copy(), reward.copy(),
                         np.array([i["yaw_offset_target_deg"] for i in infos])))
        return rows, infos[0]["episode_energy_j"]
    finally:
        env.close()


class YawPriorTests(unittest.TestCase):
    def test_zero_action_reproduces_the_lut_controller(self):
        prior, e_prior = rollout(env_six(yaw_prior_table=TABLE), lambda env: np.zeros((6, 1)))
        lut, e_lut = rollout(env_six(),
                             lambda env: eval_lut_controller.lut_targets(env.wind_direction)[:, None])
        self.assertEqual(e_prior, e_lut)
        for (o1, r1, t1), (o2, r2, t2) in zip(prior, lut):
            np.testing.assert_array_equal(o1, o2)
            np.testing.assert_array_equal(r1, r2)
            np.testing.assert_array_equal(t1, t2)
        self.assertTrue(np.abs(prior[-1][2]).max() > 10)  # the table really steers here

    def test_targets_are_clipped_at_max_offset(self):
        env = env_six(yaw_prior_table=TABLE)
        try:
            env.reset(SCENARIO)
            prior = env.yaw_prior_deg()
            _, _, _, infos = env.step(np.full((6, 1), 45.0) * np.sign(prior + 1e-9)[:, None])
            targets = np.array([i["yaw_offset_target_deg"] for i in infos])
            for p, t in zip(prior, targets):
                self.assertEqual(abs(t), 45.0) if abs(p) > 0 else self.assertEqual(t, 45.0)
        finally:
            env.close()

    def test_prior_off_while_inactive_matches_no_table(self):
        # The aligned benchmarks run with yaw_prior_active=False: zero actions stay wind-aligned.
        def inactive():
            env = env_six(yaw_prior_table=TABLE)
            env.yaw_prior_active = False
            return env
        a, ea = rollout(inactive(), lambda env: np.zeros((6, 1)))
        b, eb = rollout(env_six(), lambda env: np.zeros((6, 1)))
        self.assertEqual(ea, eb)
        for (o1, r1, _), (o2, r2, _) in zip(a, b):
            np.testing.assert_array_equal(o1, o2)
            np.testing.assert_array_equal(r1, r2)

    def test_sizes_and_feature_values(self):
        for graph in (None, GRAPH):
            plain, lut = env_six(graph=graph), env_six(graph=graph, yaw_prior_table=TABLE)
            try:
                self.assertEqual(lut.local_features, plain.local_features + 1)
                self.assertEqual(lut.observation_space[0].shape[0], plain.observation_space[0].shape[0] + 1)
                self.assertEqual(lut.share_observation_space[0].shape[0],
                                 plain.share_observation_space[0].shape[0] + 6)
                o_plain, o_lut = plain.reset(SCENARIO), lut.reset(SCENARIO)
                expected = eval_lut_controller.lut_targets(lut.wind_direction) / 45.0
                np.testing.assert_allclose(o_lut[:, 3], expected, rtol=1e-6, atol=1e-7)
                np.testing.assert_array_equal(o_lut[:, :3], o_plain[:, :3])
                np.testing.assert_array_equal(o_lut[:, 4:], o_plain[:, 3:])
                c_plain, c_lut = plain.get_centralized_obs(), lut.get_centralized_obs()
                np.testing.assert_allclose(c_lut[c_plain.size:], expected, rtol=1e-6, atol=1e-7)
                np.testing.assert_array_equal(c_lut[:c_plain.size], c_plain)
            finally:
                plain.close()
                lut.close()

    def test_default_unchanged_and_errors(self):
        a, ea = rollout(env_six(), lambda env: np.full((6, 1), 3.0))
        b, eb = rollout(env_six(yaw_prior_table=None), lambda env: np.full((6, 1), 3.0))
        self.assertEqual(ea, eb)
        for x, y in zip(a, b):
            for u, v in zip(x, y):
                np.testing.assert_array_equal(u, v)
        with self.assertRaises(ValueError):
            WindFarmEnv(episode_length=2, layout=SIX.positions_d, action_mode="rate", yaw_prior_table=TABLE)
        with self.assertRaises(ValueError):
            WindFarmEnv(episode_length=2, action_mode="offset", yaw_prior_table=TABLE)  # 4 turbines, 6 columns
        python = sys.executable
        for extra, message in ((["--action-mode", "offset"], "requires --yaw-prior-file"),
                               (["--yaw-prior-file", "luts/six_turbines_close_floris_8ms.csv"],
                                "requires --action-mode offset")):
            result = subprocess.run([python, str(ROOT / "train_mappo.py"), "--yaw-prior", "lut", *extra],
                                    capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(result.returncode, 2, result.stderr[-500:])
            self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
