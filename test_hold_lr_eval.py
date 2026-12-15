"""--exploration-hold, --lr-final-fraction, --eval-scenarios.

python -m unittest test_hold_lr_eval -v
"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
from bounded_action_head import TanhBoundedActionHead
from evaluate_wind_farm import evaluation_scenarios
from shared_critic_runner import HeldExplorationNoise, _make_lr_decay
from wind_farm_env import WindFarmEnv
from wind_profiles import WindProfileConfig


class _Gaussian(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = torch.nn.Linear(3, 1)
        self.logstd = torch.nn.Parameter(torch.tensor([np.log(5.0)], dtype=torch.float32))

    def forward(self, x):
        return torch.distributions.Normal(self.mean(x), self.logstd.exp().expand(x.shape[0], 1))


class ExplorationHoldTests(unittest.TestCase):
    def test_draws_are_held_within_blocks_and_redrawn_at_edges_and_resets(self):
        self.assertIsNone(HeldExplorationNoise(1, (2, 6, 1), "cpu").draw(0))  # K = 1: today's path
        held = HeldExplorationNoise(3, (2, 6, 1), "cpu")
        draws = [held.draw(step).clone() for step in range(7)]
        for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
            self.assertTrue(torch.equal(draws[a], draws[b]))
        for a, b in ((2, 3), (5, 6)):
            self.assertFalse(torch.equal(draws[a], draws[b]))
        self.assertFalse(torch.equal(draws[0][0], draws[0][1]))  # one draw per env
        self.assertFalse(torch.equal(draws[0][:, 0], draws[0][:, 1]))  # and per turbine
        after_reset = held.draw(0)  # new episode: always redrawn, even mid-block
        self.assertFalse(torch.equal(after_reset, draws[6]))
        with self.assertRaises(ValueError):
            HeldExplorationNoise(0, (1, 1, 1), "cpu")

    def test_head_uses_held_draw_in_pre_squash_space_and_greedy_ignores_it(self):
        torch.manual_seed(0)
        head = TanhBoundedActionHead(_Gaussian(), [-45.0], [45.0])
        x = torch.randn(4, 3)
        eps = torch.randn(4, 1)
        distribution = head.action_out(x)
        head.held_noise = eps
        action, log_prob = head(x)
        expected = head._transform(distribution.mean + distribution.stddev * eps)
        torch.testing.assert_close(action, expected)
        torch.testing.assert_close(log_prob, head._log_prob(distribution, action))  # same density as today
        greedy, _ = head(x, deterministic=True)
        torch.testing.assert_close(greedy, head._transform(distribution.mean))
        # Without a held draw the head samples exactly as before.
        head.held_noise = None
        torch.manual_seed(7)
        a, _ = head(x)
        torch.manual_seed(7)
        b = head._transform(head.action_out(x).sample())
        torch.testing.assert_close(a, b)


class LrScheduleTests(unittest.TestCase):
    def test_linear_from_lr_to_fraction(self):
        param = torch.nn.Parameter(torch.zeros(1))
        policy = SimpleNamespace(lr=3e-4, critic_lr=2e-4,
                                 actor_optimizer=torch.optim.Adam([param], lr=3e-4),
                                 critic_optimizer=torch.optim.Adam([param], lr=2e-4))
        decay = _make_lr_decay(policy, 0.3)
        for episode, factor in ((0, 1.0), (75, 0.65), (150, 0.3)):
            decay(episode, 150)
            self.assertAlmostEqual(policy.actor_optimizer.param_groups[0]["lr"], 3e-4 * factor)
            self.assertAlmostEqual(policy.critic_optimizer.param_groups[0]["lr"], 2e-4 * factor)
        # f = 0 matches light_mappo's update_linear_schedule.
        from utils.util import update_linear_schedule
        zero = _make_lr_decay(policy, 0.0)
        reference = torch.optim.Adam([param], lr=3e-4)
        for episode in (0, 37, 149):
            zero(episode, 150)
            update_linear_schedule(reference, episode, 150, 3e-4)
            self.assertAlmostEqual(policy.actor_optimizer.param_groups[0]["lr"], reference.param_groups[0]["lr"])


class EvalScenarioTests(unittest.TestCase):
    def test_scenario_zero_unchanged_and_extra_scenarios_distinct(self):
        wind = WindProfileConfig(mode="both", seed=1, speed_min=6.0, speed_max=10.0,
                                 direction_half_width=20.0, knot_interval_s=120.0)
        env = WindFarmEnv(400, 4.0, 8.0, 270.0, wind_config=wind, wind_stream=1)
        one, three = evaluation_scenarios(env, 1), evaluation_scenarios(env, 3)
        self.assertEqual(one[0].scenario_id, "wind-e000000-174055e07943de45")
        self.assertEqual(one[0].to_dict(), env.make_scenario(episode_id=0).to_dict())
        self.assertEqual(three[0].to_dict(), one[0].to_dict())
        self.assertEqual(len({s.scenario_id for s in three}), 3)
        self.assertFalse(np.allclose(three[1].directions_deg, three[2].directions_deg))
        with self.assertRaises(ValueError):
            evaluation_scenarios(env, 0)


if __name__ == "__main__":
    unittest.main()
