"""--eval-wind-knot-interval: slow training wind, unchanged evaluation scenarios.

python -m unittest test_eval_wind_knot -v
"""

from argparse import Namespace
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
from evaluate_wind_farm import evaluate_episode, evaluation_scenarios
from train_mappo import make_wind_configs
from turbine_graph import load_layout
from wind_farm_env import WindFarmEnv


def args(train_interval, eval_interval=None):
    return Namespace(wind_mode="both", wind_speed_min=6.0, wind_speed_max=10.0,
                     wind_direction_half_width=20.0, wind_knot_interval=train_interval,
                     eval_wind_knot_interval=eval_interval, wind_seed=1, eval_wind_seed=1)


def env_for(config, stream):
    spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
    return WindFarmEnv(400, 4.0, 8.0, 270.0, layout=spec.positions_d, wind_config=config, wind_stream=stream,
                       action_mode="offset", max_yaw_offset=45.0)


class EvalWindKnotTests(unittest.TestCase):
    def test_evaluation_keeps_todays_scenarios_with_slow_training_wind(self):
        today_train, today_eval = make_wind_configs(args(120.0))
        slow_train, slow_eval = make_wind_configs(args(1600.0, 120.0))
        self.assertEqual(slow_eval.to_dict(), today_eval.to_dict())
        self.assertEqual(slow_train.knot_interval_s, 1600.0)
        today = [s.to_dict() for s in evaluation_scenarios(env_for(today_eval, 1), 3)]
        slow = [s.to_dict() for s in evaluation_scenarios(env_for(slow_eval, 1), 3)]
        self.assertEqual(slow, today)
        self.assertEqual(slow[0]["scenario_id"], "wind-e000000-174055e07943de45")
        # Default: evaluation follows the training interval (today's behaviour).
        _, follow = make_wind_configs(args(1600.0))
        self.assertEqual(follow.knot_interval_s, 1600.0)
        # Slow training episodes: knots at 0 and 1600 s only, a linear drift within +/-20 deg.
        env = env_for(slow_train, 0)
        for k in range(3):
            s = env.make_scenario(episode_id=k)
            self.assertEqual(list(s.times_s), [0.0, 1600.0])
            d = np.asarray(s.directions_deg)
            self.assertTrue(np.all(np.abs(d - 270.0) <= 20.0 + 1e-9))
            print(f"\n  training scenario {k}: direction {d[0]:.1f} -> {d[-1]:.1f} deg, "
                  f"speed {s.speeds_m_s[0]:.2f} -> {s.speeds_m_s[-1]:.2f} m/s")

    def test_scenario_zero_benchmark_unchanged(self):
        _, slow_eval = make_wind_configs(args(1600.0, 120.0))
        env = env_for(slow_eval, 1)
        try:
            result = evaluate_episode(env, scenario=env.make_scenario(episode_id=0), wind_aligned=True)
        finally:
            env.close()
        self.assertAlmostEqual(result["farm_energy_mwh"], 6.77997185912854, places=9)


if __name__ == "__main__":
    unittest.main()
