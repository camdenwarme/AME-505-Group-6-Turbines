"""--actor-layers: deepen only the actors' MLP.

python -m unittest test_actor_layers -v
"""

import copy
import dataclasses
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from gym import spaces

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "light_mappo"))
from config import get_config
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from graph_actor import GraphActorBase
from shared_critic_runner import deepen_actor_mlp
from turbine_graph import TurbineGraph, load_layout


def make_args(layer_n=1):
    args = get_config().parse_args(["--hidden_size", "96", "--layer_N", str(layer_n),
                                    "--algorithm_name", "rmappo", "--use_recurrent_policy"])
    args.use_feature_normalization = True
    return args


def count(module):
    return sum(p.numel() for p in module.parameters())


class ActorLayersTests(unittest.TestCase):
    def test_plain_actor_gains_one_layer_and_critic_is_unchanged(self):
        torch.manual_seed(0)
        args = make_args()
        obs = spaces.Box(-np.inf, np.inf, (6,), np.float32)
        cent = spaces.Box(-np.inf, np.inf, (40,), np.float32)
        act = spaces.Box(-45, 45, (1,), np.float32)
        policy = RMAPPOPolicy(args, obs, cent, act)
        actor_before, critic_before = count(policy.actor), count(policy.critic)
        deep_args = copy.copy(args)
        deep_args.layer_N = 2
        deepen_actor_mlp(policy, deep_args, obs)
        hidden_layer = 96 * 96 + 96 + 2 * 96  # Linear + LayerNorm of one MLP hidden layer
        self.assertEqual(count(policy.actor) - actor_before, hidden_layer)
        self.assertEqual(count(policy.critic), critic_before)
        self.assertEqual(len(policy.actor.base.mlp.fc2), 2)
        optimized = {id(p) for group in policy.actor_optimizer.param_groups for p in group["params"]}
        self.assertEqual(optimized, {id(p) for p in policy.actor.parameters()})
        out, _, _ = policy.actor(torch.zeros(3, 6), torch.zeros(3, 1, 96), torch.ones(3, 1))
        self.assertEqual(tuple(out.shape), (3, 1))

    def test_graph_actor_depth_follows_its_args(self):
        spec = load_layout(ROOT / "layouts" / "six_turbines_close.json")
        graph = TurbineGraph.from_layout(spec, hops=1, messages="both")
        actor_spec = dataclasses.replace(graph.spec, local_features=6)
        one = GraphActorBase(make_args(1), actor_spec, 64, 4, 1)
        two = GraphActorBase(make_args(2), actor_spec, 64, 4, 1)
        self.assertEqual(count(two) - count(one), 96 * 96 + 96 + 2 * 96)
        obs = torch.zeros(5, actor_spec.size)
        self.assertEqual(tuple(two(obs).shape), (5, 96))


if __name__ == "__main__":
    unittest.main()
