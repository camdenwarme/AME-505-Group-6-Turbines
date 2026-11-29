"""V8 PPO runner: six individual farm-contribution critics and delayed rewards.

Light_mappo still supplies recurrent actors, PPO, minibatches, and optimizers.
Only reward collection and the individual value reference differ from v7.
"""

import numpy as np
import json
from pathlib import Path
import torch

from shared_critic_runner import SharedCriticRunner


class DelayedRewardRunner(SharedCriticRunner):
    def __init__(self, config):
        if float(getattr(config["all_args"], "team_reward_weight", -1)) != 0.0:
            raise ValueError("V8 delayed reward requires shared weight 0, individual weight 1.")
        super().__init__(config)
        source = getattr(config["all_args"], "init_actors_from", None)
        if source is not None and self.model_dir is None:
            self._initialize_actors(Path(source))

    def _initialize_actors(self, directory):
        """Transfer recurrent actors only; new wind-task critics start fresh."""
        metadata = json.loads((directory / "checkpoint_metadata.json").read_text())
        expected = self._checkpoint_metadata()
        for key in ("num_agents", "actor_observation_shape", "observation_schema",
                    "layout_d", "action_head", "action_mode"):
            observed = metadata.get(key, "yaw_rate" if key == "action_mode" else None)
            if observed != expected.get(key):
                raise ValueError(f"Actor checkpoint has incompatible {key}.")
        saved = json.loads((directory.parent / "config.json").read_text())
        for key in ("use_recurrent_policy", "recurrent_N", "hidden_size",
                    "enable_feature_normalization"):
            if saved.get(key) != getattr(self.all_args, key):
                raise ValueError(f"Actor checkpoint has incompatible {key}.")
        for index, policy in enumerate(self.policy):
            weights = torch.load(directory / f"actor_agent{index}.pt",
                                 map_location=self.device, weights_only=True)
            policy.actor.load_state_dict(weights)
        print(f"Initialized {self.num_agents} actors from {directory}; critics and optimizers are new.", flush=True)

    def _individual_references(self):
        # V7's aligned-own-power reference is invalid for a sum of delayed
        # downstream powers. The existing six critics learn their returns from
        # zero reference, using the same centralized features as before.
        return np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

    def insert(self, data):
        histories = []
        if self.buffer[0].step == self.episode_length - 1:
            for infos in data[3]:
                history = infos[0].pop("delayed_reward_history", None)
                if history is None:
                    raise RuntimeError("V8 episode ended without its delayed reward history.")
                values = np.asarray(history, dtype=np.float32)
                if values.shape != (self.episode_length, self.num_agents) or not np.isfinite(values).all():
                    raise ValueError("Invalid delayed reward history from an episode worker.")
                histories.append(values)
        super().insert(data)
        if histories:
            self.individual_rewards[:] = np.transpose(histories, (1, 0, 2))[..., None]

    def _checkpoint_metadata(self):
        metadata = super()._checkpoint_metadata()
        metadata.update(reward_schema="own_plus_wind_projected_delayed_power_v8",
                        critic_signal="individual_farm_contribution",
                        ghost_steps=int(getattr(self.all_args, "ghost_steps", 0)),
                        delay_reward_mode=getattr(self.all_args, "delay_reward_mode", "delayed"))
        return metadata
