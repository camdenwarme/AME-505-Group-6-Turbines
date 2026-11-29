"""Six-turbine training episode with future wake measurements for local rewards.

The actor makes 200 decisions. Extra OFF steps hold yaw fixed and supply power
measurements for delayed rewards; they are never policy transitions or metrics.
"""

from dataclasses import dataclass
from importlib import resources
import numpy as np
import yaml

from wind_farm_env import DEFAULT_CASE, REPO, WindFarmEnv
from wind_profiles import WindScenario, make_wind_scenario


class DelayedRewardEnv:
    def __init__(self, *, episode_length=200, delay_reward_mode="delayed",
                 ghost_steps=32, reward_wake_weight="hard", **kwargs):
        if delay_reward_mode not in ("delayed", "immediate"):
            raise ValueError("delay_reward_mode must be delayed or immediate.")
        if reward_wake_weight not in ("hard", "gaussian"):
            raise ValueError("reward_wake_weight must be hard or gaussian.")
        if int(ghost_steps) != ghost_steps or ghost_steps < 0:
            raise ValueError("ghost_steps must be a nonnegative integer.")
        self.episode_length = int(episode_length)
        self.ghost_steps = int(ghost_steps) if delay_reward_mode == "delayed" else 0
        self.delay_reward_mode = delay_reward_mode
        self.reward_wake_weight = reward_wake_weight
        if reward_wake_weight == "gaussian":
            case = yaml.safe_load(DEFAULT_CASE.read_text())
            wake_path = REPO / case["wake"]["settings"]["floris_wake"]
            wake = yaml.safe_load(wake_path.read_text())["wake"]
            if wake["model_strings"]["velocity_model"] != "gauss":
                raise ValueError("Gaussian reward requires FLORIS's gauss velocity model.")
            if wake["model_strings"]["deflection_model"] != "jimenez":
                raise ValueError("Gaussian reward requires FLORIS's jimenez deflection model.")
            self.gauss = wake["wake_velocity_parameters"]["gauss"]
            self.jimenez = wake["wake_deflection_parameters"]["jimenez"]
            self.turbulence_intensity = float(case["ambient"]["flow_field"]["turbulence_intensities"][0])
            # WindFarmEnv embeds this same FLORIS turbine definition when it
            # scales the rotor to 130 m. Its Ct table, not OFF's distinct table,
            # sets the reference wake width used for the reward.
            turbine_types = case["wind_farm"]["farm"]["turbine_type"]
            self._reference_ct = np.asarray([
                np.interp(kwargs.get("wind_speed", 8.0),
                          table["wind_speed"], table["thrust_coefficient"])
                for kind in turbine_types
                for table in [yaml.safe_load(resources.files("floris").joinpath(
                    "turbine_library", f"{kind}.yaml").read_text())["power_thrust_table"]]
            ], dtype=float)
        self.farm = WindFarmEnv(episode_length=self.episode_length + self.ghost_steps,
                                **kwargs)
        if self.farm.num_agents != 6 or self.farm.wind_state_mode != "local_all_headings":
            raise ValueError("V8 needs six learned turbines and local_all_headings observations.")
        self.num_agents = self.num_agent = self.farm.num_agents
        self.action_space = self.farm.action_space
        self.observation_space = self.farm.observation_space
        self.share_observation_space = self.farm.share_observation_space
        self.observation_schema = self.farm.observation_schema
        self.remaining_time_index = self.farm.remaining_time_index
        self._decisions = 0
        self._power = []
        self._penalty = []
        self._wind_speed = []
        self._wind_direction = []
        self.delay_matrix = self._make_delay_matrix()
        if self.delay_reward_mode == "delayed":
            positions = self.farm.layout_d[:, :2] * self.farm.rotor_diameter_m
            if self.farm.wind_config.mode == "off":
                required = max(map(max, self.delay_matrix))
            else:
                distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
                required = int(np.ceil(distances.max() / (self.farm.wind_config.speed_min * self.farm.dt)))
            if self.ghost_steps < required:
                raise ValueError(f"ghost_steps must be at least {required} for this wind profile.")

    def __getattr__(self, name):
        return getattr(self.farm, name)

    def _make_delay_matrix(self):
        positions = self.farm.layout_d[:, :2] * self.farm.rotor_diameter_m
        radians = np.deg2rad(self.farm.base_wind_direction)
        flow = -np.array([np.sin(radians), np.cos(radians)])
        cross = np.array([-flow[1], flow[0]])
        delays = np.zeros((self.num_agents, self.num_agents), dtype=int)
        if self.delay_reward_mode == "immediate":
            return delays.tolist()
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                delta = positions[j] - positions[i]
                along = float(delta @ flow)
                across = abs(float(delta @ cross))
                if along > 1e-6 and (self.reward_wake_weight == "gaussian" or
                                     across < 0.5 * self.farm.rotor_diameter_m):
                    delays[i, j] = int(np.ceil(along / (self.farm.base_wind_speed * self.farm.dt)))
        return delays.tolist()

    def _gaussian_weight(self, along, across, ct, yaw):
        """Hub-height Gauss/Jimenez wake overlap using this OFF case's FLORIS parameters."""
        diameter = self.farm.rotor_diameter_m
        ti = self.turbulence_intensity
        ct = np.clip(ct, 1e-5, 0.999)
        yaw_rad = np.deg2rad(yaw)
        root = np.sqrt(1.0 - ct)
        u_r_over_u = ct / (2.0 * (1.0 - root))
        sigma_z0 = diameter / 2.0 * np.sqrt(u_r_over_u / (1.0 + root))
        sigma_y0 = sigma_z0 * np.cos(yaw_rad)
        g = self.gauss
        x0 = (diameter * np.cos(yaw_rad) * (1.0 + root) /
              (np.sqrt(2.0) * (4.0 * g["alpha"] * ti + 2.0 * g["beta"] * (1.0 - root))))
        near = 0.501 * diameter * np.sqrt(ct / 2.0)
        fraction = np.clip(along / np.maximum(x0, 1e-6), 0.0, 1.0)
        sigma_y = ((1.0 - fraction) * near + fraction * sigma_y0 +
                   (g["ka"] * ti + g["kb"]) * np.maximum(along - x0, 0.0))
        jimenez = self.jimenez
        xi = np.cos(yaw_rad) * np.sin(yaw_rad) * ct / 2.0
        kdx = 2.0 * jimenez["kd"] * along / diameter + 1.0
        deflection = (xi * diameter * (15.0 * kdx**4 + xi**2) /
                      (30.0 * jimenez["kd"] * kdx**5) -
                      xi * diameter * (15.0 + xi**2) / (30.0 * jimenez["kd"]) +
                      jimenez["ad"] + jimenez["bd"] * along)
        return np.exp(-0.5 * ((across - deflection) / np.maximum(sigma_y, 1e-6))**2)

    def _reward_history(self):
        powers = np.asarray(self._power, dtype=np.float64)
        penalties = np.asarray(self._penalty[:self.episode_length], dtype=np.float64)
        if powers.shape != (self.episode_length + self.ghost_steps, self.num_agents):
            raise RuntimeError("Incomplete power history for delayed rewards.")
        rewards = np.empty((self.episode_length, self.num_agents), dtype=np.float32)
        positions = self.farm.layout_d[:, :2] * self.farm.rotor_diameter_m
        speeds = np.asarray(self._wind_speed, dtype=np.float64)
        radians = np.deg2rad(self._wind_direction)
        flow = -np.column_stack((np.sin(radians), np.cos(radians)))
        cross = np.column_stack((-flow[:, 1], flow[:, 0]))
        ticks = np.arange(self.episode_length)
        for i in range(self.num_agents):
            total = powers[ticks, i].copy()
            for j in range(self.num_agents):
                if i == j:
                    continue
                delta = positions[j] - positions[i]
                along = flow @ delta
                across = cross @ delta
                if self.reward_wake_weight == "gaussian":
                    included = along > 1e-6
                    # Use the source's aligned reference Ct, fixed at reset. If the
                    # weight followed the chosen yaw, an actor could increase reward
                    # just by steering its wake toward a downstream turbine.
                    ct = np.full_like(along, self._reference_ct[i])
                    weight = self._gaussian_weight(along, across, ct, np.zeros_like(along))
                else:
                    included = (along > 1e-6) & (np.abs(across) < 0.5 * self.farm.rotor_diameter_m)
                    weight = included.astype(float)
                if not np.any(included):
                    continue
                lag = (np.ceil(np.maximum(along, 0.0) / (speeds * self.farm.dt)).astype(int)
                       if self.delay_reward_mode == "delayed" else np.zeros_like(ticks))
                if np.any(ticks[included] + lag[included] >= len(powers)):
                    raise RuntimeError("Wind-dependent downstream delay exceeds ghost tail.")
                total += np.where(included, weight * powers[np.minimum(ticks + lag, len(powers) - 1), j], 0.0)
            rewards[:, i] = (total / self.farm.turbine_rated_power_w
                             - penalties[:, i]).astype(np.float32)
        return rewards

    def seed(self, seed):
        return self.farm.seed(seed)

    def reset(self, scenario=None):
        self._decisions = 0
        self._power.clear()
        self._penalty.clear()
        self._wind_speed.clear()
        self._wind_direction.clear()
        if scenario is None:
            scenario = make_wind_scenario(
                self.farm.wind_config, self.episode_length * self.farm.dt,
                self.farm.base_wind_speed, self.farm.base_wind_direction,
                self.farm._next_episode_id, stream_id=self.farm.wind_stream,
                environment_id=self.farm.environment_id)
            self.farm._next_episode_id += 1
        elif isinstance(scenario, dict):
            scenario = WindScenario.from_dict(scenario)
        if not isinstance(scenario, WindScenario):
            raise ValueError("scenario must be a WindScenario or its serialized dictionary.")
        decision_duration = self.episode_length * self.farm.dt
        physical_duration = self.farm.episode_length * self.farm.dt
        if np.isclose(scenario.duration_s, decision_duration) and self.ghost_steps:
            scenario = WindScenario(
                np.append(scenario.times_s, physical_duration),
                np.append(scenario.speeds_m_s, scenario.speeds_m_s[-1]),
                np.append(scenario.directions_deg, scenario.directions_deg[-1]),
                mode=scenario.mode, master_seed=scenario.master_seed,
                episode_seed=scenario.episode_seed, episode_id=scenario.episode_id,
                stream_id=scenario.stream_id, environment_id=scenario.environment_id,
                coupled_transition=scenario.coupled_transition,
                coupled_change_count=scenario.coupled_change_count)
        return self.farm.reset(scenario=scenario)

    def step(self, actions):
        if self._decisions >= self.episode_length:
            raise RuntimeError("Reset after the 200 decision steps.")
        obs, rewards, _, infos = self.farm.step(actions)
        self._decisions += 1
        self._power.append([item["turbine_power_w"] for item in infos])
        self._penalty.append([item["yaw_penalty"] for item in infos])
        self._wind_speed.append(float(infos[0]["ambient_wind_speed_m_s"]))
        self._wind_direction.append(float(infos[0]["ambient_wind_direction_deg"]))
        done = self._decisions == self.episode_length
        if done:
            # Save the reported 800 s energy before running the ghost tail.
            decision_infos = [dict(item) for item in infos]
            ghost_action = np.zeros((self.num_agents, 1), dtype=np.float32)
            for _ in range(self.ghost_steps):
                # Ghost steps hold the final heading for either actor action mode.
                _, _, _, ghost_infos = self.farm.step(
                    ghost_action, action_mode_override="yaw_rate")
                self._power.append([item["turbine_power_w"] for item in ghost_infos])
            decision_infos[0]["delayed_reward_history"] = self._reward_history().tolist()
            decision_infos[0]["wind_scenario"] = self.farm.wind_scenario.to_dict()
            infos = decision_infos
        return obs, rewards, np.full(self.num_agents, done, dtype=bool), infos

    def get_centralized_obs(self):
        central = self.farm.get_centralized_obs().copy()
        central[self.remaining_time_index] = 1.0 - self._decisions / self.episode_length
        return central

    def close(self):
        self.farm.close()


@dataclass
class DelayedWindFarmFactory:
    kwargs: dict
    seed_value: int
    delay_reward_mode: str = "delayed"
    ghost_steps: int = 32
    reward_wake_weight: str = "hard"

    def __call__(self):
        env = DelayedRewardEnv(delay_reward_mode=self.delay_reward_mode,
                               ghost_steps=self.ghost_steps,
                               reward_wake_weight=self.reward_wake_weight, **self.kwargs)
        env.seed(self.seed_value)
        return env
