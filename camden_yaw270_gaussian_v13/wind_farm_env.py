"""Configurable multi-turbine, closed-loop OFF environment for light_mappo.

Actors observe [upstream-point speed (m/s), upstream-point direction (from,
degrees), wind-relative yaw (degrees in [-180, 180)), global speed (m/s),
global direction (from, degrees)]. The optional all-headings mode appends the
absolute headings of every turbine in layout order, in degrees. The fixed sensor is west of each tower at
hub height and excludes its own turbine as a wake source. Actions are heading
rates in deg/s, clipped to [-6, 6].
Positive rates increase absolute heading, matching FDynSim's convention.
"""

from contextlib import contextmanager, redirect_stdout
from importlib import resources
import io
import copy
import logging
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from gym import spaces
import yaml

from wind_profiles import WindProfileConfig, WindScenario, make_wind_scenario

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "OFF"
DEFAULT_CASE = REPO / "02_Examples_and_Cases/02_Example_Cases/001_two_turbines_yaw_step_floris.yaml"


class _YawRateController:
    def __init__(self, dt, direction, num_agents, prepare_next_tick, fixed_global_tail=0):
        self.dt, self.direction = dt, direction
        self.headings = np.full(num_agents, direction, dtype=float)
        self.rates = np.zeros(num_agents)
        self.applied_rates = np.zeros(num_agents)
        self._prepare_next_tick = prepare_next_tick
        self.fixed_start = num_agents - fixed_global_tail

    def update(self, t):
        self.direction = self._prepare_next_tick(t + self.dt)

    def __call__(self, turbine, i_t, t):
        # Keep yaw history unwrapped so interpolation remains continuous when
        # crossing +/-180 or making full turns. Only the displayed heading wraps.
        if i_t >= self.fixed_start:
            previous = self.headings[i_t]
            self.headings[i_t] = self.direction
            self.applied_rates[i_t] = (self.direction - previous) / self.dt
        else:
            self.headings[i_t] += self.rates[i_t] * self.dt
            self.applied_rates[i_t] = self.rates[i_t]
        # Wind changes alter relative yaw, not the absolute rotor heading. Both
        # wind direction and heading stay unwrapped in OFF's historical chain.
        turbine.set_yaw(self.direction, self.direction - self.headings[i_t])

    def get_applied_settings(self, turbine, i_t, t):
        import pandas as pd
        return pd.DataFrame([{"t_idx": i_t, "time": t,
                              "orientation": turbine.get_yaw_orientation()}])


class WindFarmEnv:
    observation_schema = "upstream_point_local_yaw_global_v1"
    default_layout_d = ((0.0, 0.0), (0.0, 5.0), (5.0, 0.0), (5.0, 5.0))
    # OFF keeps a chain of previous turbine states used to construct wakes.
    # Fixed lag samples give the centralized critic some wake context without
    # exposing the changing-length simulator chain to the decentralized actors.
    critic_yaw_history_lags = (5, 10, 20, 30, 40)
    turbine_rated_power_w = 10e6
    # Smooth reward penalty for extreme yaw; physical energy stays unchanged.
    yaw_penalty_start_deg = 75.0
    yaw_penalty_full_deg = 90.0
    yaw_penalty_max = 10.0

    def __init__(self, episode_length=200, dt=4.0, wind_speed=8.0,
                 wind_direction=270.0, layout=None, wind_config=None,
                 wind_stream=0, environment_id=0, episode_start=0,
                 upstream_distance_m=50.0, floris_query_workers=0,
                 wind_state_mode="legacy", rotor_diameter_m=198.0,
                 fixed_global_tail=0, action_mode="yaw_rate"):
        if (not np.isfinite([dt, wind_speed, wind_direction]).all()
                or dt <= 0 or wind_speed <= 0
                or episode_length < 1 or int(episode_length) != episode_length):
            raise ValueError("Use positive dt/speed/episode length and finite wind direction.")
        self.episode_length = int(episode_length)
        if not np.isfinite(upstream_distance_m) or upstream_distance_m <= 0:
            raise ValueError("upstream_distance_m must be positive and finite.")
        self.upstream_distance_m = float(upstream_distance_m)
        if int(floris_query_workers) != floris_query_workers or floris_query_workers < 0:
            raise ValueError("floris_query_workers must be a nonnegative integer.")
        self.floris_query_workers = int(floris_query_workers)
        if wind_state_mode not in ("legacy", "ambient_guarded", "local_direct", "local_all_headings"):
            raise ValueError("wind_state_mode must be legacy, ambient_guarded, local_direct or local_all_headings.")
        self.wind_state_mode = wind_state_mode
        self.observation_schema = ("upstream_point_guarded_global_penalty_v2"
                                   if wind_state_mode == "ambient_guarded" else
                                   "upstream_point_local_all_headings_v4"
                                   if wind_state_mode == "local_all_headings" else
                                   "upstream_point_local_penalty_v3"
                                   if wind_state_mode == "local_direct" else
                                   "upstream_point_local_yaw_global_v1")
        if not np.isfinite(rotor_diameter_m) or rotor_diameter_m <= 0:
            raise ValueError("rotor_diameter_m must be positive and finite.")
        self.rotor_diameter_m = float(rotor_diameter_m)
        power_scale = (self.rotor_diameter_m / 198.0) ** 2
        self.turbine_rated_power_w = 10e6 * power_scale
        self.dt, self.wind_speed = float(dt), float(wind_speed)
        self.wind_direction = float(wind_direction) % 360
        self.base_wind_speed, self.base_wind_direction = self.wind_speed, self.wind_direction
        self.layout_d = np.asarray(self.default_layout_d if layout is None else layout, dtype=float)
        if (self.layout_d.ndim != 2 or self.layout_d.shape[1] not in (2, 3)
                or len(self.layout_d) < 1 or not np.isfinite(self.layout_d).all()):
            raise ValueError("layout must contain finite [x, y] or [x, y, z] rows in rotor diameters.")
        if self.layout_d.shape[1] == 2:
            self.layout_d = np.column_stack((self.layout_d, np.zeros(len(self.layout_d))))
        if len(np.unique(self.layout_d, axis=0)) != len(self.layout_d):
            raise ValueError("Turbine positions must be distinct.")
        self.layout_d = self.layout_d.copy()
        self.num_agents = self.num_agent = len(self.layout_d)
        if fixed_global_tail not in (0, 2) or fixed_global_tail >= self.num_agents:
            raise ValueError("fixed_global_tail must be 0 or 2 and smaller than the turbine count.")
        self.fixed_global_tail = int(fixed_global_tail)
        if action_mode not in ("yaw_rate", "yaw_target"):
            raise ValueError("action_mode must be yaw_rate or yaw_target.")
        self.action_mode = action_mode
        self.remaining_time_index = 5 * self.num_agents
        self.total_rated_power_w = self.num_agents * self.turbine_rated_power_w
        self.wind_config = WindProfileConfig() if wind_config is None else wind_config
        if not isinstance(self.wind_config, WindProfileConfig):
            raise ValueError("wind_config must be a WindProfileConfig.")
        self.wind_stream, self.environment_id = int(wind_stream), int(environment_id)
        self._next_episode_id = int(episode_start)
        self.wind_scenario = self.current_scenario = None
        # FLORIS supplies this same table for the iea_10MW turbine used in the
        # case. Reading it does not invoke or advance the wake simulator.
        turbine_type = yaml.safe_load(DEFAULT_CASE.read_text())["wind_farm"]["farm"]["turbine_type"][0]
        curve_path = resources.files("floris").joinpath("turbine_library", f"{turbine_type}.yaml")
        table = yaml.safe_load(curve_path.read_text())["power_thrust_table"]
        self._aligned_curve_speeds = np.asarray(table["wind_speed"], dtype=float)
        self._aligned_curve_power_w = np.asarray(table["power"], dtype=float) * 1000.0 * power_scale
        self.action_space = [spaces.Box(-6.0, 6.0, (1,), np.float32) for _ in range(self.num_agents)]
        observation_low = np.array([0, 0, -180, 0, 0], np.float32)
        observation_high = np.array([np.inf, 360, 180, np.inf, 360], np.float32)
        if self.wind_state_mode == "local_all_headings":
            observation_low = np.concatenate((observation_low, np.zeros(self.num_agents, np.float32)))
            observation_high = np.concatenate((observation_high, np.full(self.num_agents, 360, np.float32)))
        self.observation_space = [spaces.Box(observation_low, observation_high)
                                  for _ in range(self.num_agents)]
        central_size = self.num_agents * (6 + len(self.critic_yaw_history_lags)) + 1
        self.share_observation_space = [spaces.Box(-np.inf, np.inf, (central_size,),
                                                    dtype=np.float32) for _ in range(self.num_agents)]
        self._iterator = self._temporary = self.interface = None
        self._query_engine = None
        self._handlers = []

    def seed(self, seed):
        # Policy exploration uses torch; wind generation uses wind_config.seed.
        for i, space in enumerate(self.action_space):
            space.seed(seed + i)

    def make_scenario(self, episode_id=None):
        """Create an explicit replayable scenario without consuming an episode."""
        return make_wind_scenario(self.wind_config, self.episode_length * self.dt,
                                  self.base_wind_speed, self.base_wind_direction,
                                  self._next_episode_id if episode_id is None else episode_id,
                                  stream_id=self.wind_stream, environment_id=self.environment_id)

    def _prepare_next_tick(self, time_s):
        """Apply ambient wind to the new history head for the next measurement.

        OFF invokes controller.update after propagating existing histories. Its
        constant initial feed remains the same buffer, so updating that buffer
        here preserves old ambient states instead of overwriting the whole chain.
        """
        self.wind_speed, self.wind_direction = self.wind_scenario.sample(time_s)
        direction = self.wind_scenario.direction_unwrapped(time_s)
        corrector = self.interface.off_sim.ambient_corrector
        corrector.buffer[:, corrector.state_id.index("wind_speeds")] = self.wind_speed
        corrector.buffer[:, corrector.state_id.index("wind_directions")] = direction
        for i, turbine in enumerate(self.interface.wind_farm.turbines):
            corrector(i, turbine.ambient_states)
        return direction

    @contextmanager
    def _scope(self):
        # OFF resolves native inputs relative to its root. Sequential envs only;
        # use separate processes if adding parallel workers.
        previous = Path.cwd()
        try:
            os.chdir(REPO)
            with redirect_stdout(io.StringIO()):
                yield
        finally:
            os.chdir(previous)

    def reset(self, scenario=None):
        # Reuse the optional FLORIS query pool across episode resets.
        self._close_simulator()
        if scenario is None:
            scenario = self.make_scenario()
            self._next_episode_id += 1
        elif isinstance(scenario, dict):
            scenario = WindScenario.from_dict(scenario)
        if not isinstance(scenario, WindScenario):
            raise ValueError("scenario must be a WindScenario or its serialized dictionary.")
        if not np.isclose(scenario.times_s[-1], self.episode_length * self.dt):
            raise ValueError("Wind scenario duration must match the episode duration.")
        self.wind_scenario = self.current_scenario = scenario
        self.wind_speed, self.wind_direction = scenario.sample(0.0)
        import matplotlib
        matplotlib.use("Agg")
        import floris  # noqa: F401 -- OFF checks the imported native package
        if str(REPO / "03_Code") not in sys.path:
            sys.path.insert(0, str(REPO / "03_Code"))
        from off.off_interface import OFFInterface
        import off.off as off
        if Path(off.OFF_PATH).resolve() != REPO.resolve():
            raise RuntimeError("Another OFF checkout is imported; use a fresh process.")

        settings = yaml.safe_load(DEFAULT_CASE.read_text())
        farm = settings["wind_farm"]["farm"]
        if self.rotor_diameter_m != 198.0:
            old_type = farm["turbine_type"][0]
            new_type = f"{old_type}_{self.rotor_diameter_m:g}m"
            scaled = copy.deepcopy(settings["turbine"][old_type])
            scaled["rotor_diameter"] = self.rotor_diameter_m
            scaled["performance"]["rated_power"] = self.turbine_rated_power_w
            settings["turbine"] = {new_type: scaled}
            farm["diameter"] = [self.rotor_diameter_m]
            definition = yaml.safe_load(resources.files("floris").joinpath(
                "turbine_library", f"{old_type}.yaml").read_text())
            definition["turbine_type"] = new_type
            definition["rotor_diameter"] = self.rotor_diameter_m
            table = definition["power_thrust_table"]
            table["power"] = (np.asarray(table["power"], dtype=float) *
                              (self.rotor_diameter_m / 198.0) ** 2).tolist()
            dependent = table.get("controller_dependent_turbine_parameters")
            if dependent:
                dependent["rotor_diameter"] = self.rotor_diameter_m
                dependent["rated_power"] = self.turbine_rated_power_w / 1000.0
            settings["wake"]["settings"]["floris_turbine_definition"] = definition
            farm["turbine_type"] = [new_type] * self.num_agents
        farm.update(layout_x=self.layout_d[:, 0].tolist(), layout_y=self.layout_d[:, 1].tolist(),
                    layout_z=self.layout_d[:, 2].tolist(),
                    turbine_type=[farm["turbine_type"][0]] * self.num_agents)
        # Retain padding around the configured farm in the native case bounds.
        farm["boundaries_xyz"] = [float(self.layout_d[:, 0].min() - 2),
                                  float(self.layout_d[:, 0].max() + 2),
                                  float(self.layout_d[:, 1].min() - 2),
                                  float(self.layout_d[:, 1].max() + 2), 0.0, 5.0]
        settings["sim"]["sim"].update({"time start": 0.0,
            "time end": self.episode_length * self.dt, "time step": self.dt})
        settings["ambient"]["flow_field"].update(
            wind_speeds=[self.wind_speed], wind_speeds_t=[0.0],
            wind_directions=[self.wind_direction], wind_directions_t=[0.0],
            corr_overwrite_direction=False)
        settings["controller"]["settings"] = {"ctl": "IdealGreedyBaseline"}
        settings["vis"]["flow_field_plots"]["plot"] = False
        for key in ("effective_wf_layout", "effective_wf_tile", "turbine_effective_wind_speed"):
            settings["vis"]["debug"][key] = False
        self._temporary = tempfile.TemporaryDirectory(prefix="mappo_windfarm_")
        directory = Path(self._temporary.name)
        settings["io"].update({"data folder": str(directory),
                              "simulation folder": str(directory / "simulation")})
        case = directory / "case.yaml"
        case.write_text(yaml.safe_dump(settings, sort_keys=False))
        logger = logging.getLogger("off")
        previous_handlers = tuple(logger.handlers)
        try:
            with self._scope():
                self.interface = OFFInterface()
                self.interface.init_simulation_by_path(case)
                sim = self.interface.off_sim
                # Start aligned, including the full historical wake state chain.
                for turbine in sim.wind_farm.turbines:
                    turbine.set_yaw(self.wind_direction, 0.0)
                    turbine.turbine_states.init_all_states(
                        turbine.turbine_states.get_all_states()[0].copy())
                self.controller = _YawRateController(self.dt, scenario.direction_unwrapped(0.0),
                                                     self.num_agents, self._prepare_next_tick,
                                                     self.fixed_global_tail)
                self.sensor_locations = np.array([
                    turbine.base_location + np.array([-self.upstream_distance_m, 0.0,
                                                       turbine.nacellePos[2]])
                    for turbine in sim.wind_farm.turbines])
                if self.floris_query_workers:
                    from off.fast_solver import FastTWFSolver, QueryEngine
                    base_solver = sim.wake_solver
                    config = base_solver.floris_wake.fmodel.core.as_dict()
                    if self._query_engine is None:
                        self._query_engine = QueryEngine(
                            config, workers=self.floris_query_workers)
                    sim.wake_solver = FastTWFSolver.attach(
                        base_solver, self.sensor_locations, self._query_engine)
                sim.controller = self.controller
                self._iterator = sim.iter_sim()
                self._steps, self.energy_j = 0, 0.0
                self.turbine_energy_j = np.zeros(self.num_agents, dtype=float)
                obs, self._power = self._measure()
                self._previous_turbine_power = self._turbine_power.copy()
                self._obs = obs.copy()
            return obs
        except BaseException:
            self._handlers = [h for h in logger.handlers if h not in previous_handlers]
            self.close()
            raise
        finally:
            if self.interface is not None:
                self._handlers = [h for h in logger.handlers if h not in previous_handlers]

    def _measure(self):
        measurements, _, velocity = next(self._iterator)
        latest = measurements.tail(self.num_agents)
        if "t_idx" in latest.columns:
            latest = latest.sort_values("t_idx")
            if not np.array_equal(latest["t_idx"].to_numpy(), np.arange(self.num_agents)):
                raise RuntimeError("OFF must provide exactly one current measurement per turbine.")
        self._turbine_power = latest["Power_FLORIS"].to_numpy(dtype=float)
        power = float(np.sum(self._turbine_power))
        # The simulator's rotor solution still supplies physical power. Actors
        # instead read a fixed point; no rotor-area or multi-point averaging.
        farm = self.interface.wind_farm
        solver = self.interface.off_sim.wake_solver
        velocity = np.array([
            solver.sample_velocity_at_point(location, farm, exclude_turbine=i)
            for i, location in enumerate(self.sensor_locations)])
        speed = np.linalg.norm(velocity, axis=1)
        direction = (270 - np.rad2deg(np.arctan2(velocity[:, 1], velocity[:, 0]))) % 360
        ambient_flow = -np.array([np.sin(np.deg2rad(self.wind_direction)),
                                  np.cos(np.deg2rad(self.wind_direction))])
        self.sensor_forward_m_s = velocity @ ambient_flow
        self.sensor_valid = self.sensor_forward_m_s > 0.0
        if self.wind_state_mode in ("local_direct", "local_all_headings") and not self.sensor_valid.all():
            invalid = np.flatnonzero(~self.sensor_valid).tolist()
            raise RuntimeError(f"Upstream-point flow reversed for turbines {invalid}; "
                               "local yaw is undefined for this farm state.")
        if self.wind_state_mode == "ambient_guarded":
            # A deep FLORIS wake can produce negative streamwise velocity at a
            # point. It is not a usable yaw target or a positive wind-speed
            # observation. Keep the actor's state finite and physically directed.
            speed = np.where(self.sensor_valid, speed, 0.0)
            direction = np.where(self.sensor_valid, direction, self.wind_direction)
        headings = np.array([t.get_yaw_orientation()
                             for t in self.interface.wind_farm.turbines])
        # Misalignment uses the upstream-point vector, including lateral flow.
        yaw = (direction - headings + 180) % 360 - 180
        obs = np.column_stack((speed, direction, yaw,
                               np.full(self.num_agents, self.wind_speed),
                               np.full(self.num_agents, self.wind_direction))).astype(np.float32)
        if self.wind_state_mode == "local_all_headings":
            obs = np.column_stack((obs, np.broadcast_to(headings % 360.0,
                                                         (self.num_agents, self.num_agents)))).astype(np.float32)
        if (self._turbine_power.shape != (self.num_agents,)
                or obs.shape != (self.num_agents, self.observation_space[0].shape[0])
                or not np.isfinite(obs).all() or not np.isfinite(power)):
            raise RuntimeError("OFF produced invalid local wind or FLORIS power.")
        return obs, power

    def get_centralized_obs(self):
        """Critic information at the current measurement, including time left.

        Local and global wind features are scaled as speed/10 m/s, direction/360 degrees and
        yaw/180 degrees to give the time feature a useful numerical scale.
        The yaw history is a compact sample of OFF's wake-producing turbine
        state chain, not a complete representation of the simulated wake. Values
        are wrapped and scaled to [-1, 1]; lags past the available chain use
        its oldest state. Actors receive their own upstream sensor and global wind.
        """
        if self._iterator is None:
            raise RuntimeError("Call reset() before requesting critic observations.")
        history = []
        for turbine in self.interface.wind_farm.turbines:
            yaw = np.asarray(turbine.turbine_states.get_all_yaw(), dtype=float)
            if yaw.size == 0:
                raise RuntimeError("OFF did not provide turbine yaw history.")
            for lag in self.critic_yaw_history_lags:
                angle = yaw[min(lag, len(yaw) - 1)]
                history.append(((angle + 180.0) % 360.0 - 180.0) / 180.0)
        scaled_obs = self._obs[:, :5] / np.array([10.0, 360.0, 180.0, 10.0, 360.0])
        return np.concatenate((scaled_obs.reshape(-1),
                               [1.0 - self._steps / self.episode_length],
                               self._turbine_power / self.turbine_rated_power_w,
                               history)).astype(np.float32)

    def get_individual_baseline_values(self, gamma):
        """Approximate each aligned turbine's remaining normalized return.

        Evaluate the installed FLORIS turbine power curve at each turbine's
        *current local* wind speed and multiply by the discounted number of
        remaining steps. This uses no additional simulation. The current wake
        could itself depend on prior actions, so this is a state-dependent
        reference, not the exact outcome of an aligned farm counterfactual.
        """
        if self._iterator is None:
            raise RuntimeError("Call reset() before requesting baseline values.")
        if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be finite and between 0 and 1.")
        remaining_steps = self.episode_length - self._steps
        discount_sum = (float(remaining_steps) if gamma == 1.0 else
                        float(-np.expm1(remaining_steps * np.log(gamma)) / (1.0 - gamma))
                        if gamma > 0.0 else float(remaining_steps > 0))
        aligned_power_w = np.interp(self._obs[:, 0], self._aligned_curve_speeds,
                                    self._aligned_curve_power_w, left=0.0, right=0.0)
        return (aligned_power_w / self.turbine_rated_power_w * discount_sum).astype(np.float32)

    def step(self, actions, *, action_mode_override=None):
        if self._iterator is None or self._steps >= self.episode_length:
            raise RuntimeError("Call reset() before stepping a new episode.")
        rates = np.asarray(actions, dtype=float)
        if rates.shape != (self.num_agents, 1) or not np.isfinite(rates).all():
            raise ValueError(f"Expected finite yaw actions with shape ({self.num_agents}, 1).")
        mode = self.action_mode if action_mode_override is None else action_mode_override
        if mode not in ("yaw_rate", "yaw_target"):
            raise ValueError("action_mode_override must be yaw_rate or yaw_target.")
        if mode == "yaw_target":
            # Preserve the original [-6, 6] actor scale and initial Gaussian
            # exploration. One action unit requests 30 degrees of wind-relative
            # yaw, so the full action range covers the entire circle.
            target = self.wind_direction + 30.0 * np.clip(rates[:, 0], -6.0, 6.0)
            error = (target - self.controller.headings + 180.0) % 360.0 - 180.0
            rates = (error / self.dt).reshape(self.num_agents, 1)
        # Preserve the runner's original samples/log probabilities in its buffer;
        # actuator saturation is part of the environment transition.
        self.controller.rates = np.clip(rates[:, 0], -6, 6)
        with self._scope():
            obs, power = self._measure()
        turbine_interval_energy = 0.5 * (self._previous_turbine_power + self._turbine_power) * self.dt
        interval_energy = float(turbine_interval_energy.sum())
        self._power = power
        self._previous_turbine_power = self._turbine_power.copy()
        self._obs = obs.copy()
        self.energy_j += interval_energy
        self.turbine_energy_j += turbine_interval_energy
        self._steps += 1
        # Normalize generation, then penalize yaw. The corrected mode uses
        # ambient direction so reversed modeled point flow cannot excuse a
        # physically backward-facing rotor.
        # Smoothstep grows from 0 at 75 deg to 10 at 90 deg, with zero slope
        # at both ends; all backward-facing headings retain the full penalty.
        yaw_for_penalty = (obs[:, 2].astype(float) if self.wind_state_mode != "ambient_guarded" else
                           (self.wind_direction - self.controller.headings + 180.0) % 360.0 - 180.0)
        if self.fixed_global_tail:
            yaw_for_penalty[-self.fixed_global_tail:] = (
                (self.wind_direction - self.controller.headings[-self.fixed_global_tail:] + 180.0)
                % 360.0 - 180.0)
        severity = np.clip(
            (np.abs(yaw_for_penalty) - self.yaw_penalty_start_deg)
            / (self.yaw_penalty_full_deg - self.yaw_penalty_start_deg), 0.0, 1.0)
        yaw_penalties = self.yaw_penalty_max * severity**2 * (3.0 - 2.0 * severity)
        generation_rewards = turbine_interval_energy / (self.turbine_rated_power_w * self.dt)
        rewards = (generation_rewards - yaw_penalties).astype(np.float32).reshape(self.num_agents, 1)
        team_reward = float(interval_energy / (self.total_rated_power_w * self.dt)
                            - np.mean(yaw_penalties))
        done = self._steps == self.episode_length
        infos = [{"farm_power_w": power, "interval_energy_j": interval_energy,
                  "episode_energy_j": self.energy_j,
                  "turbine_power_w": float(self._turbine_power[i]),
                  "turbine_interval_energy_j": float(turbine_interval_energy[i]),
                  "turbine_episode_energy_j": float(self.turbine_energy_j[i]),
                  "team_reward": team_reward,
                  "yaw_penalty": float(yaw_penalties[i]),
                  "sensor_forward_m_s": float(self.sensor_forward_m_s[i]),
                  "sensor_valid": bool(self.sensor_valid[i]),
                  "team_yaw_penalty": float(np.mean(yaw_penalties)),
                  "yaw_rate_deg_s": float(self.controller.applied_rates[i]),
                  "ambient_wind_speed_m_s": float(self.wind_speed),
                  "ambient_wind_direction_deg": float(self.wind_direction),
                  "time_s": self._steps * self.dt,
                  "scenario_id": self.wind_scenario.scenario_id,
                  "episode_seed": self.wind_scenario.episode_seed,
                  "wind_episode_id": self.wind_scenario.episode_id,
                  "wind_mode": self.wind_scenario.mode}
                 for i in range(self.num_agents)]
        if done:
            infos[0]["wind_scenario"] = self.wind_scenario.to_dict()
        return obs, rewards, np.full(self.num_agents, done, dtype=bool), infos

    def _close_simulator(self):
        if self._iterator is not None:
            self._iterator.close()
            self._iterator = None
        self.interface = None
        logger = logging.getLogger("off")
        for handler in self._handlers:
            logger.removeHandler(handler)
            handler.close()
        self._handlers = []
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def close(self):
        self._close_simulator()
        if self._query_engine is not None:
            self._query_engine.close()
            self._query_engine = None
