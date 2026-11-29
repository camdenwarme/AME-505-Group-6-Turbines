"""Seeded, replayable wind profiles for training and evaluation episodes.

The original modes interpolate between knots. Coupled steps draw paired speed
and direction values and smoothly transition between them. Explicit episode
identifiers keep evaluation draws separate from training draws.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np


MODES = ("off", "speed", "direction", "both", "direction_constant",
         "coupled_steps", "coupled_one_change")


def _identifier(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


@dataclass(frozen=True)
class WindProfileConfig:
    """Settings for a wind function; coupled_steps smoothly joins paired draws.

    Speed bounds and direction half-width bound the sampled values. For
    direction sectors wider than 180 degrees, the shortest path between two
    knots can pass outside that sector. Half-width 180 covers the full circle.
    Adjacent direction knots are connected over at most 180 degrees. Speed
    interpolated modes, speed changes are at most
    (speed_max-speed_min)/knot_interval_s per second, and
    direction changes at most min(2*half_width,180)/knot_interval_s degrees per
    second. The final partial interval preserves that timescale. The coupled
    coupled mode ignores knot_interval_s and makes 1–4 smooth changes.
    coupled_one_change makes one centered change between the canonical wind
    and a random bounded speed/direction pair, in either order.
    """

    mode: str = "off"
    seed: int = 1
    speed_min: float = 6.0
    speed_max: float = 10.0
    direction_half_width: float = 15.0
    knot_interval_s: float = 120.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Wind mode must be one of {MODES}.")
        object.__setattr__(self, "seed", _identifier(self.seed, "wind seed"))
        for name in ("speed_min", "speed_max", "direction_half_width", "knot_interval_s"):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be finite.") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, value)
        if not 0 < self.speed_min <= self.speed_max:
            raise ValueError("Wind speed knot bounds must satisfy 0 < minimum <= maximum.")
        if not 0 <= self.direction_half_width <= 180:
            raise ValueError("Direction half-width must be between 0 and 180 degrees.")
        if self.knot_interval_s <= 0:
            raise ValueError("Wind knot interval must be positive.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))


@dataclass(frozen=True, eq=False)
class WindScenario:
    """An explicit wind realization that can be replayed without RNG calls.

    ``directions_deg`` contains continuous, unwrapped angles;
    ``sample(t)`` returns the meteorological wind-from angle wrapped to [0,360).
    Values outside the recorded time interval use the nearest endpoint. Arrays
    are copied and marked read-only to prevent a replay from mutating its source.
    """

    times_s: Any
    speeds_m_s: Any
    directions_deg: Any
    mode: str = "off"
    master_seed: int = 1
    episode_seed: int = 1
    episode_id: int = 0
    stream_id: int = 0
    environment_id: int = 0
    scenario_id: str = ""
    coupled_transition: str = "step"
    coupled_change_count: int | None = None

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Wind mode must be one of {MODES}.")
        if self.coupled_transition not in ("step", "logistic"):
            raise ValueError("coupled_transition must be step or logistic.")
        if self.mode == "coupled_one_change" and self.coupled_transition != "logistic":
            raise ValueError("coupled_one_change requires logistic transitions.")
        if self.mode not in ("coupled_steps", "coupled_one_change") and self.coupled_transition != "step":
            raise ValueError("Logistic transitions require a coupled wind mode.")
        if self.coupled_transition == "logistic":
            count = len(self.times_s) - 2 if self.coupled_change_count is None else self.coupled_change_count
            if int(count) != count or not 1 <= count <= len(self.times_s) - 2:
                raise ValueError("Invalid coupled change count.")
            if self.mode == "coupled_one_change" and count != 1:
                raise ValueError("coupled_one_change requires exactly one change.")
            object.__setattr__(self, "coupled_change_count", int(count))
        for name in ("master_seed", "episode_seed", "episode_id", "stream_id", "environment_id"):
            object.__setattr__(self, name, _identifier(getattr(self, name), name))
        arrays = []
        for name in ("times_s", "speeds_m_s", "directions_deg"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a finite one-dimensional array with at least two samples.")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
            arrays.append(values)
        if not (arrays[0].shape == arrays[1].shape == arrays[2].shape):
            raise ValueError("Wind scenario arrays must have matching shapes.")
        if self.times_s[0] != 0 or not np.all(np.diff(self.times_s) > 0):
            raise ValueError("Wind times must start at zero and increase strictly.")
        if not np.all(self.speeds_m_s > 0):
            raise ValueError("Wind speeds must be positive.")
        if not isinstance(self.scenario_id, str):
            raise ValueError("scenario_id must be a string.")
        if not self.scenario_id:
            identity = self._payload()
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                                 allow_nan=False).encode()).hexdigest()[:16]
            object.__setattr__(self, "scenario_id", f"wind-e{self.episode_id:06d}-{digest}")

    @property
    def duration_s(self):
        return float(self.times_s[-1])

    def _payload(self):
        stepped = self.mode in ("coupled_steps", "coupled_one_change")
        smooth = stepped and self.coupled_transition == "logistic"
        payload = {"format_version": 2 if smooth else 1,
                "generator": ("coupled_one_change_logistic_v1" if smooth and self.mode == "coupled_one_change" else
                              "coupled_logistic_wind_v2" if smooth else
                              "coupled_step_wind_v1" if stepped else
                              "episode_constant_direction_v1" if self.mode == "direction_constant" else
                              "piecewise_linear_wind_v1"),
                "direction_interpolation": ("coupled_logistic" if smooth else
                                            "hold_previous" if stepped or self.mode == "direction_constant" else
                                            "linear_unwrapped_shortest_path"),
                "mode": self.mode, "master_seed": self.master_seed,
                "episode_seed": self.episode_seed, "episode_id": self.episode_id,
                "stream_id": self.stream_id, "environment_id": self.environment_id,
                "times_s": self.times_s.tolist(), "speeds_m_s": self.speeds_m_s.tolist(),
                "directions_deg": self.directions_deg.tolist()}
        if smooth:
            payload["coupled_transition"] = "logistic"
            payload["coupled_change_count"] = self.coupled_change_count
        return payload

    def to_dict(self):
        return {**self._payload(), "scenario_id": self.scenario_id}

    @classmethod
    def from_dict(cls, value):
        data = dict(value)
        version = data.pop("format_version", 1)
        if version not in (1, 2):
            raise ValueError("Unsupported wind scenario format.")
        mode = data.get("mode", "off")
        smooth = version == 2 and mode in ("coupled_steps", "coupled_one_change")
        generator = ("coupled_one_change_logistic_v1" if smooth and mode == "coupled_one_change" else
                     "coupled_logistic_wind_v2" if smooth else
                     "coupled_step_wind_v1" if mode == "coupled_steps" else
                     "episode_constant_direction_v1" if mode == "direction_constant" else
                     "piecewise_linear_wind_v1")
        interpolation = ("coupled_logistic" if smooth else
                         "hold_previous" if mode in ("coupled_steps", "direction_constant") else
                         "linear_unwrapped_shortest_path")
        if data.pop("generator", generator) != generator:
            raise ValueError("Unsupported wind scenario generator.")
        if data.pop("direction_interpolation", interpolation) != interpolation:
            raise ValueError("Unsupported wind direction interpolation.")
        if smooth and data.get("coupled_transition") != "logistic":
            raise ValueError("Smooth coupled scenarios must declare logistic transitions.")
        if version == 2 and not smooth:
            raise ValueError("Scenario format 2 requires a coupled wind mode.")
        return cls(**data)

    def _coupled_values(self, time, values):
        """Blend paired targets using the same centered curve for both quantities."""
        if self.coupled_transition == "step":
            return values[np.clip(np.searchsorted(self.times_s, time, side="right") - 1,
                                  0, len(self.times_s) - 1)]
        changes = self.coupled_change_count
        spacing = self.times_s[changes + 1] / (changes + 1)
        sharpness = 6.0 + 2.0 * (changes - 1)
        u = np.clip((np.expand_dims(time, -1) - self.times_s[1:changes + 1]) / spacing + 0.5, 0.0, 1.0)
        sigmoid = lambda z: 0.5 * (1.0 + np.tanh(z / 2.0))
        low, high = sigmoid(-sharpness / 2.0), sigmoid(sharpness / 2.0)
        fraction = (sigmoid(sharpness * (u - 0.5)) - low) / (high - low)
        # Remove the small endpoint slope so the flat plateaus meet smoothly.
        endpoint_slope = sharpness * low * (1.0 - low) / (high - low)
        fraction -= endpoint_slope * u * (1.0 - u) * (1.0 - 2.0 * u)
        return values[0] + np.sum(np.diff(values[:changes + 1]) * fraction, axis=-1)

    def direction_unwrapped(self, time_s):
        time = np.asarray(time_s, dtype=float)
        if not np.isfinite(time).all():
            raise ValueError("Wind sample time must be finite.")
        direction = (self._coupled_values(time, self.directions_deg)
                     if self.mode in ("coupled_steps", "coupled_one_change") else
                     np.interp(time, self.times_s, self.directions_deg))
        return float(direction) if time.ndim == 0 else direction

    def sample(self, time_s):
        time = np.asarray(time_s, dtype=float)
        direction = self.direction_unwrapped(time) % 360.0
        speed = (self._coupled_values(time, self.speeds_m_s)
                 if self.mode in ("coupled_steps", "coupled_one_change") else
                 np.interp(time, self.times_s, self.speeds_m_s))
        if time.ndim == 0:
            return float(speed), float(direction)
        return speed, direction


def make_wind_scenario(config, duration_s, base_speed, base_direction, episode_id,
                       stream_id=0, environment_id=0):
    """Generate one independent seeded episode profile or an explicit fixed one.

    Use a stable stream ID for training and another for held-out evaluation.
    Reusing the same identifiers regenerates the same profile even if other
    episodes or evaluations have been generated in between.
    """
    if config is None:
        config = WindProfileConfig()
    if not isinstance(config, WindProfileConfig):
        config = WindProfileConfig.from_dict(config)
    duration_s, base_speed, base_direction = map(float, (duration_s, base_speed, base_direction))
    if not np.isfinite([duration_s, base_speed, base_direction]).all() or duration_s <= 0 or base_speed <= 0:
        raise ValueError("Wind duration and base speed must be positive, and base direction finite.")
    episode_id = _identifier(episode_id, "episode_id")
    stream_id = _identifier(stream_id, "stream_id")
    environment_id = _identifier(environment_id, "environment_id")
    sequence = np.random.SeedSequence([config.seed, stream_id, environment_id, episode_id])
    episode_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    if config.mode == "direction_constant":
        # One independently drawn direction for the whole episode; speed is fixed.
        rng = np.random.default_rng(episode_seed)
        direction = (base_direction + rng.uniform(-config.direction_half_width,
                                                  config.direction_half_width)) % 360.0
        return WindScenario([0.0, duration_s], [base_speed, base_speed],
                            [direction, direction], mode=config.mode,
                            master_seed=config.seed, episode_seed=episode_seed,
                            episode_id=episode_id, stream_id=stream_id,
                            environment_id=environment_id)
    if config.mode in ("coupled_steps", "coupled_one_change"):
        rng = np.random.default_rng(episode_seed)
        changes = 1 if config.mode == "coupled_one_change" else int(rng.integers(1, 5))
        times = np.linspace(0.0, duration_s, changes + 2)
        if config.mode == "coupled_one_change":
            random_speed = float(rng.uniform(config.speed_min, config.speed_max))
            random_direction = (base_direction + float(rng.uniform(-config.direction_half_width,
                                                                    config.direction_half_width))) % 360.0
            canonical_first = (episode_id + environment_id) % 2 == 0
            speeds = np.array([base_speed, random_speed] if canonical_first else
                              [random_speed, base_speed])
            direction_knots = np.array([base_direction, random_direction] if canonical_first else
                                       [random_direction, base_direction]) % 360.0
        else:
            speeds = rng.uniform(config.speed_min, config.speed_max, size=changes + 1)
            direction_knots = (base_direction + rng.uniform(-config.direction_half_width,
                                                            config.direction_half_width,
                                                            size=changes + 1)) % 360.0
        directions = np.rad2deg(np.unwrap(np.deg2rad(direction_knots)))
        # The final endpoint records the last held value, not another change.
        return WindScenario(times, np.append(speeds, speeds[-1]),
                            np.append(directions, directions[-1]), mode=config.mode,
                            master_seed=config.seed, episode_seed=episode_seed,
                            episode_id=episode_id, stream_id=stream_id,
                            environment_id=environment_id,
                            coupled_transition="logistic", coupled_change_count=changes)
    # Separate dimension streams keep direction-only and both-mode realizations
    # matched when switching the speed randomizer on or off, and vice versa.
    speed_sequence, direction_sequence = np.random.SeedSequence(episode_seed).spawn(2)
    speed_rng = np.random.default_rng(speed_sequence)
    direction_rng = np.random.default_rng(direction_sequence)
    if config.mode == "off":
        full_times = np.array([0.0, duration_s])
    else:
        full_times = np.arange(int(np.ceil(duration_s / config.knot_interval_s)) + 1,
                               dtype=float) * config.knot_interval_s
    speeds = (speed_rng.uniform(config.speed_min, config.speed_max, size=len(full_times))
              if config.mode in ("speed", "both") else np.full(len(full_times), base_speed))
    if config.mode in ("direction", "both"):
        knots = (base_direction + direction_rng.uniform(-config.direction_half_width,
                                                        config.direction_half_width,
                                                        size=len(full_times))) % 360
        directions = np.rad2deg(np.unwrap(np.deg2rad(knots)))
    else:
        directions = np.full(len(full_times), base_direction % 360)
    # A final partial interval samples the same ongoing line. Drawing a fresh
    # endpoint at duration would compress a full random transition into a few
    # seconds when duration is not a multiple of the nominal knot interval.
    times = np.append(full_times[full_times < duration_s], duration_s)
    speeds = np.interp(times, full_times, speeds)
    directions = np.interp(times, full_times, directions)
    return WindScenario(times, speeds, directions, mode=config.mode,
                        master_seed=config.seed, episode_seed=episode_seed,
                        episode_id=episode_id, stream_id=stream_id, environment_id=environment_id)
