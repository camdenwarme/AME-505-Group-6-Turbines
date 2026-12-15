"""Wind scenarios. All dynamic models stay within 6-10 m/s and 270 +/- 15 deg."""
import numpy as np
import common
from wind_profiles import WindProfileConfig, WindScenario, make_wind_scenario

SPEED_MIN, SPEED_MAX, SPEED_MID = 6.0, 10.0, 8.0
DIR_MID, HALF_WIDTH = 270.0, 15.0
KNOT_S = 120.0
CONSTANT_DIRECTIONS = np.arange(255.0, 285.1, 2.5)
CONSTANT_SPEEDS = (6.0, 7.0, 8.0, 9.0, 10.0)
DYNAMIC = ("linear", "gust", "sine")
LABELS = {"constant": "Constant", "linear": "Linear interpolation",
          "gust": "Gaussian gust", "sine": "Sinusoidal"}


def _sampled(speed, direction, seed):
    times = np.arange(common.STEPS + 1) * common.DT
    # mode="both" also makes the tracking baseline track in steady wind.
    return WindScenario(times, speed(times), direction(times), mode="both", master_seed=seed,
                        episode_seed=seed, episode_id=seed, stream_id=1)


def constant(speed, direction):
    return _sampled(lambda t: np.full_like(t, speed), lambda t: np.full_like(t, direction), 0)


def linear(seed):
    """The project's existing model: uniform random knots every 120 s, joined linearly."""
    config = WindProfileConfig(mode="both", seed=1000, speed_min=SPEED_MIN, speed_max=SPEED_MAX,
                               direction_half_width=HALF_WIDTH, knot_interval_s=KNOT_S)
    return make_wind_scenario(config, common.DURATION, SPEED_MID, DIR_MID, seed, stream_id=1)


def _fit(excursion, low, high):
    """Scale an excursion (not clip it) so it stays inside [low, high]."""
    top, bottom = excursion.max(), excursion.min()
    scale = min(1.0, high / top if top > 0 else 1.0, low / bottom if bottom < 0 else 1.0)
    return excursion * scale


def gust(seed):
    """2-5 Gaussian-shaped pulses exp(-(t-tc)^2 / 2 sigma^2), sigma 20-60 s, on a steady base
    wind. Gusts raise the speed; each also swings the direction left or right."""
    rng = np.random.default_rng([2000, seed])
    base_speed = rng.uniform(SPEED_MIN, SPEED_MID)
    base_dir = rng.uniform(-HALF_WIDTH / 2, HALF_WIDTH / 2)
    n = int(rng.integers(2, 6))
    centre, sigma = rng.uniform(50, 750, n), rng.uniform(20, 60, n)
    speed_amp = rng.uniform(0.4, 1.0, n) * (SPEED_MAX - base_speed)
    dir_amp = rng.choice([-1, 1], n) * rng.uniform(0.4, 1.0, n) * HALF_WIDTH
    pulses = lambda t: np.exp(-0.5 * ((t[:, None] - centre) / sigma) ** 2)
    return _sampled(
        lambda t: base_speed + _fit(pulses(t) @ speed_amp, 0.0, SPEED_MAX - base_speed),
        lambda t: DIR_MID + base_dir + _fit(pulses(t) @ dir_amp, -HALF_WIDTH - base_dir,
                                            HALF_WIDTH - base_dir), seed)


def sine(seed):
    """Independent speed and direction sinusoids: amplitude 50-100% of the bound,
    period 200-800 s, random phase."""
    rng = np.random.default_rng([3000, seed])
    a_s, a_d = rng.uniform(0.5, 1, 2) * [(SPEED_MAX - SPEED_MIN) / 2, HALF_WIDTH]
    p_s, p_d = rng.uniform(200, 800, 2)
    f_s, f_d = rng.uniform(0, 2 * np.pi, 2)
    return _sampled(lambda t: SPEED_MID + a_s * np.sin(2 * np.pi * t / p_s + f_s),
                    lambda t: DIR_MID + a_d * np.sin(2 * np.pi * t / p_d + f_d), seed)


def cases(seeds):
    """(model, case name, scenario) for the whole test matrix."""
    out = [("constant", f"{v:g}mps_{d:g}deg", constant(v, d))
           for v in CONSTANT_SPEEDS for d in CONSTANT_DIRECTIONS]
    for name in DYNAMIC:
        out += [(name, f"seed{k:03d}", globals()[name](k)) for k in range(seeds)]
    return out
