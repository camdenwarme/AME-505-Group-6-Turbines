"""Shared setup: imports Camden's frozen policy bundle without modifying it."""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
import numpy as np

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "camden_branch" / "camden_working_policy"
POLICY_ROOT = BUNDLE / "working_policy"
MAPPO = BUNDLE / "vendor" / "light_mappo"
RESULTS = HERE.parent / "results"
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))

DT, STEPS = 4.0, 200
DURATION = DT * STEPS
CONTROLLERS = {
    "policy": "Camden policy (7-angle blend)",
    "tracker": "Yaw tracker (local wind, 3 deg/s)",
    "tracker_fast": "Yaw tracker (ambient wind, 6 deg/s)",
}


class _FrameFilename:
    def __init__(self, filename):
        self.filename = filename


class _FilenameOnlyInspect:
    """Same workaround as Aaron's wind_farm_env._avoid_floris_stack_file_access:
    FLORIS stats every stack frame's source file, which leaks kernel memory in
    spawned workers on this PC (WinError 1450). Results are unchanged."""
    @staticmethod
    def stack(context=1):
        frame, frames = sys._getframe(1), []
        while frame is not None:
            frames.append(_FrameFilename(frame.f_code.co_filename))
            frame = frame.f_back
        return frames

    def __getattr__(self, name):
        import inspect
        return getattr(inspect, name)


def patch_floris():
    from floris import type_dec
    if not isinstance(type_dec.inspect, _FilenameOnlyInspect):
        type_dec.inspect = _FilenameOnlyInspect()


def make_env(scenario):
    patch_floris()
    from wind_farm_env import WindFarmEnv
    config = json.loads((POLICY_ROOT / "yaw270" / "config.json").read_text())
    speed, direction = scenario.sample(0.0)
    return WindFarmEnv(episode_length=STEPS, dt=DT, wind_speed=speed, wind_direction=direction,
                       layout=config["layout_d"], upstream_distance_m=config["upstream_distance_m"],
                       rotor_diameter_m=config["rotor_diameter_m"],
                       wind_state_mode=config["wind_state_mode"], action_mode="yaw_target")


class _AmbientTracker:
    """Requests zero yaw offset from the ambient wind, through the same 6 deg/s actuator."""
    def __init__(self):
        self.actor = SimpleNamespace(training=False, _recurrent_N=1, hidden_size=1,
                                     eval=lambda: None, train=lambda mode=True: None)

    def act(self, obs, states, masks, deterministic=True):
        import torch
        return torch.zeros((1, 1)), states


def make_controller(name, env):
    """Policies list for evaluate_episode, or None for Camden's local-wind tracker."""
    if name == "tracker":
        return None
    if name == "tracker_fast":
        return [_AmbientTracker() for _ in range(6)]
    from plots.angle_sweep_tools import _InterpolatedPolicy
    from plots.custom_trajectory_tools import selected_specialists
    from plots.notebook_tools import load_actors
    by_angle = [load_actors(r["models"], env, MAPPO)[0] for r in selected_specialists(POLICY_ROOT)]
    assert len(by_angle) == 7
    return [_InterpolatedPolicy(i, by_angle) for i in range(6)]


class _Static270(_AmbientTracker):
    """Holds every rotor at a fixed 270 deg heading: action = (270 - ambient direction) / 30."""
    def act(self, obs, states, masks, deterministic=True):
        import torch
        offset = (270.0 - float(obs[0, 4]) + 180.0) % 360.0 - 180.0
        return torch.full((1, 1), offset / 30.0), states


_make_controller = make_controller


def make_controller(name, env):
    if name == "static270":
        return [_Static270() for _ in range(6)]
    return _make_controller(name, env)
