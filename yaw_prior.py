"""Yaw lookup tables (LUT) by ambient wind direction (--yaw-prior lut, eval_lut_controller.py).

A table is a CSV with header ``direction,T1,...,TN``: yaw targets in degrees
(FLORIS convention, which equals WindFarmEnv's offset action: local wind
direction minus rotor heading) at each ambient wind direction in degrees.
"""

from pathlib import Path

import numpy as np


def load_lut(path):
    """(rows, 1 + N) float array: direction column, then one column per turbine."""
    table = np.loadtxt(Path(path), delimiter=",", skiprows=1, ndmin=2)
    if table.shape[0] < 2 or table.shape[1] < 2 or not np.isfinite(table).all():
        raise ValueError(f"{path}: expected a finite 'direction,T1,...' table with at least two rows.")
    if np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"{path}: directions must be strictly increasing.")
    return table


def lut_targets(table, direction_deg):
    """Per-turbine table yaw at this direction: linear in direction, clamped to the table ends."""
    return np.array([np.interp(direction_deg, table[:, 0], table[:, 1 + i])
                     for i in range(table.shape[1] - 1)])
