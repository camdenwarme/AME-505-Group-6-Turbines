# Copyright (C) <2024>, M Becker (TUDelft), M Lejeune (UCLouvain)

# List of the contributors to the development of OFF: see LICENSE file.
# Description and complete License: see LICENSE file.
	
# This program (OFF) is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program (see COPYING file).  If not, see <https://www.gnu.org/licenses/>.

"""Opt-in OFF acceleration: isolated persistent query processes, unchanged wake equations.

Only compact temporary-farm arrays cross process boundaries. Full simulator
state, history propagation, control order, and energy integration stay in OFF.
No result caching or grid/coefficient approximations are used.
"""
import copy
import ctypes
import multiprocessing as mp
import os
import signal
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd
from floris import FlorisModel
from floris.core.rotor_velocity import average_velocity

import off.utils as ot
import off.windfarm as wfm
from off.wake_solver import TWFSolver


def _pack_query(kind, target, layout, turbine_states, ambient_states, **extra):
    return dict(kind=kind, target=int(target), layout=np.array(layout, copy=True),
                yaw=np.array([s.get_current_yaw() for s in turbine_states], dtype=float).reshape(1,-1),
                speed=float(ambient_states[0].get_turbine_wind_speed_abs()),
                direction=float(ambient_states[0].get_turbine_wind_dir()), **extra)


def _world_vector(u, v, direction):
    angle = np.deg2rad(270.0-direction)
    return np.array([np.cos(angle)*u - np.sin(angle)*v,
                     np.sin(angle)*u + np.cos(angle)*v])


class _LocalQueryRunner:
    """Bound model reuse by query kind/topology; always recompute physical flow."""
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        types = self.config["farm"]["turbine_type"]
        # The active case is a homogeneous IEA 10MW farm.
        if any(item != types[0] for item in types[1:]):
            raise ValueError("The accelerated path currently requires a homogeneous turbine type.")
        self.config["farm"]["turbine_type"] = [types[0]]
        self.models = OrderedDict()

    def solve(self, query):
        if query["kind"] == "direct":
            return query["vector"]
        layout = query["layout"]
        key = (query["kind"], len(layout))
        if key not in self.models:
            self.models[key] = [FlorisModel(copy.deepcopy(self.config)), None]
            if len(self.models) > 4:
                self.models.popitem(last=False)
        self.models.move_to_end(key)
        model, previous = self.models[key]
        yaw = (query["yaw"]+180.0)%360.0-180.0
        safe_yaw = np.clip(yaw, -90+1e-6, 90-1e-6)
        # Exact equality only: reuse configuration, NEVER a previous flow result.
        signature = (layout[:, :2].shape, layout[:, :2].tobytes(),
                     query["speed"], query["direction"])
        if signature == previous:
            # Unlike set(), set_operation() does not reconstruct FLORIS Core.
            model.set_operation(yaw_angles=safe_yaw)
        else:
            # Direct scalar wind arrays avoid allocating/unpacking TimeSeries.
            model.set(layout_x=layout[:,0], layout_y=layout[:,1],
                      wind_speeds=[query["speed"]], wind_directions=[query["direction"]],
                      turbulence_intensities=[.06], yaw_angles=safe_yaw)
            self.models[key][1] = signature
        if query["kind"] == "point":
            location = query["location"]
            model.sample_flow_at_points(location[0:1], location[1:2], location[2:3])
            field = model.core.flow_field
            return _world_vector(float(field.u_sorted[0,0,0,0]),
                                 float(field.v_sorted[0,0,0,0]), query["direction"])
        model.run()
        i = query["index"]
        field = model.core.flow_field
        weights = model.core.grid.cubature_weights
        method = "simple-mean" if weights is None else "simple-cubature"
        u = average_velocity(field.u, method=method, cubature_weights=weights)[0,i]
        v = average_velocity(field.v, method=method, cubature_weights=weights)[0,i]
        velocity = _world_vector(u, v, query["direction"])
        power = float(model.get_turbine_powers().reshape(-1)[i])
        if abs(yaw[0,i]) >= 90:
            power = 0.0
        # Preserve all original OFF/FLORIS measurement columns.
        return np.array([model.turbine_average_velocities.reshape(-1)[i],
                         model.get_turbine_thrust_coefficients().reshape(-1)[i],
                         model.get_turbine_ais().reshape(-1)[i],
                         model.get_turbine_TIs().reshape(-1)[i], power, *velocity])


_QUERY_RUNNER = None


def _initialize_query_process(config):
    # Do not leave nested solver processes orphaned if an episode worker dies.
    if os.name == "posix":
        parent = os.getppid()
        try:
            ctypes.CDLL(None).prctl(1, signal.SIGTERM)
            if os.getppid() != parent or parent == 1:
                raise SystemExit()
        except AttributeError:
            pass
    global _QUERY_RUNNER
    _QUERY_RUNNER = _LocalQueryRunner(config)


def _solve_in_process(query):
    return _QUERY_RUNNER.solve(query)


@contextmanager
def _single_numerical_thread():
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    old = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ[key] = "1"
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class QueryEngine:
    """One reusable pool per simulation worker, including across episode resets."""
    def __init__(self, config, workers=1):
        self.config = copy.deepcopy(config)
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("QueryEngine needs at least one worker process.")
        self.pool = None
        self.local = None

    def solve(self, queries):
        with _single_numerical_thread():
            if self.pool is None:
                self.pool = ProcessPoolExecutor(
                    max_workers=self.workers, mp_context=mp.get_context("spawn"),
                    initializer=_initialize_query_process, initargs=(self.config,))
            futures = [self.pool.submit(_solve_in_process, query) for query in queries]
        return [future.result() for future in futures]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


class FastTWFSolver(TWFSolver):
    """Prepare independent rotor/sensor queries before OFF applies side effects."""
    @classmethod
    def attach(cls, solver, sensor_locations, engine):
        instance = cls.__new__(cls)
        instance.__dict__.update(solver.__dict__)
        instance._engine = engine
        instance._sensors = np.array(sensor_locations, copy=True)
        instance._rotor_results = None
        instance._sensor_results = None
        return instance

    def prepare_step(self, wind_farm):
        self._step_layout = wind_farm.get_layout()
        self._step_ops = [t.observation_points.get_world_coord() for t in wind_farm.turbines]
        queries = [self._build_rotor_query(i, wind_farm) for i in range(wind_farm.nT)]
        queries += [self._build_sensor_query(location, wind_farm, exclude_turbine=i, vector=True)
                    for i, location in enumerate(self._sensors)]
        results = self._engine.solve(queries)
        self._rotor_results = results[:wind_farm.nT]
        self._sensor_results = results[wind_farm.nT:]

    def get_measurements(self, i_t, wind_farm):
        if self._rotor_results is None:
            raise RuntimeError("Call prepare_step before querying the accelerated solver.")
        values = self._rotor_results[i_t]
        measurement = pd.DataFrame([[i_t, *values]], columns=[
            "t_idx", "u_abs_eff_FLORIS", "Ct_FLORIS", "AI_FLORIS", "TI_FLORIS",
            "Power_FLORIS", "u_world_FLORIS", "v_world_FLORIS"])
        return values[-2:].copy(), self._get_wind_speeds_op(i_t, wind_farm), measurement

    def sample_velocity_at_point(self, location, wind_farm, *, exclude_turbine):
        if self._sensor_results is not None and np.array_equal(location, self._sensors[exclude_turbine]):
            return np.array(self._sensor_results[exclude_turbine], copy=True)
        return super().sample_velocity_at_point(location, wind_farm, exclude_turbine=exclude_turbine)

    def _build_rotor_query(self, i_t: int, wind_farm: wfm.WindFarm) -> tuple:
        """
        Calculates the effective wind speed at the rotor plane of turbine i_t
        Parameters
        ----------
        i_t : int
            index of the turbine to find the wind speeds for
        wind_farm
            influencing wind farm

        Returns
        -------
        nd.array
            [u,v] wind speeds at the rotor plane
        """
        wind_farm_layout = self._step_layout
        inf_turbines = np.arange(wind_farm.nT)[wind_farm.dependencies[i_t, :]]
        i_t_tmp = np.sum(wind_farm.dependencies[i_t, 0:i_t])
        twf_layout = np.zeros((inf_turbines.shape[0], 4))
        twf_t_states = []
        twf_a_states = []
        rotor_center_i_t = wind_farm.turbines[i_t].get_rotor_pos()
        for idx in np.arange(inf_turbines.shape[0]):
            if idx == i_t_tmp:
                twf_layout[idx, :] = wind_farm_layout[i_t, :]
                twf_t_states.append(wind_farm.turbines[i_t].turbine_states.create_interpolated_state(0, 1, 1, 0))
                twf_a_states.append(wind_farm.turbines[i_t].ambient_states.create_interpolated_state(0, 1, 1, 0))
                continue
            op_locations = self._step_ops[inf_turbines[idx]]
            ind_op = ot.ot_get_closest_2_points_3d_sorted(rotor_center_i_t, op_locations)
            point_a = op_locations[ind_op[0], 0:2].transpose()
            point_b = op_locations[ind_op[1], 0:2].transpose()
            point_c = rotor_center_i_t[0:2].transpose()
            weight_d = (point_b - point_a) @ (point_c - point_a) / ((point_b - point_a) @ (point_b - point_a))
            weight_d = np.fmin(np.fmax(weight_d, 0), 1)
            r0 = 1 - weight_d
            r1 = weight_d
            tmp_op = op_locations[ind_op[0], 0:3] * r0 + op_locations[ind_op[1], 0:3] * r1
            twf_a_states.append(wind_farm.turbines[inf_turbines[idx]].ambient_states.create_interpolated_state(ind_op[0], ind_op[1], r0, r1))
            twf_t_states.append(wind_farm.turbines[inf_turbines[idx]].turbine_states.create_interpolated_state(ind_op[0], ind_op[1], r0, r1))
            tmp_phi = twf_a_states[-1].get_turbine_wind_dir()
            tmp_phi = ot.ot_deg2rad(tmp_phi)
            vec_op2t = wind_farm.turbines[inf_turbines[idx]].observation_points.get_vec_op_to_turbine(ind_op[0]) * r0 + wind_farm.turbines[inf_turbines[idx]].observation_points.get_vec_op_to_turbine(ind_op[1]) * r1
            twf_layout[idx, 0:3] = tmp_op + np.array([[np.cos(tmp_phi), -np.sin(tmp_phi), 0], [np.sin(tmp_phi), np.cos(tmp_phi), 0], [0, 0, 1]]) @ vec_op2t
            twf_layout[idx, 3] = wind_farm_layout[inf_turbines[idx], 3]
        return _pack_query('rotor', i_t, twf_layout, twf_t_states, twf_a_states, index=int(i_t_tmp))

    def _build_sensor_query(self, loc: np.ndarray, wind_farm: wfm.WindFarm, *, exclude_turbine=None, vector=False) -> np.ndarray:
        """Sample a location using the history-dependent temporary wind farm.

        Vector sensor queries use an isolated FLORIS instance and omit the
        measured turbine entirely, including its historical wake states.
        """
        wind_farm_layout = self._step_layout
        inf_turbines = np.arange(wind_farm.nT)
        if exclude_turbine is not None:
            inf_turbines = inf_turbines[inf_turbines != exclude_turbine]
        if len(inf_turbines) == 0:
            ambient = wind_farm.turbines[exclude_turbine].ambient_states
            angle = np.deg2rad(270.0 - ambient.get_turbine_wind_dir())
            speed = ambient.get_turbine_wind_speed_abs()
            return {'kind': 'direct', 'vector': speed * np.array([np.cos(angle), np.sin(angle)])}
        twf_layout = np.zeros((inf_turbines.shape[0], 4))
        twf_t_states = []
        twf_a_states = []
        for idx in np.arange(inf_turbines.shape[0]):
            op_locations = self._step_ops[inf_turbines[idx]]
            ind_op = ot.ot_get_closest_2_points_3d_sorted(loc, op_locations)
            point_a = op_locations[ind_op[0], 0:2].transpose()
            point_b = op_locations[ind_op[1], 0:2].transpose()
            point_c = loc[0:2].transpose()
            separation2 = (point_b - point_a) @ (point_b - point_a)
            weight_d = (point_b - point_a) @ (point_c - point_a) / separation2 if separation2 > 1e-12 else 0.0
            weight_d = np.fmin(np.fmax(weight_d, 0), 1)
            r0 = 1 - weight_d
            r1 = weight_d
            tmp_op = op_locations[ind_op[0], 0:3] * r0 + op_locations[ind_op[1], 0:3] * r1
            twf_a_states.append(wind_farm.turbines[inf_turbines[idx]].ambient_states.create_interpolated_state(ind_op[0], ind_op[1], r0, r1))
            twf_t_states.append(wind_farm.turbines[inf_turbines[idx]].turbine_states.create_interpolated_state(ind_op[0], ind_op[1], r0, r1))
            tmp_phi = twf_a_states[-1].get_turbine_wind_dir()
            tmp_phi = ot.ot_deg2rad(tmp_phi)
            vec_op2t = wind_farm.turbines[inf_turbines[idx]].observation_points.get_vec_op_to_turbine(ind_op[0]) * r0 + wind_farm.turbines[inf_turbines[idx]].observation_points.get_vec_op_to_turbine(ind_op[1]) * r1
            twf_layout[idx, 0:3] = tmp_op + np.array([[np.cos(tmp_phi), -np.sin(tmp_phi), 0], [np.sin(tmp_phi), np.cos(tmp_phi), 0], [0, 0, 1]]) @ vec_op2t
            twf_layout[idx, 3] = wind_farm_layout[inf_turbines[idx], 3]
        return _pack_query('point', exclude_turbine, twf_layout, twf_t_states, twf_a_states, location=np.array(loc, copy=True))
