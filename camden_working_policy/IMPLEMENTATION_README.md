# Implement the frozen wind-farm policy in a CFD simulation

This is an **inference-only** integration guide. The seven angle specialists are already trained. The CFD workflow needs to reproduce the farm and measurements, evaluate the saved actor weights, blend neighboring specialist actions, and apply yaw commands. It does not need PPO, critics, rewards, training episodes, or an RL trainer. The instructions are independent of whether the CFD side uses MATLAB, ANSYS, or another tool.

## 1. Calibrate the CFD farm and turbine model

Use an east–north horizontal coordinate system, with flow **toward +x** when the meteorological wind is **from 270°**. Place six identical turbines at rotor centers:

| Turbine | x (m) | y (m) | hub z (m) |
| --- | ---: | ---: | ---: |
| 1 | 0 | −125 | 119 |
| 2 | 0 | +125 | 119 |
| 3 | 500 | −125 | 119 |
| 4 | 500 | +125 | 119 |
| 5 | 1000 | −125 | 119 |
| 6 | 1000 | +125 | 119 |

Each rotor has **130 m diameter**, 65 m radius, and 13,273.23 m² swept area. Downwind columns are 500 m apart; rows are 250 m apart. The OFF/FLORIS reference uses air density **1.225 kg/m³**, ambient turbulence intensity **3%**, shear exponent **0.12** referenced at 119 m, and zero veer. Its numerical/control step is **4 s**. Initial headings and wake history are aligned to the initial global wind. The OFF temporary-wind-farm model retains 200 observation points per turbine and propagates wake states with its frozen-turbulence setting.

For the 2D actuator disk, use these **exact reference files** from the pushed bundle:

- [`working_policy/physics/power_thrust_curve_130m.csv`](working_policy/physics/power_thrust_curve_130m.csv): wind speed, electrical power, and thrust coefficient over the full FLORIS turbine table.
- [`working_policy/physics/floris_turbine_130m_effective.yaml`](working_policy/physics/floris_turbine_130m_effective.yaml): the effective FLORIS turbine definition after the Python wrapper changes the native 198 m rotor to 130 m. It scales power by `(130/198)²` and leaves the Ct table unchanged. Its yaw cosine-loss exponent is 1.88; reference tilt is 6°.
- [`working_policy/physics/floris_gch_wake.yaml`](working_policy/physics/floris_gch_wake.yaml) and [`floris_solver_grid.yaml`](working_policy/physics/floris_solver_grid.yaml): Gauss velocity deficit, Jimenez deflection, Crespo–Hernández turbulence, and the 3-point turbine grid, with their exact parameter values.
- [`working_policy/physics/physical_config.json`](working_policy/physics/physical_config.json): machine-readable geometry, ambient conditions, timing, and the 8 m/s isolated-turbine reference targets.

At 8 m/s, the aligned isolated turbine table gives **1.914103 MW**, **Ct = 0.873**, and **454.23 kN thrust** for the 130 m disk at the stated density. Match isolated power and thrust over the wind-speed range first. Then calibrate the **2D** disk forcing and mixing against downstream power and local velocities in the six-turbine arrangement, especially at the 50 m measurement points described below. The 3D FLORIS wake parameters are reference behavior; copying Ct alone into a 2D solver does not reproduce 3D wake recovery. Keep the domain large enough that inlet, outlet, and lateral boundaries do not alter those farm measurements. Retain the same geometry and wind-direction convention throughout calibration.

## 2. Evaluate the frozen policy in the CFD time loop

The bundle contains seven specialists for global wind-from directions **255°, 260°, 265°, 270°, 275°, 280°, and 285°**. Each specialist has **six different actor files**, `working_policy/yaw{angle}/models/actor_agent0.pt` through `actor_agent5.pt`. Actor `i` always controls turbine `i+1` in the table above. [`working_policy/manifest.json`](working_policy/manifest.json) records the chosen checkpoint for each angle. The Python reference implementation is [`plots/angle_sweep_tools.py`](plots/angle_sweep_tools.py) (`_InterpolatedPolicy`) plus [`plots/notebook_tools.py`](plots/notebook_tools.py) (`load_actors`). [`Working_Policy.ipynb`](Working_Policy.ipynb) runs this exact frozen policy against a user-supplied wind function.

At every 4 s decision, collect the following **11 raw values for each turbine `i`**, in this exact order and unit system:

| Index | Actor input | How to obtain it |
| ---: | --- | --- |
| 0 | Local point wind speed, m/s | Magnitude of horizontal velocity at `(x_i − 50 m, y_i, z = 119 m)`. |
| 1 | Local point **wind-from** direction, degrees | From that same horizontal velocity vector; wrap to `[0, 360)`. With x east and y north, `mod(270 − atan2d(v_y,v_x), 360)`. |
| 2 | Local yaw misalignment, degrees | `wrap180(local_direction_i − heading_i)`. This is derived; it is **not** an additional field query. |
| 3 | Global ambient wind speed, m/s | The imposed or measured free-stream input at this time. |
| 4 | Global ambient **wind-from** direction, degrees | The imposed or measured free-stream direction at this time. |
| 5–10 | Headings of turbines 1–6, degrees | Six absolute rotor headings in the fixed turbine order above, each wrapped to `[0, 360)`. |

`wrap180(x) = mod(x + 180, 360) − 180`. Use the **same global speed and direction and the same six headings in every actor's observation**; only the first three entries vary by turbine. The current Python implementation samples at a point **50 m west**, even when the wind direction varies, and excludes the turbine's **own** wake source from that point-flow calculation. A CFD field normally includes all turbine effects; a naive point probe can therefore differ from the trained input. Match that measurement definition as closely as the CFD data allow and check the resulting local speed/direction against the Python reference before using the policy. The Python environment rejects nonforward point flow; it has no trained fallback for reversed local flow.

No other actor observations are missing: **power, thrust, wake history, rewards, critic state, episode time, and time remaining are not actor inputs**. In particular, the saved critic weights are not needed for deployment.

### Convert or call the actor weights

The simplest faithful path is to call the bundled Python/PyTorch actor inference from the CFD workflow. If the solver environment cannot call Python, export the `.pt` state dictionaries to the target language (for example, MATLAB arrays) and reproduce the network operations exactly. These actors are **feedforward**, so no recurrent memory is required. For each actor:

1. Cast the 11-value input to `float32` and apply its **learned 11-feature LayerNorm** (`base.feature_norm.weight/bias`, epsilon `1e−5`). This is per-observation LayerNorm, not a fixed mean/std normalization.
2. Apply `base.mlp.fc1`: linear `11→64`, ReLU, then learned 64-feature LayerNorm (`fc1.2.weight/bias`, epsilon `1e−5`).
3. Apply `base.mlp.fc2.0`: linear `64→64`, ReLU, then its learned 64-feature LayerNorm (`fc2.0.2.weight/bias`). `base.mlp.fc_h` appears in the state dictionary as a construction template but is **not used in the forward pass**.
4. Apply `act.action_out.fc_mean`: linear `64→1`, giving Gaussian mean `μ`. For deterministic deployment use `a = 6·tanh(μ/6)`, yielding one action in `[−6, 6]`. The saved Gaussian log-standard-deviation is for stochastic training and is unused here.

The weights are saved in PyTorch `Linear` convention `(output, input)`, so a MATLAB column-vector implementation uses `W*x + b`. Check the converted network against Python on the **same 11-value input** before connecting it to CFD. Do not average network weights across specialists; run both actors and blend their **output actions**.

### Blend the two neighboring specialists

For the current **global** wind-from direction `θ`, find adjacent specialist angles `θ_low ≤ θ ≤ θ_high`. For each turbine, run its actor from both angle folders on the **same current observation**. Blend the two deterministic actions with

`w = (θ − θ_low)/(θ_high − θ_low)`,  `a_i = (1 − w) a_i,low + w a_i,high`.

At an exact specialist angle, use that specialist. Below 255° or above 285°, use the nearest endpoint specialist with no extrapolation. At 257.5°, for example, the 255° and 260° actions have equal weight. Interpolation is across **global wind direction** only; wind speed is passed into the actors but they were trained at **8 m/s**, so performance at other speeds is unverified.

### Turn the action into a yaw command

Each blended `a_i` is a **wind-relative yaw target parameter**, not a yaw rate in degrees per second. Match the Python actuator rule:

```text
target_heading_i = global_direction_deg + 30 * clip(a_i, -6, 6)
heading_error_i = wrap180(target_heading_i - current_heading_i)
yaw_rate_i = clip(heading_error_i / 4 seconds, -6, +6) degrees/second
```

Apply that rate during the next 4 s interval, then query new field values and repeat. Positive rate increases absolute heading. The custom Python controller uses the **6°/s** cap even though the underlying OFF turbine YAML contains a separate 0.3°/s parameter; that YAML limit is not what controls these policy rollouts. Retain the solver's own physical yaw dynamics if desired, but a different cap or lag changes the policy's closed-loop behavior.

## Integration check

Before evaluating performance, replay the same `f(t)` in [`Working_Policy.ipynb`](Working_Policy.ipynb) and the CFD setup. Compare, at matched times, all 11 observation entries per turbine, the neighboring specialist angles and interpolation weight, both sets of six actor outputs, requested headings, and applied yaw rates. Then compare per-turbine power and farm power. The notebook saves the sampled wind and Python trajectories; use these as the reference signals. This check isolates actor-conversion errors from CFD calibration differences. No retraining is involved.
