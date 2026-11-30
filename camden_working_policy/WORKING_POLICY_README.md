# Working linear yaw policy

`Working_Policy.ipynb` evaluates a **frozen linear interpolation** of seven angle-specialist policies (255°, 260°, 265°, 270°, 275°, 280°, 285°). Each specialist contains six actor weights, one per turbine. The notebook's first cell explains the input function `f(t_seconds)`, the 11-value actor observation, the yaw-action conversion, and the physical FLORIS/OFF settings needed as reference targets for a 2D actuator-disk CFD model.

## Files to push

- `Working_Policy.ipynb` is the editable evaluation notebook.
- `Working_Policy_bundle.zip` is a standalone release. After V13 cell 1 trains yaw255, it includes the notebook, all seven frozen actor sets, their configs and metadata, effective 130 m power/Ct curve, wake parameters, OFF source, vendored `light_mappo`, and runtime Python files.
- `working_policy/` is the unpacked model and physics reference used by the notebook in this project directory. `prepare_working_policy.py` recreates it and the ZIP from the saved V13 selections without running simulations.

The previously selected 260°–285° checkpoints are updates **8, 20, 24, 20, 16, 16** in ascending angle order. V13 cell 1 will select the new 255° checkpoint at the first validation score above 2.155 MWh or, if none crosses it, the best checkpoint through update 16. `working_policy/manifest.json` records all selected actor hashes. The ZIP contains inference weights only; critics and optimizer states are unnecessary for running this frozen controller.

## Run from the standalone ZIP

Unzip `Working_Policy_bundle.zip` and enter `Working_Policy_release/`. With Python 3.11 and the project packages available, install the dependencies:

```bash
python -m pip install -r requirements-notebook.txt
```

Open `Working_Policy.ipynb` in that directory. Edit `f(t_s)` in cell 1, then run cells 1–3. Cell 1 previews wind without OFF; cell 2 runs the policy and a 3°/s capped local wind-seeking reference; cell 3 plots the saved wind and power trajectories. The default example is 8 m/s with direction changing linearly from 255° to 285° over 800 s.

For CFD, use `working_policy/physics/power_thrust_curve_130m.csv` and `floris_turbine_130m_effective.yaml` as isolated turbine power/thrust targets, and `floris_gch_wake.yaml` for the FLORIS wake setup. A 2D actuator disk still needs its own force and mixing calibration against these targets; the FLORIS coefficients cannot be transferred as a complete 2D calibration.
