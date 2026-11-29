# Six-turbine yaw-target policy: fixed 270° wind

This bundle contains the **V13 yaw270 specialist**, selected from its update-24 checkpoint. It was trained from scratch for constant wind of **8 m/s from 270°**. Its delayed reward uses Gaussian downstream weights. The six actors are separate; each outputs one wind-relative yaw target.

## Physical model

| Setting | Value |
| --- | --- |
| Simulator | OFF temporal wind farm solver with FLORIS 4.7; bundled in `OFF/` |
| Wake settings | FLORIS Gauss velocity and Jimenez deflection from `OFF/02_Examples_and_Cases/00_Inputs/01_FLORIS/02_Wake/gch.yaml` |
| Turbine source | `iea_10MW` power/thrust table, scaled from 198 m to **130 m rotor diameter** |
| Hub height | 119 m |
| Rated power after scaling | 4.310785 MW per turbine; 25.864708 MW for six |
| Ambient conditions | 8 m/s from 270°, turbulence intensity 0.03, shear exponent 0.12, air density 1.225 kg/m³ |
| Decision interval | 4 s; 200 decisions per 800 s episode |
| Yaw actuator | At most ±6°/s |
| Local wind sensor | One point 50 m west of each tower at hub height; its own turbine is excluded from the point-flow query |

Positions are in metres, with `x` east and `y` north:

| Turbine | x | y |
| --- | ---: | ---: |
| 1 | 0 | −125 |
| 2 | 0 | +125 |
| 3 | 500 | −125 |
| 4 | 500 | +125 |
| 5 | 1000 | −125 |
| 6 | 1000 | +125 |

The 500 m downwind spacing is 3.846 rotor diameters; the 250 m crosswind spacing is 1.923 rotor diameters. The layout in `layout_d.json` and `yaw270_checkpoint/config.json` is expressed in rotor diameters.

## Policy and training

| Setting | Value |
| --- | --- |
| Algorithm | PPO through bundled light_mappo; six independent feedforward actors |
| Actor input | 11 values: local point wind speed, local point wind-from direction, local yaw misalignment, global wind speed, global wind-from direction, then headings of turbines 1–6 |
| Actor output | One scalar in [−6, 6]; one unit requests a 30° offset from global wind direction, then the ±6°/s actuator limit applies |
| Critics | Six individual farm-contribution critics and one centralized farm critic; `team_reward_weight=0`, so actor updates use individual advantages |
| Network | Hidden size 64, one layer, ReLU, input feature normalization enabled; no recurrence |
| PPO | 7 epochs, 1 minibatch, clip parameter 0.2, entropy coefficient 0.01 |
| Optimizer | Actor and critic learning rates 0.0002; Adam epsilon 1e−5; max gradient norm 10 |
| Returns | `gamma=1.0`, GAE `lambda=0.97` |
| Sampling | 56 parallel episode workers × 200 decisions = 11,200 transitions per PPO update; one numerical-library thread per worker; no extra FLORIS query workers |
| Seeds | Training seed 1, wind seed 123, validation wind seed 456; wind is fixed, so wind seeds do not create different wind profiles here |
| Checkpoints | Saved and validated every 4 updates; 40 updates trained for this angle; update 24 had the highest saved fixed-wind validation energy |

For each actor, the delayed reward is its own measured power plus Gaussian-weighted downstream turbine power at a wake-travel delay. The weight is based on the aligned source turbine's Gauss/Jimenez reference wake width; the delay is `ceil(projected downstream distance / (8 m/s × 4 s))`. The reward also penalizes large yaw misalignment, increasing smoothly from 75° to its full penalty at 90°. Training takes 32 additional simulator steps after each 200-decision episode to finish delayed reward measurements. Those extra steps are not policy transitions or part of the reported 800 s energy.

The config retains speed bounds 6–10 m/s and direction half-width 15° from the general wind generator, but `wind_mode="off"` means **this checkpoint saw only constant 8 m/s, 270° wind**.

## Saved checkpoint and validation

`yaw270_checkpoint/models/` contains the six actor weights, six individual critics, centralized critic, optimizer/RNG state, and checkpoint metadata. `yaw270_checkpoint/config.json` contains portable paths; `config.original.json` and `models/checkpoint_metadata.original.json` preserve the original training records. The exported `models/checkpoint_metadata.json` corrects an original labeling error: the source metadata said `yaw_rate`, although the saved training config and environment used `yaw_target`. No model weights are changed.

The deterministic greedy policy produced **1.434893 MWh** over the fixed 800 s validation episode. The aligned baseline produced **1.121673 MWh**, a **27.92%** gain on this one fixed case. These are measured OFF episode energies; they are not a dynamic-wind test result.

To test from this directory with Python 3.11 or newer:

```bash
python -m pip install -r requirements-notebook.txt
python - <<'PY'
import json
from pathlib import Path
from wind_farm_env import WindFarmEnv
from plots.notebook_tools import load_actors
from evaluate_wind_farm import evaluate_episode

config = json.loads(Path('yaw270_checkpoint/config.json').read_text())
env = WindFarmEnv(
    episode_length=config['episode_length'], dt=config['dt'],
    wind_speed=config['wind_speed'], wind_direction=config['wind_direction'],
    layout=config['layout_d'], rotor_diameter_m=config['rotor_diameter_m'],
    upstream_distance_m=config['upstream_distance_m'],
    wind_state_mode=config['wind_state_mode'], action_mode=config['action_mode'])
try:
    actors, _ = load_actors('yaw270_checkpoint/models', env, Path('vendor/light_mappo'))
    print('Policy MWh:', evaluate_episode(env, actors)['farm_energy_mwh'])
    print('Aligned baseline MWh:', evaluate_episode(env)['farm_energy_mwh'])
finally:
    env.close()
PY
```

This runs two full OFF episodes. The package includes the locally supplied light_mappo source and OFF snapshot, plus their license files. Exact original trainer arguments are retained in `yaw270_checkpoint/config.original.json`.
