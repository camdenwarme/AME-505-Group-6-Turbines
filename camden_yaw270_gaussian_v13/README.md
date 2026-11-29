# Constant 270-degree yaw-target specialist

Selected V13 six-turbine Gaussian-reward checkpoint at update 24; fixed-wind validation energy 1.434893 MWh over 800 seconds.

Install Python requirements with `pip install -r requirements-notebook.txt`. The local OFF and light_mappo sources are included. Load the six actors from `yaw270_checkpoint/models` using `plots.notebook_tools.load_actors(checkpoint, env, Path('vendor/light_mappo'))`. Create the environment with the layout, rotor diameter, upstream sensor distance, wind state mode, and yaw-target action mode in `yaw270_checkpoint/config.json`. `config.original.json` preserves the exact original training record.
