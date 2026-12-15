"""Run one specialist set alone (no blending) at a constant wind, e.g. 270 deg actors at 272.5 deg."""
import sys, json
import common, wind_models
from evaluate_wind_farm import evaluate_episode
from plots.notebook_tools import load_actors

if __name__ == "__main__":
    angle, direction = int(sys.argv[1]), float(sys.argv[2])
    common.patch_floris()
    sc = wind_models.constant(8.0, direction)
    env = common.make_env(sc)
    try:
        pol = load_actors(common.POLICY_ROOT / f"yaw{angle}" / "models", env, common.MAPPO)[0]
        out = common.RESULTS / "single_specialist" / f"yaw{angle}_at_{direction:g}deg.csv"
        r = evaluate_episode(env, pol, scenario=sc, trajectory_path=out)
        print(angle, direction, round(r["farm_energy_mwh"], 5))
    finally:
        env.close()
