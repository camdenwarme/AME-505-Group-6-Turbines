"""Evaluate every controller on every wind case (no training). Resumable."""
import argparse, json, multiprocessing as mp, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import common


def run_one(model, case, scenario, controller):
    import pandas as pd, torch
    torch.set_num_threads(1)
    from evaluate_wind_farm import evaluate_episode
    folder = common.RESULTS / "episodes" / model / case
    done = folder / f"{controller}.json"
    if done.is_file():
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scenario.json").write_text(json.dumps(scenario.to_dict()))
    start, raw = time.time(), folder / f"{controller}.csv"
    env = common.make_env(scenario)
    try:
        result = evaluate_episode(env, common.make_controller(controller, env), scenario=scenario,
                                  trajectory_path=raw, baseline_max_rate_deg_s=3.0)
    finally:
        env.close()
    pd.read_csv(raw).to_csv(folder / f"{controller}.csv.gz", index=False, float_format="%.6g")
    raw.unlink()
    result.update(model=model, case=case, controller=controller, runtime_s=time.time() - start)
    done.write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    import wind_models
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=60)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--only", help="run cases whose model/case contains this text")
    p.add_argument("--controllers", default="policy,tracker,tracker_fast")
    p.add_argument("--models", default="constant,linear,gust,sine")
    a = p.parse_args()
    jobs = [(m, c, s, k) for m, c, s in wind_models.cases(a.seeds) for k in a.controllers.split(",")
            if m in a.models.split(",") and (not a.only or a.only in f"{m}/{c}")]
    start, failed = time.time(), 0
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, *j): j for j in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            j = futures[f]
            try:
                print(f"{n}/{len(jobs)} {time.time()-start:.0f}s {j[0]}/{j[1]} {j[3]} "
                      f"{f.result()['farm_energy_mwh']:.5f} MWh", flush=True)
            except Exception as e:
                failed += 1
                print(f"FAILED {j[0]}/{j[1]} {j[3]}: {e!r}", flush=True)
    print(f"finished, {failed} failed", flush=True)
