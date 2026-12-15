"""Wake-field video: policy and yaw tracker side by side on the same wind.

    python wake_video.py --model sine --seed 3
    python wake_video.py --model constant --speed 8 --direction 270

The field is OFF's own dynamic (FLORIDyn) wake solution, with travelling wakes, not a
steady FLORIS snapshot. OFF solves the flow "as seen from" one location at a time; here that
solve is repeated on a node grid and blended between nodes. Fields are cached as .npz, so
restyling a video does not rerun the simulation.
"""
import argparse, copy, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import common, wind_models

X0, X1, Y0, Y1 = -250.0, 1625.0, -500.0, 500.0
NODE, PIXEL = 125.0, 12.5
HUB = 119.0


class _PatchSampler:
    """Stands in for OFF's point sensor: same wake set-up, but samples a patch of points."""
    def __init__(self, wake):
        self.wake = copy.copy(wake)
        from floris import FlorisModel
        config = copy.deepcopy(wake.fmodel.core.as_dict())
        config["farm"]["turbine_type"] = [config["farm"]["turbine_type"][0]]
        self.wake.fmodel = FlorisModel(config)
        offset = np.arange(-NODE, NODE + 1, PIXEL)
        self.dx, self.dy = (a.ravel() for a in np.meshgrid(offset, offset))

    def set_wind_farm(self, *args):
        self.wake.set_wind_farm(*args)

    def get_point_velocity_world(self, loc):
        x, y = loc[0] + self.dx, loc[1] + self.dy
        return self.wake.fmodel.sample_flow_at_points(x, y, np.full_like(x, HUB)).ravel()


def wake_field(env, sampler):
    solver, farm = env.interface.off_sim.wake_solver, env.interface.wind_farm
    nx, ny = int((X1 - X0) / NODE) + 1, int((Y1 - Y0) / NODE) + 1
    k = int(NODE / PIXEL)
    total = np.zeros(((ny + 1) * k + 1, (nx + 1) * k + 1))
    weight = np.zeros_like(total)
    hat = 1 - np.abs(np.arange(-k, k + 1)) / k
    hat = np.outer(hat, hat)
    saved = getattr(solver, "_point_sensor_wake", None)
    solver._point_sensor_wake = sampler
    try:
        for j in range(ny):
            for i in range(nx):
                loc = np.array([X0 + i * NODE, Y0 + j * NODE, HUB])
                patch = solver._get_wind_speeds_location(loc, farm, vector=True)
                view = np.s_[j * k:j * k + 2 * k + 1, i * k:i * k + 2 * k + 1]
                total[view] += hat * patch.reshape(2 * k + 1, 2 * k + 1)
                weight[view] += hat
    finally:
        if saved is None:
            del solver._point_sensor_wake
        else:
            solver._point_sensor_wake = saved
    return (total / np.maximum(weight, 1e-9))[k:-k, k:-k].astype(np.float32)


def simulate(scenario, controller, path, stride=1):
    import torch
    torch.set_num_threads(1)
    env = common.make_env(scenario)
    try:
        obs = env.reset(scenario=scenario)
        policies = common.make_controller(controller, env)
        from evaluate_wind_farm import wind_seeking_actions
        sampler = _PatchSampler(env.interface.off_sim.wake_solver.floris_wake)
        rec = {k: [] for k in ("field", "heading", "speed", "direction", "power", "energy")}
        mask, state = np.ones((1, 1), np.float32), np.zeros((1, 1, 64), np.float32)

        def record(tick):
            if tick % stride == 0:
                with env._scope():
                    rec["field"].append(wake_field(env, sampler))
            else:
                return
            rec["heading"].append([t.get_yaw_orientation() for t in env.interface.wind_farm.turbines])
            for key, value in (("speed", env.wind_speed), ("direction", env.wind_direction),
                               ("power", env._power), ("energy", env.energy_j)):
                rec[key].append(value)
        record(0)
        for tick in range(1, common.STEPS + 1):
            if policies is None:
                obs, *_ = env.step(wind_seeking_actions(obs, env.dt, 3.0, "local"),
                                   action_mode_override="yaw_rate")
            else:
                obs, *_ = env.step(np.stack([p.act(obs[i:i + 1], state, mask)[0].numpy()[0]
                                             for i, p in enumerate(policies)]))
            record(tick)
        xy = np.array([t.base_location[:2] for t in env.interface.wind_farm.turbines])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, xy=xy, stride=stride, **{k: np.array(v) for k, v in rec.items()})
    finally:
        env.close()


def render(paths, title, output, fps):
    import imageio.v2 as imageio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    data = {k: dict(np.load(p)) for k, p in paths.items()}
    first = next(iter(data.values()))
    times = np.arange(len(first["power"])) * common.DT * int(first["stride"])
    colors = {"policy": "#257de0", "tracker": "#f47230"}
    names = {"policy": "Camden policy", "tracker": "Yaw tracker (3°/s)"}
    vmax = float(np.ceil(first["speed"].max()))
    fig = Figure(figsize=(12.8, 8.0), dpi=120, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3, 2, height_ratios=(3.1, 1, 1), hspace=.5, wspace=.12,
                            left=.06, right=.97, top=.87, bottom=.07)
    fig.text(.06, .955, title, fontsize=15, weight="bold")
    clock = fig.text(.06, .918, "", fontsize=11, color="#444444")
    panels, bar = {}, None
    R = 65.0
    for c, (key, d) in enumerate(data.items()):
        ax = fig.add_subplot(grid[0, c])
        image = ax.imshow(d["field"][0], origin="lower", extent=(X0, X1, Y0, Y1), cmap="Blues_r",
                          vmin=2, vmax=vmax, interpolation="bilinear")
        rotors = [ax.plot([], [], color="#111111", lw=3.2, solid_capstyle="butt")[0] for _ in d["xy"]]
        labels = [ax.text(*(p + [0, 85]), "", ha="center", fontsize=8, color="#111111",
                          bbox=dict(fc="white", ec="none", alpha=.75, pad=1)) for p in d["xy"]]
        arrow = ax.quiver([-125], [410], [1], [0], color="#c22f30", scale=9, width=.009, pivot="mid")
        head = ax.set_title("", fontsize=11, loc="left")
        ax.set(xlabel="East (m)", ylabel="North (m)" if c == 0 else "")
        panels[key] = (image, rotors, labels, arrow, head)
        bar = image
    cax = fig.add_axes([.70, .925, .27, .016])
    fig.colorbar(bar, cax=cax, orientation="horizontal")
    cax.set_title("Hub-height wind speed (m/s)", fontsize=8.5, pad=3)
    cax.tick_params(labelsize=8)
    power = fig.add_subplot(grid[1, :])
    for key, d in data.items():
        power.plot(times, d["power"] / 1e6, color=colors[key], lw=2, label=names[key])
    power.set(ylabel="Farm power (MW)", xlim=(0, times[-1]))
    power.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)
    wind = [fig.add_subplot(grid[2, i]) for i in (0, 1)]
    wind[0].plot(times, first["speed"], color="#444444", lw=1.8)
    wind[0].set(ylabel="Wind speed (m/s)", ylim=(5.5, 10.5), xlim=(0, times[-1]), xlabel="Time (s)")
    wind[1].plot(times, first["direction"], color="#444444", lw=1.8)
    wind[1].set(ylabel="Wind from (°)", ylim=(252, 288), xlim=(0, times[-1]), xlabel="Time (s)")
    cursors = []
    for ax in (power, *wind):
        ax.grid(color="#e5e5e5", lw=.7); ax.spines[["top", "right"]].set_visible(False)
        cursors.append(ax.axvline(0, color="#c22f30", lw=1.2))
    output.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output, format="FFMPEG", fps=fps, codec="libx264", quality=8,
                            macro_block_size=16) as writer:
        for n, t in enumerate(times):
            clock.set_text(f"t = {t:3.0f} s    wind {first['speed'][n]:.1f} m/s from "
                           f"{first['direction'][n]:.1f}°    playback {times[1]*fps:.0f}x")
            for key, (image, rotors, labels, arrow, head) in panels.items():
                d = data[key]
                image.set_data(d["field"][n])
                flow = np.deg2rad(d["direction"][n])
                arrow.set_UVC([-np.sin(flow)], [-np.cos(flow)])
                for i, p in enumerate(d["xy"]):
                    a = np.deg2rad(d["heading"][n, i])
                    span = np.array([np.cos(a), -np.sin(a)]) * R
                    rotors[i].set_data(*np.transpose([p - span, p + span]))
                    offset = (d["direction"][n] - d["heading"][n, i] + 180) % 360 - 180
                    labels[i].set_text(f"T{i+1} {offset:+.0f}°")
                head.set_text(f"{names[key]}: {d['power'][n]/1e6:.2f} MW, "
                              f"{d['energy'][n]/3.6e9:.3f} MWh so far")
            for line in cursors:
                line.set_xdata([t, t])
            canvas.draw()
            writer.append_data(np.asarray(canvas.buffer_rgba())[:, :, :3])
            if n == len(times) // 2:
                fig.savefig(output.with_suffix(".png"))
    return output


def scenario_for(model, seed=0, speed=8.0, direction=270.0):
    if model == "constant":
        return wind_models.constant(speed, direction), f"constant_{speed:g}mps_{direction:g}deg"
    return getattr(wind_models, model)(seed), f"{model}_seed{seed:03d}"


def make_video(model, seed=0, speed=8.0, direction=270.0, stride=1, fps=15, pool=None):
    scenario, name = scenario_for(model, seed, speed, direction)
    folder = common.RESULTS / "videos"
    paths = {c: folder / "fields" / f"{name}_{c}_s{stride}.npz" for c in ("policy", "tracker")}
    missing = [(scenario, c, p, stride) for c, p in paths.items() if not p.is_file()]
    if missing:
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(simulate, *zip(*missing)))
    detail = f"{speed:g} m/s, {direction:g}°" if model == "constant" else f"seed {seed}"
    return render(paths, f"Wake field: {wind_models.LABELS[model]} wind, {detail}",
                  folder / f"wake_{name}.mp4", fps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("constant", *wind_models.DYNAMIC), default="sine")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=8.0)
    p.add_argument("--direction", type=float, default=270.0)
    p.add_argument("--stride", type=int, default=1, help="draw every Nth 4 s simulator step")
    p.add_argument("--fps", type=float, default=15)
    start = time.time()
    print(make_video(**vars(p.parse_args())), f"{time.time()-start:.0f} s")
