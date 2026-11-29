"""Wake context for policy movies; independent of the policy's simulator."""
import copy
import numpy as np
from plots.wind_farm_video import WindFarmVideo, COLORS, FOREGROUND


class WakeVideo(WindFarmVideo):
    """Overlay a separately solved steady FLORIS field and native OP histories.

    FLORIDyn uses target-dependent temporary wind farms. One steady whole-farm
    plane cannot reproduce that transient field. This overlay is explicitly
    labeled and never replaces the simulator's measured local wind.
    """
    def __init__(self, fps=8, *, resolution=(100, 60), wake_every=1,
                 show_ops=True, max_speed=10.5, caption="", dpi=100):
        super().__init__(fps)
        if not np.isfinite(dpi) or dpi <= 0:
            raise ValueError("dpi must be positive")
        self.figure.set_dpi(dpi)
        self.resolution = tuple(int(x) for x in resolution)
        if len(self.resolution) != 2 or min(self.resolution) < 5 or wake_every < 1:
            raise ValueError("Use at least a 5x5 grid and positive wake_every")
        self.wake_every = int(wake_every)
        self.show_ops = show_ops
        self.max_speed = float(max_speed)
        self.caption = caption
        self._model = None
        self._plane = None
        self._frame = 0
        self._wake_time = 0

    def frame(self, env, obs, rates, times, powers):
        super().frame(env, obs, rates, times, powers)
        from floris import FlorisModel, TimeSeries
        farm = self.figure.axes[0]
        turbines = env.interface.wind_farm.turbines
        positions = np.array([t.base_location[:2] for t in turbines])
        diameter = max(t.diameter for t in turbines)
        xbounds = (positions[:,0].min()-3*diameter, positions[:,0].max()+8*diameter)
        ybounds = (positions[:,1].min()-4*diameter, positions[:,1].max()+4*diameter)
        if self._model is None:
            # Copy settings, not the mutable model used by the simulator.
            native = env.interface.off_sim.wake_solver.floris_wake.fmodel
            self._model = FlorisModel(copy.deepcopy(native.core.as_dict()))
        if self._plane is None or self._frame % self.wake_every == 0:
            yaw = np.array([t.turbine_states.get_current_yaw() for t in turbines]).reshape(1,-1)
            yaw = (yaw+180)%360-180
            self._model.set(layout_x=positions[:,0], layout_y=positions[:,1],
                            yaw_angles=np.clip(yaw, -90+1e-6, 90-1e-6),
                            wind_data=TimeSeries(wind_directions=np.array([env.wind_direction]),
                                                 wind_speeds=np.array([env.wind_speed]),
                                                 turbulence_intensities=np.array([.06])))
            self._plane = self._model.calculate_horizontal_plane(
                height=float(turbines[0].get_rotor_pos()[2]),
                x_resolution=self.resolution[0], y_resolution=self.resolution[1],
                x_bounds=xbounds, y_bounds=ybounds).df.copy()
            self._wake_time = float(times[-1])
        table = self._plane.copy()
        table["speed"] = np.hypot(table.u, table.v)
        # Plane coordinates can be rotated relative to world x/y. Pivoting
        # their individual floating-point coordinates creates a sparse grid
        # full of missing cells at oblique wind directions. Triangulate the
        # actual points, as FLORIS's own plane visualization does.
        field = farm.tricontourf(table["x1"].to_numpy(), table["x2"].to_numpy(),
                                 table["speed"].to_numpy(),
                                 levels=np.linspace(0.0, self.max_speed, 41),
                                 cmap="viridis", vmin=0, vmax=self.max_speed,
                                 extend="both", alpha=.82, zorder=-5)
        farm.set_xlabel("")
        for label in farm.texts:
            if label.get_text().startswith("Turbine "):
                label.set_text(label.get_text().split("  |")[0].split("\n")[0])
        farm.set_xlim(*xbounds)
        farm.set_ylim(*ybounds)
        if self.show_ops:
            for i, turbine in enumerate(turbines):
                points = turbine.observation_points.get_world_coord()
                farm.plot(points[:,0], points[:,1], ".-", markersize=2, linewidth=.6,
                          color=COLORS[i % len(COLORS)], alpha=.6, zorder=1)
        color_axis = self.figure.add_axes([.08, .37, .60, .013])
        bar = self.figure.colorbar(field, cax=color_axis, orientation="horizontal")
        bar.set_label(f"Steady FLORIS speed (m/s), background time {self._wake_time:g} s", color=FOREGROUND, fontsize=8)
        bar.ax.tick_params(colors=FOREGROUND, labelsize=7)
        for text in self.figure.texts:
            if "wake field not drawn" in text.get_text():
                text.set_text("Wake background: STEADY FLORIS snapshot; dots: FLORIDyn observation-point histories")
        farm.set_title("Green: observed wind travel  |  colored arrow: rotor front", color=FOREGROUND, fontsize=8)
        if self.caption:
            self.figure.text(.055, .845, self.caption, color="#ffc46b", fontsize=8)
        self._frame += 1
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[:,:,:3].copy()
