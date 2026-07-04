"""UI for the Multi-Compartment Cable Equation (Axon AP Propagation) feature.

This module is intentionally self-contained and separate from the single-
compartment code in ``app.py``. It owns four Toplevel windows, all driven by one
shared :class:`~src.simulation.axon_propagation.AxonPropagationParameters`:

* **Parameters window** -- morphometrics, membrane/conductance settings, the
  injected-current protocol, the stimulus-site selector, the Run button, and the
  playback transport (Play/Pause, single-step, speed).
* **Model window** -- a clean soma -> axon -> soma schematic whose axon and somas
  light up with the local membrane voltage as the simulation plays back, above
  the equivalent electrical circuit of the axon membrane.
* **Voltage vs Time window** -- membrane voltage at the three recording sites
  (presynaptic soma, axon middle, postsynaptic soma) over time, with a moving
  time cursor during playback.
* **Voltage vs Distance window** -- the spatial voltage profile along the whole
  cable at the current instant, so the travelling action potential can be watched
  moving in space.

Pressing Run computes the simulation, opens the three view windows, and animates
all of them together so the action potential can be seen propagating in the
model while the time and distance graphs update in lock-step.

``app.py`` wires this in under the hub's Parameters dropdown; nothing here
touches the single-compartment simulation state.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import numpy as np

from src.simulation.axon_propagation import (
    AxonPropagationModel,
    AxonPropagationParameters,
    SITE_AXON_MIDDLE,
    SITE_LABELS,
    SITE_ORDER,
    SITE_POSTSYNAPTIC,
    SITE_PRESYNAPTIC,
)

# Neutral inks for the static schematic.
INK = "#1a1a1a"
MUTED = "#8a8a8a"

# One colour per recording site, used consistently in both the Voltage vs Time
# and Voltage vs Distance graphs: presynaptic = black, axon middle = red,
# postsynaptic = blue.
SITE_COLORS: dict[str, str] = {
    SITE_PRESYNAPTIC: "#000000",
    SITE_AXON_MIDDLE: "#d62728",
    SITE_POSTSYNAPTIC: "#1f77b4",
}

# Legend labels for the two graphs.
SITE_LEGEND: dict[str, str] = {
    SITE_PRESYNAPTIC: "Presynaptic soma",
    SITE_AXON_MIDDLE: "Axon proper",
    SITE_POSTSYNAPTIC: "Postsynaptic soma",
}

# Voltage colour scale for the animated model (mV): black at rest and below,
# brightening to yellow where the membrane is depolarised, so the neuron reads as
# a black soma -> axon -> soma with a yellow action potential sweeping along it.
V_MIN, V_MAX = -80.0, 45.0
_V_NORM = Normalize(vmin=V_MIN, vmax=V_MAX)
_V_CMAP = LinearSegmentedColormap.from_list("axon_black_yellow", ["#000000", "#ffff00"])

# Playback speed options (label -> frame interval in ms). ~1x is 40 ms/frame.
SPEED_OPTIONS: dict[str, int] = {"0.25x": 160, "0.5x": 80, "1x": 40, "2x": 20}
N_ANIM_FRAMES = 200


# Field specs for the parameter panel: (attribute, label, tooltip).
_MORPHO_FIELDS = [
    ("soma_diameter_um", "Soma diameter (um)", "Diameter of each soma sphere."),
    ("axon_length_um", "Axon length (um)", "Total length of the axon between the two somas."),
    ("axon_diameter_um", "Axon diameter (um)", "Diameter of the axon cylinder."),
    ("axon_compartments", "Axon compartments (#)", "Number of cable segments the axon is split into."),
    ("axial_resistivity_ohm_cm", "Axial resistivity (ohm-cm)", "Cytoplasmic resistivity R_a."),
]
_CHANNEL_FIELDS = [
    ("membrane_capacitance", "C_m (uF/cm^2)", "Membrane capacitance density."),
    ("g_na", "g_Na (mS/cm^2)", "Max sodium conductance density."),
    ("g_k", "g_K (mS/cm^2)", "Max potassium conductance density."),
    ("g_l", "g_L (mS/cm^2)", "Leak conductance density."),
    ("e_na", "E_Na (mV)", "Sodium reversal potential."),
    ("e_k", "E_K (mV)", "Potassium reversal potential."),
    ("e_l", "E_L (mV)", "Leak reversal potential."),
]
_STIM_FIELDS = [
    ("stim_current_nA", "Amplitude (nA)", "Injected current amplitude during the pulse."),
    ("stim_start_ms", "Start (ms)", "When the current pulse turns on."),
    ("stim_end_ms", "End (ms)", "When the current pulse turns off."),
    ("duration_ms", "Sim duration (ms)", "Total simulated time."),
]

# Which fields are integers (everything else parses as float).
_INT_FIELDS = {"axon_compartments"}


class AxonPropagationView:
    """Controller for the multi-compartment windows and their shared playback."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.params = AxonPropagationParameters()
        self.result = None

        # Windows.
        self._param_window: tk.Toplevel | None = None
        self._diagram_window: tk.Toplevel | None = None
        self._graph_window: tk.Toplevel | None = None
        self._dist_window: tk.Toplevel | None = None

        # Parameter-panel widgets.
        self._vars: dict[str, tk.StringVar] = {}
        self._stim_site_var: tk.StringVar | None = None
        self._metrics_var: tk.StringVar | None = None
        self._speed_var: tk.StringVar | None = None
        self._play_button: ttk.Button | None = None
        self._time_var: tk.StringVar | None = None

        # Model (diagram) dynamic artists.
        self._diagram_figure: Figure | None = None
        self._diagram_canvas: FigureCanvasTkAgg | None = None
        self._cartoon_ax = None
        self._axon_lc: LineCollection | None = None
        self._soma_pre = None
        self._soma_post = None
        self._diagram_time_text = None

        # Voltage vs Time artists.
        self._graph_figure: Figure | None = None
        self._graph_canvas: FigureCanvasTkAgg | None = None
        self._graph_ax = None
        self._time_cursor = None

        # Voltage vs Distance artists.
        self._dist_figure: Figure | None = None
        self._dist_canvas: FigureCanvasTkAgg | None = None
        self._dist_ax = None
        self._dist_line = None
        self._dist_site_markers: dict[str, object] = {}
        self._dist_time_text = None

        # Playback state.
        self._frames: np.ndarray | None = None  # time indices to display
        self._frame_i: int = 0
        self._playing: bool = False
        self._play_job: str | None = None

    # ---------------------------------------------------------------- open

    def open(self) -> None:
        """Hitting the Multi-Compartment button opens only the parameters panel."""

        self.open_parameters()

    def any_open(self) -> bool:
        return any(
            w is not None and w.winfo_exists()
            for w in (self._param_window, self._diagram_window,
                      self._graph_window, self._dist_window)
        )

    # =============================================================== model

    def open_diagram(self) -> None:
        if self._diagram_window is not None and self._diagram_window.winfo_exists():
            self._diagram_window.deiconify()
            self._diagram_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Model")
        window.geometry("440x360+40+60")
        window.minsize(300, 240)
        window.protocol("WM_DELETE_WINDOW", self._on_diagram_close)
        self._diagram_window = window

        figure = Figure(figsize=(4.4, 3.6), dpi=100)
        figure.patch.set_facecolor("white")
        self._diagram_figure = figure
        self._cartoon_ax = figure.add_axes([0.06, 0.56, 0.88, 0.38])
        circuit_ax = figure.add_axes([0.06, 0.06, 0.88, 0.40])
        self._build_cartoon(self._cartoon_ax)
        self._draw_circuit(circuit_ax)

        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._diagram_canvas = canvas
        # Show the current frame (or rest) immediately.
        self._render_frame(redraw=("diagram",))
        canvas.draw()

    def _build_cartoon(self, ax) -> None:
        """Build the soma -> axon -> soma schematic with voltage-drivable artists."""

        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(1.0, 3.4)
        ax.set_aspect("equal")
        ax.axis("off")

        soma_r = 0.5
        y = 2.2
        pre_x, post_x = 1.4, 8.6
        self._soma_r = soma_r
        self._soma_y = y
        self._pre_x, self._post_x = pre_x, post_x

        # Axon drawn as a fine multi-segment LineCollection so each piece can be
        # tinted by its local membrane voltage during playback.
        x_start, x_end = pre_x + soma_r, post_x - soma_r
        self._axon_x = np.linspace(x_start, x_end, 64)
        points = np.column_stack([self._axon_x, np.full_like(self._axon_x, y)])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segments, cmap=_V_CMAP, norm=_V_NORM, linewidths=4.0,
                            capstyle="round", zorder=1)
        lc.set_array(np.full(len(segments), V_MIN))  # rest until a run happens
        ax.add_collection(lc)
        self._axon_lc = lc

        # Somas: open circles whose fill tracks the soma voltage.
        self._soma_pre = mpatches.Circle((pre_x, y), soma_r, facecolor=_V_CMAP(_V_NORM(V_MIN)),
                                         edgecolor=INK, lw=1.6, zorder=3)
        self._soma_post = mpatches.Circle((post_x, y), soma_r, facecolor=_V_CMAP(_V_NORM(V_MIN)),
                                          edgecolor=INK, lw=1.6, zorder=3)
        ax.add_patch(self._soma_pre)
        ax.add_patch(self._soma_post)

        ax.text(pre_x, y - soma_r - 0.28, "Presynaptic soma", ha="center", va="top",
                fontsize=9, color=INK)
        ax.text((pre_x + post_x) / 2, y + 0.24, "Axon", ha="center", va="bottom",
                fontsize=9, color=INK)
        ax.text(post_x, y - soma_r - 0.28, "Postsynaptic soma", ha="center", va="top",
                fontsize=9, color=INK)
        self._diagram_time_text = ax.text(
            0.5, 3.25, "", ha="center", va="top", fontsize=9, color=MUTED
        )

    def _update_diagram_artists(self, v_row: np.ndarray, t_ms: float) -> None:
        """Tint the axon and somas from one time slice of the voltage field."""

        if self._axon_lc is None or self.result is None:
            return
        # Map the axon compartments (excluding the two soma end caps) onto the
        # cartoon axon x-axis, then interpolate to the LineCollection midpoints.
        arc = self.result.arc_length_um
        axon_v = v_row[1:-1]
        axon_arc = arc[1:-1]
        if axon_arc[-1] > axon_arc[0]:
            frac = (axon_arc - axon_arc[0]) / (axon_arc[-1] - axon_arc[0])
        else:
            frac = np.linspace(0, 1, len(axon_arc))
        seg_frac = (0.5 * (self._axon_x[:-1] + self._axon_x[1:]) - self._axon_x[0]) / (
            self._axon_x[-1] - self._axon_x[0]
        )
        seg_v = np.interp(seg_frac, frac, axon_v)
        self._axon_lc.set_array(seg_v)
        self._soma_pre.set_facecolor(_V_CMAP(_V_NORM(v_row[0])))
        self._soma_post.set_facecolor(_V_CMAP(_V_NORM(v_row[-1])))
        if self._diagram_time_text is not None:
            self._diagram_time_text.set_text(f"t = {t_ms:5.2f} ms")

    def _draw_circuit(self, ax) -> None:
        """Discretised-cable equivalent circuit of the axon membrane (monochrome)."""

        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.2)
        ax.axis("off")

        n_units = 4
        x0, x1 = 0.9, 9.1
        xs = np.linspace(x0, x1, n_units)
        top_y, bot_y = 3.5, 0.55
        branch_top, branch_mid = 2.8, 1.9

        ax.plot([x0 - 0.35, xs[0]], [top_y, top_y], color=INK, lw=1.3, zorder=1)
        for i in range(n_units - 1):
            self._resistor(ax, xs[i], xs[i + 1], top_y, label="R_a")
        ax.plot([xs[-1], x1 + 0.35], [top_y, top_y], color=INK, lw=1.3, zorder=1)
        ax.plot([x0 - 0.35, x1 + 0.35], [bot_y, bot_y], color=INK, lw=1.3, zorder=1)

        for x in xs:
            ax.plot([x, x], [top_y, branch_top], color=INK, lw=1.1)
            cap_x, g_x = x - 0.42, x + 0.42
            ax.plot([cap_x, g_x], [branch_top, branch_top], color=INK, lw=1.1)
            ax.plot([cap_x, cap_x], [branch_top, branch_mid + 0.14], color=INK, lw=1.1)
            ax.plot([g_x, g_x], [branch_top, branch_mid + 0.22], color=INK, lw=1.1)
            self._capacitor(ax, cap_x, branch_mid)
            self._battery(ax, g_x, branch_mid)
            ax.plot([cap_x, cap_x], [branch_mid - 0.14, bot_y], color=INK, lw=1.1)
            ax.plot([g_x, g_x], [branch_mid - 0.30, bot_y], color=INK, lw=1.1)

        ax.text(x0 - 0.35, top_y + 0.22, "intracellular", fontsize=8, color=MUTED, va="bottom")
        ax.text(x0 - 0.35, bot_y - 0.22, "extracellular", fontsize=8, color=MUTED, va="top")
        ax.text(xs[0] - 0.62, branch_mid, "C_m", fontsize=8, color=MUTED, ha="right", va="center")
        ax.text(xs[0] + 0.62, branch_mid, "g, E", fontsize=8, color=MUTED, ha="left", va="center")

    @staticmethod
    def _resistor(ax, xa, xb, cy, label="") -> None:
        body = 0.62
        cx = (xa + xb) / 2
        left, right = cx - body / 2, cx + body / 2
        ax.plot([xa, left], [cy, cy], color=INK, lw=1.3)
        ax.plot([right, xb], [cy, cy], color=INK, lw=1.3)
        teeth = 6
        step = body / teeth
        pts_x, pts_y = [left], [cy]
        for k in range(teeth):
            pts_x.append(left + step * (k + 0.5))
            pts_y.append(cy + (0.13 if k % 2 == 0 else -0.13))
        pts_x.append(right)
        pts_y.append(cy)
        ax.plot(pts_x, pts_y, color=INK, lw=1.3)
        if label:
            ax.text(cx, cy + 0.26, label, fontsize=7.5, ha="center", color=MUTED)

    @staticmethod
    def _capacitor(ax, cx, cy) -> None:
        gap, plate = 0.11, 0.34
        ax.plot([cx - plate / 2, cx + plate / 2], [cy + gap, cy + gap], color=INK, lw=1.6)
        ax.plot([cx - plate / 2, cx + plate / 2], [cy - gap, cy - gap], color=INK, lw=1.6)

    @staticmethod
    def _battery(ax, cx, cy) -> None:
        ax.plot([cx - 0.20, cx + 0.20], [cy + 0.10, cy + 0.10], color=INK, lw=1.9)
        ax.plot([cx - 0.11, cx + 0.11], [cy - 0.06, cy - 0.06], color=INK, lw=1.2)

    def _on_diagram_close(self) -> None:
        if self._diagram_window is not None:
            self._diagram_window.destroy()
        self._diagram_window = None
        self._diagram_figure = self._diagram_canvas = None
        self._cartoon_ax = self._axon_lc = None
        self._soma_pre = self._soma_post = self._diagram_time_text = None

    # ========================================================== parameters

    def open_parameters(self) -> None:
        if self._param_window is not None and self._param_window.winfo_exists():
            self._param_window.deiconify()
            self._param_window.lift()
            self._param_window.focus_force()
            return

        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Parameters")
        window.minsize(320, 520)
        window.protocol("WM_DELETE_WINDOW", self._on_param_close)
        self._param_window = window

        outer = ttk.Frame(window, padding=(10, 10, 10, 10))
        outer.pack(fill="both", expand=True)
        self._vars = {}

        site_frame = ttk.LabelFrame(outer, text="Stimulus site", padding=(8, 6))
        site_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(site_frame, text="Inject current at:").grid(row=0, column=0, sticky="w")
        self._stim_site_var = tk.StringVar(value=SITE_LABELS[self.params.stim_site])
        combo = ttk.Combobox(
            site_frame, textvariable=self._stim_site_var,
            values=[SITE_LABELS[s] for s in SITE_ORDER], state="readonly", width=20,
        )
        combo.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        site_frame.columnconfigure(1, weight=1)
        ttk.Label(
            site_frame, text="Voltage is always recorded at all three sites.",
            font=("Segoe UI", 8), foreground="#666666",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self._build_field_section(outer, "Injected current", _STIM_FIELDS)
        self._build_field_section(outer, "Morphometrics", _MORPHO_FIELDS)
        self._build_field_section(outer, "Membrane & conductances", _CHANNEL_FIELDS)

        run_btn = ttk.Button(outer, text="Run simulation", command=self.run)
        run_btn.pack(fill="x", pady=(2, 6))

        # Playback transport.
        play_frame = ttk.LabelFrame(outer, text="Playback", padding=(8, 6))
        play_frame.pack(fill="x", pady=(0, 8))
        controls = ttk.Frame(play_frame)
        controls.pack(fill="x")
        ttk.Button(controls, text="|<", width=3, command=self._anim_reset).pack(side="left")
        ttk.Button(controls, text="<", width=3, command=lambda: self._anim_step(-1)).pack(side="left", padx=(3, 0))
        self._play_button = ttk.Button(controls, text="Play", width=7, command=self._anim_toggle)
        self._play_button.pack(side="left", padx=3)
        ttk.Button(controls, text=">", width=3, command=lambda: self._anim_step(1)).pack(side="left")
        ttk.Label(controls, text="Speed:").pack(side="left", padx=(10, 3))
        self._speed_var = tk.StringVar(value="1x")
        ttk.Combobox(controls, textvariable=self._speed_var,
                     values=list(SPEED_OPTIONS), state="readonly", width=5).pack(side="left")
        self._time_var = tk.StringVar(value="t = -- ms")
        ttk.Label(play_frame, textvariable=self._time_var, font=("Consolas", 9)).pack(anchor="w", pady=(4, 0))

        views = ttk.Frame(outer)
        views.pack(fill="x", pady=(0, 6))
        for i in range(3):
            views.columnconfigure(i, weight=1)
        ttk.Button(views, text="Model", command=self.open_diagram).grid(row=0, column=0, sticky="ew", padx=(0, 2))
        ttk.Button(views, text="V vs Time", command=self.open_graph).grid(row=0, column=1, sticky="ew", padx=2)
        ttk.Button(views, text="V vs Distance", command=self.open_distance_graph).grid(row=0, column=2, sticky="ew", padx=(2, 0))

        self._metrics_var = tk.StringVar(value="Run to see propagation delays.")
        ttk.Label(outer, textvariable=self._metrics_var, font=("Consolas", 9),
                  justify="left", foreground="#333333").pack(fill="x", pady=(0, 4))

        self._hydrate_fields()

    def _build_field_section(self, parent, title, fields) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=(8, 6))
        frame.pack(fill="x", pady=(0, 8))
        frame.columnconfigure(1, weight=1)
        for row, (attr, label, _tip) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=1)
            var = tk.StringVar()
            ttk.Entry(frame, textvariable=var, width=12, justify="right").grid(
                row=row, column=1, sticky="e", pady=1)
            self._vars[attr] = var

    def _hydrate_fields(self) -> None:
        for attr, var in self._vars.items():
            value = getattr(self.params, attr)
            var.set(str(int(value)) if attr in _INT_FIELDS else f"{value:g}")
        if self._stim_site_var is not None:
            self._stim_site_var.set(SITE_LABELS[self.params.stim_site])

    def _collect_params(self) -> AxonPropagationParameters | None:
        new = AxonPropagationParameters()
        try:
            for attr, var in self._vars.items():
                raw = var.get().strip()
                setattr(new, attr, int(float(raw)) if attr in _INT_FIELDS else float(raw))
            if self._stim_site_var is not None:
                label = self._stim_site_var.get()
                for key, text in SITE_LABELS.items():
                    if text == label:
                        new.stim_site = key
                        break
        except ValueError:
            messagebox.showerror("Invalid input", "Please enter valid numbers in every field.",
                                 parent=self._param_window)
            return None
        if new.axon_compartments < 1:
            messagebox.showerror("Invalid input", "Axon compartments must be at least 1.",
                                 parent=self._param_window)
            return None
        if new.stim_end_ms <= new.stim_start_ms:
            messagebox.showerror("Invalid input", "Stimulus end must be after its start.",
                                 parent=self._param_window)
            return None
        return new

    def _on_param_close(self) -> None:
        self._stop_playback()
        if self._param_window is not None:
            self._param_window.destroy()
        self._param_window = None
        self._vars = {}
        self._stim_site_var = self._metrics_var = None
        self._speed_var = self._play_button = self._time_var = None

    # ================================================================= run

    def run(self) -> None:
        new = self._collect_params()
        if new is None:
            return
        self.params = new
        try:
            result = AxonPropagationModel(self.params).simulate()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Simulation error", str(exc), parent=self._param_window)
            return
        if not np.all(np.isfinite(result.voltage_mV)):
            messagebox.showwarning(
                "Unstable simulation",
                "The simulation became numerically unstable (non-finite values). "
                "Try fewer axon compartments, a shorter axon, or a thicker axon.",
                parent=self._param_window,
            )
            return

        self.result = result
        self._frames = np.linspace(0, len(result.time_ms) - 1, N_ANIM_FRAMES).astype(int)
        self._frame_i = 0
        self._update_metrics(result)

        # Open all three views so the propagation can be watched everywhere at
        # once, then draw their static content and start playback.
        self.open_graph()
        self.open_distance_graph()
        self.open_diagram()
        self._draw_time_graph()
        self._draw_distance_graph()
        self._anim_reset()
        self._anim_play()

    # ============================================== voltage vs time window

    def open_graph(self) -> None:
        if self._graph_window is not None and self._graph_window.winfo_exists():
            self._graph_window.deiconify()
            self._graph_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Voltage vs Time")
        window.geometry("480x320+500+60")
        window.minsize(320, 220)
        window.protocol("WM_DELETE_WINDOW", self._on_graph_close)
        self._graph_window = window

        figure = Figure(figsize=(4.8, 3.2), dpi=100)
        figure.patch.set_facecolor("white")
        self._graph_figure = figure
        self._graph_ax = figure.add_subplot(111)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._graph_canvas = canvas
        if self.result is not None:
            self._draw_time_graph()
        else:
            canvas.draw()

    def _draw_time_graph(self) -> None:
        if self._graph_ax is None or self.result is None:
            return
        result = self.result
        ax = self._graph_ax
        ax.clear()
        for site in SITE_ORDER:
            ax.plot(result.time_ms, result.site_trace(site),
                    color=SITE_COLORS[site], lw=1.5, label=SITE_LEGEND[site])
        ax.set_title("Voltage vs Time", fontsize=12, color=INK)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Membrane voltage (mV)")
        ax.set_xlim(float(result.time_ms[0]), float(result.time_ms[-1]))
        ax.grid(True, color="#ececec", lw=0.8)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        self._time_cursor = ax.axvline(result.time_ms[0], color=MUTED, lw=1.0, ls="--")
        self._graph_figure.tight_layout()
        if self._graph_canvas is not None:
            self._graph_canvas.draw()

    def _on_graph_close(self) -> None:
        if self._graph_window is not None:
            self._graph_window.destroy()
        self._graph_window = self._graph_figure = self._graph_canvas = None
        self._graph_ax = self._time_cursor = None

    # ========================================== voltage vs distance window

    def open_distance_graph(self) -> None:
        if self._dist_window is not None and self._dist_window.winfo_exists():
            self._dist_window.deiconify()
            self._dist_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Voltage vs Distance")
        window.geometry("480x320+500+440")
        window.minsize(320, 220)
        window.protocol("WM_DELETE_WINDOW", self._on_dist_close)
        self._dist_window = window

        figure = Figure(figsize=(4.8, 3.2), dpi=100)
        figure.patch.set_facecolor("white")
        self._dist_figure = figure
        self._dist_ax = figure.add_subplot(111)
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._dist_canvas = canvas
        if self.result is not None:
            self._draw_distance_graph()
        else:
            canvas.draw()

    def _draw_distance_graph(self) -> None:
        if self._dist_ax is None or self.result is None:
            return
        result = self.result
        ax = self._dist_ax
        ax.clear()
        x = result.arc_length_um
        v0 = result.voltage_mV[0]
        (self._dist_line,) = ax.plot(x, v0, color="#333333", lw=1.6, zorder=2)

        # Mark the three recording sites in black / red / blue so the spatial
        # profile links back to the Voltage vs Time traces.
        # Mark the three recording sites in black / red / blue so the spatial
        # profile links back to the Voltage vs Time traces.
        self._dist_site_markers = {}
        for site in SITE_ORDER:
            idx = result.site_index[site]
            ax.axvline(x[idx], color=SITE_COLORS[site], lw=1.0, ls=":", alpha=0.6, zorder=1)
            (marker,) = ax.plot([x[idx]], [v0[idx]], "o", color=SITE_COLORS[site],
                                ms=7, markeredgecolor="white", markeredgewidth=1.0,
                                zorder=3, label=SITE_LEGEND[site])
            self._dist_site_markers[site] = marker

        ax.set_title("Voltage vs Distance", fontsize=12, color=INK)
        ax.set_xlabel("Distance along axon (um)")
        ax.set_ylabel("Membrane voltage (mV)")
        # Pad the x-range slightly so the presynaptic (x=0) and postsynaptic
        # (x=max) soma markers sit fully inside the axes instead of half-clipped
        # at the edges.
        x_pad = max(1.0, 0.03 * (float(x[-1]) - float(x[0])))
        ax.set_xlim(float(x[0]) - x_pad, float(x[-1]) + x_pad)
        ax.set_ylim(V_MIN, V_MAX)
        ax.grid(True, color="#ececec", lw=0.8)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        self._dist_time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes,
                                       fontsize=9, color=MUTED, va="top")
        self._dist_figure.tight_layout()
        if self._dist_canvas is not None:
            self._dist_canvas.draw()

    def _on_dist_close(self) -> None:
        if self._dist_window is not None:
            self._dist_window.destroy()
        self._dist_window = self._dist_figure = self._dist_canvas = None
        self._dist_ax = self._dist_line = self._dist_time_text = None
        self._dist_site_markers = {}

    # ============================================================ playback

    def _anim_toggle(self) -> None:
        if self.result is None:
            return
        if self._playing:
            self._anim_pause()
        else:
            self._anim_play()

    def _anim_play(self) -> None:
        if self.result is None or self._frames is None:
            return
        if self._frame_i >= len(self._frames) - 1:
            self._frame_i = 0  # replay from the start
        self._playing = True
        if self._play_button is not None:
            self._play_button.config(text="Pause")
        self._schedule_tick()

    def _anim_pause(self) -> None:
        self._playing = False
        if self._play_button is not None and str(self._play_button) and self._play_button.winfo_exists():
            self._play_button.config(text="Play")
        self._cancel_tick()

    def _stop_playback(self) -> None:
        self._playing = False
        self._cancel_tick()

    def _anim_reset(self) -> None:
        self._anim_pause()
        self._frame_i = 0
        self._render_frame()

    def _anim_step(self, delta: int) -> None:
        if self.result is None or self._frames is None:
            return
        self._anim_pause()
        self._frame_i = int(np.clip(self._frame_i + delta, 0, len(self._frames) - 1))
        self._render_frame()

    def _schedule_tick(self) -> None:
        self._cancel_tick()
        interval = SPEED_OPTIONS.get(self._speed_var.get() if self._speed_var else "1x", 40)
        self._play_job = self.root.after(interval, self._on_tick)

    def _on_tick(self) -> None:
        if not self._playing or self._frames is None:
            return
        self._render_frame()
        if self._frame_i >= len(self._frames) - 1:
            self._anim_pause()  # stop at the end; press Play to replay
            return
        self._frame_i += 1
        self._schedule_tick()

    def _cancel_tick(self) -> None:
        if self._play_job is not None:
            try:
                self.root.after_cancel(self._play_job)
            except Exception:  # noqa: BLE001
                pass
            self._play_job = None

    def _render_frame(self, redraw: tuple[str, ...] | None = None) -> None:
        """Push the current frame to every open view.

        ``redraw`` restricts which canvases are redrawn (used when a view first
        opens); by default all open views are redrawn.
        """

        if self.result is None or self._frames is None:
            return
        t_index = int(self._frames[self._frame_i])
        v_row = self.result.voltage_mV[t_index]
        t_ms = float(self.result.time_ms[t_index])
        want = redraw or ("diagram", "time", "distance")

        if self._time_var is not None:
            self._time_var.set(f"t = {t_ms:6.2f} ms")

        if "diagram" in want and self._diagram_canvas is not None:
            self._update_diagram_artists(v_row, t_ms)
            self._diagram_canvas.draw_idle()
        if "time" in want and self._time_cursor is not None and self._graph_canvas is not None:
            self._time_cursor.set_xdata([t_ms, t_ms])
            self._graph_canvas.draw_idle()
        if "distance" in want and self._dist_line is not None and self._dist_canvas is not None:
            self._dist_line.set_ydata(v_row)
            for site, marker in self._dist_site_markers.items():
                idx = self.result.site_index[site]
                marker.set_data([self.result.arc_length_um[idx]], [v_row[idx]])
            if self._dist_time_text is not None:
                self._dist_time_text.set_text(f"t = {t_ms:.2f} ms")
            self._dist_canvas.draw_idle()

    # ============================================================= metrics

    def _update_metrics(self, result) -> None:
        if self._metrics_var is None:
            return
        lines = [f"dt = {result.dt_ms*1000:.2f} us   ({result.n_compartments} compartments)"]
        t_pre = self._peak_time(result, SITE_PRESYNAPTIC)
        for site in SITE_ORDER:
            trace = result.site_trace(site)
            peak = float(np.max(trace))
            t_peak = self._peak_time(result, site)
            fired = "spike" if peak > 0 else "no spike"
            delay = "" if t_pre is None or t_peak is None else f"  +{t_peak - t_pre:5.2f} ms"
            lines.append(f"{SITE_LEGEND[site]:18s} {peak:6.1f} mV  {fired}{delay}")
        t_post = self._peak_time(result, SITE_POSTSYNAPTIC)
        if t_pre is not None and t_post is not None and t_post > t_pre:
            distance_um = float(result.arc_length_um[result.site_index[SITE_POSTSYNAPTIC]])
            velocity = (distance_um * 1e-6) / ((t_post - t_pre) * 1e-3)
            lines.append(f"conduction velocity ~ {velocity:.2f} m/s")
        self._metrics_var.set("\n".join(lines))

    @staticmethod
    def _peak_time(result, site) -> float | None:
        trace = result.site_trace(site)
        if float(np.max(trace)) <= 0:
            return None
        return float(result.time_ms[int(np.argmax(trace))])
