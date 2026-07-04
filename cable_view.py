"""UI for the Multi-Compartment Cable Equation (Axon AP Propagation) feature.

This module is intentionally self-contained and separate from the single-
compartment code in ``app.py``. It owns three Toplevel windows, all driven by one
shared :class:`~src.simulation.axon_propagation.AxonPropagationParameters`:

* **Diagram window** -- a "for understanding" screen. Top: a cartoon of the
  presynaptic soma -> axon -> postsynaptic soma, with the three recording sites
  marked. Bottom: the equivalent electrical circuit of the axon membrane (the
  discretised cable: per-compartment RC membrane units joined by axial
  resistors).
* **Parameters window** -- morphometrics, membrane/conductance settings, the
  injected-current protocol, and the stimulus-site selector, plus a Run button.
* **Graph window** -- membrane voltage at the three sites over time, with an
  optional space-time (position vs time) view of the whole cable.

``app.py`` wires this in under the hub's Parameters dropdown; nothing here
touches the single-compartment simulation state.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import numpy as np

from src.simulation.axon_propagation import (
    AxonPropagationModel,
    AxonPropagationParameters,
    SITE_LABELS,
    SITE_ORDER,
    SITE_POSTSYNAPTIC,
    SITE_PRESYNAPTIC,
)

# Colour per recording site, reused across the cartoon, circuit and graph so the
# three sites are visually linked everywhere.
SITE_COLORS: dict[str, str] = {
    "presynaptic": "#1f77b4",
    "axon_middle": "#2ca02c",
    "postsynaptic": "#d62728",
}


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
    """Controller for the three multi-compartment windows."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.params = AxonPropagationParameters()
        self.result = None

        self._diagram_window: tk.Toplevel | None = None
        self._param_window: tk.Toplevel | None = None
        self._graph_window: tk.Toplevel | None = None

        # Live parameter entry variables (rebuilt when the panel opens).
        self._vars: dict[str, tk.StringVar] = {}
        self._stim_site_var: tk.StringVar | None = None
        self._metrics_var: tk.StringVar | None = None
        self._graph_canvas: FigureCanvasTkAgg | None = None
        self._graph_figure: Figure | None = None

    # ---------------------------------------------------------------- open

    def open(self) -> None:
        """Open (or raise) both the understanding diagram and the parameters."""

        self.open_diagram()
        self.open_parameters()

    def any_open(self) -> bool:
        return any(
            w is not None and w.winfo_exists()
            for w in (self._diagram_window, self._param_window, self._graph_window)
        )

    # ------------------------------------------------------ diagram window

    def open_diagram(self) -> None:
        if self._diagram_window is not None and self._diagram_window.winfo_exists():
            self._diagram_window.deiconify()
            self._diagram_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Model")
        window.geometry("640x520")
        window.minsize(420, 360)
        self._diagram_window = window

        figure = Figure(figsize=(6.2, 5.0), dpi=100)
        cartoon_ax = figure.add_axes([0.04, 0.56, 0.92, 0.40])
        circuit_ax = figure.add_axes([0.04, 0.06, 0.92, 0.40])
        self._draw_cartoon(cartoon_ax)
        self._draw_circuit(circuit_ax)
        figure.text(
            0.5,
            0.505,
            "Equivalent circuit of the axon membrane (discretised cable)",
            ha="center",
            va="center",
            fontsize=9,
            style="italic",
            color="#444444",
        )

        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        canvas.draw()
        self._diagram_figure = figure  # keep a reference

    def _draw_cartoon(self, ax) -> None:
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")
        ax.set_title("Presynaptic soma  ->  axon  ->  postsynaptic soma", fontsize=10)

        soma_r = 0.7
        pre = (1.4, 2.0)
        post = (8.6, 2.0)
        mid = (5.0, 2.0)

        # Axon as a thick line connecting the two somas.
        ax.plot([pre[0], post[0]], [pre[1], post[1]], color="#333333", lw=6, solid_capstyle="round", zorder=1)

        # Somas as open circles.
        for centre, site in ((pre, SITE_PRESYNAPTIC), (post, SITE_POSTSYNAPTIC)):
            ax.add_patch(
                mpatches.Circle(centre, soma_r, facecolor="white",
                                edgecolor=SITE_COLORS[site], lw=2.5, zorder=3)
            )

        # Recording-site markers.
        for centre, site in ((pre, "presynaptic"), (mid, "axon_middle"), (post, "postsynaptic")):
            ax.plot(centre[0], centre[1], "o", color=SITE_COLORS[site], ms=9, zorder=4)

        ax.annotate("axon", xy=(5.0, 2.0), xytext=(5.0, 1.05), ha="center", fontsize=9, color="#333333")
        ax.text(pre[0], pre[1] - 1.1, "presynaptic", ha="center", fontsize=8, color=SITE_COLORS["presynaptic"])
        ax.text(mid[0], mid[1] + 0.55, "axon middle", ha="center", fontsize=8, color=SITE_COLORS["axon_middle"])
        ax.text(post[0], post[1] - 1.1, "postsynaptic", ha="center", fontsize=8, color=SITE_COLORS["postsynaptic"])

        # Propagation arrow.
        ax.annotate(
            "", xy=(6.6, 3.2), xytext=(3.4, 3.2),
            arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.6),
        )
        ax.text(5.0, 3.45, "action potential", ha="center", fontsize=8, color="#888888")

    def _draw_circuit(self, ax) -> None:
        """Draw the discretised-cable equivalent circuit of the axon membrane."""

        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")

        n_units = 4
        x0, x1 = 0.6, 9.4
        xs = np.linspace(x0, x1, n_units)
        top_y = 3.4          # intracellular rail
        bot_y = 0.5          # extracellular rail
        branch_top = 2.7
        branch_bot = 1.3

        # Intracellular top rail with axial resistors R_a between the nodes.
        ax.plot([x0 - 0.3, x1 + 0.3], [top_y, top_y], color="#333333", lw=1.5, zorder=1)
        for i in range(n_units - 1):
            xa, xb = xs[i], xs[i + 1]
            self._resistor(ax, (xa + xb) / 2, top_y, width=0.7, label="R_a")
        # Extracellular bottom rail (ground).
        ax.plot([x0 - 0.3, x1 + 0.3], [bot_y, bot_y], color="#333333", lw=1.5, zorder=1)

        for x in xs:
            # Node lead down from the top rail.
            ax.plot([x, x], [top_y, branch_top], color="#333333", lw=1.2)
            # Membrane branch: a capacitor (C_m) and the ionic conductance/battery
            # (g + E) in parallel, from branch_top down to the extracellular rail.
            cap_x = x - 0.45
            g_x = x + 0.45
            ax.plot([x, cap_x], [branch_top, branch_top], color="#333333", lw=1.2)
            ax.plot([x, g_x], [branch_top, branch_top], color="#333333", lw=1.2)
            self._capacitor(ax, cap_x, (branch_top + branch_bot) / 2)
            self._battery(ax, g_x, (branch_top + branch_bot) / 2)
            ax.plot([cap_x, cap_x], [branch_bot - 0.15, bot_y], color="#333333", lw=1.2)
            ax.plot([g_x, g_x], [branch_bot - 0.35, bot_y], color="#333333", lw=1.2)

        ax.text(xs[0], top_y + 0.25, "intracellular", fontsize=7.5, color="#666666")
        ax.text(xs[0], bot_y - 0.32, "extracellular", fontsize=7.5, color="#666666")
        ax.text(xs[0] - 0.35, (branch_top + branch_bot) / 2, "C_m", fontsize=7.5,
                color="#1f77b4", ha="right", va="center")
        ax.text(xs[0] + 0.9, (branch_top + branch_bot) / 2, "g, E", fontsize=7.5,
                color="#d62728", ha="left", va="center")

    @staticmethod
    def _resistor(ax, cx, cy, width=0.7, label="") -> None:
        n = 6
        xs = np.linspace(cx - width / 2, cx + width / 2, n + 1)
        ys = [cy + (0.12 if k % 2 else -0.12) for k in range(n)] + [cy]
        # zig-zag: connect leads then teeth
        ax.plot([cx - width / 2 - 0.25, cx - width / 2], [cy, cy], color="#333333", lw=1.2)
        pts_x = [cx - width / 2]
        pts_y = [cy]
        for k in range(n):
            pts_x.append(xs[k + 1])
            pts_y.append(cy + (0.14 if k % 2 == 0 else -0.14))
        pts_x.append(cx + width / 2 + 0.25)
        pts_y.append(cy)
        ax.plot(pts_x, pts_y, color="#333333", lw=1.2)
        if label:
            ax.text(cx, cy + 0.28, label, fontsize=7, ha="center", color="#666666")

    @staticmethod
    def _capacitor(ax, cx, cy) -> None:
        gap = 0.12
        plate = 0.32
        ax.plot([cx - plate / 2, cx + plate / 2], [cy + gap, cy + gap], color="#1f77b4", lw=2)
        ax.plot([cx - plate / 2, cx + plate / 2], [cy - gap, cy - gap], color="#1f77b4", lw=2)
        ax.plot([cx, cx], [cy + gap, cy + 0.45], color="#333333", lw=1.2)
        ax.plot([cx, cx], [cy - gap, cy - 0.45], color="#333333", lw=1.2)

    @staticmethod
    def _battery(ax, cx, cy) -> None:
        # Battery (long/short bars) in series with a small resistor, schematic.
        ax.plot([cx, cx], [cy + 0.45, cy + 0.12], color="#333333", lw=1.2)
        ax.plot([cx - 0.22, cx + 0.22], [cy + 0.12, cy + 0.12], color="#d62728", lw=2.4)  # long plate (+)
        ax.plot([cx - 0.12, cx + 0.12], [cy - 0.02, cy - 0.02], color="#d62728", lw=1.4)  # short plate (-)
        ax.plot([cx, cx], [cy - 0.02, cy - 0.45], color="#333333", lw=1.2)

    # --------------------------------------------------- parameters window

    def open_parameters(self) -> None:
        if self._param_window is not None and self._param_window.winfo_exists():
            self._param_window.deiconify()
            self._param_window.lift()
            self._param_window.focus_force()
            return

        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Parameters")
        window.minsize(320, 480)
        window.protocol("WM_DELETE_WINDOW", self._on_param_close)
        self._param_window = window

        outer = ttk.Frame(window, padding=(10, 10, 10, 10))
        outer.pack(fill="both", expand=True)

        self._vars = {}

        # Stimulus site selector.
        site_frame = ttk.LabelFrame(outer, text="Stimulus site", padding=(8, 6))
        site_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(site_frame, text="Inject current at:").grid(row=0, column=0, sticky="w")
        self._stim_site_var = tk.StringVar(value=SITE_LABELS[self.params.stim_site])
        combo = ttk.Combobox(
            site_frame,
            textvariable=self._stim_site_var,
            values=[SITE_LABELS[s] for s in SITE_ORDER],
            state="readonly",
            width=20,
        )
        combo.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        site_frame.columnconfigure(1, weight=1)
        ttk.Label(
            site_frame,
            text="Voltage is always recorded at all three sites.",
            font=("Segoe UI", 8),
            foreground="#666666",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self._build_field_section(outer, "Injected current", _STIM_FIELDS)
        self._build_field_section(outer, "Morphometrics", _MORPHO_FIELDS)
        self._build_field_section(outer, "Membrane & conductances", _CHANNEL_FIELDS)

        run_btn = ttk.Button(outer, text="Run propagation", command=self.run)
        run_btn.pack(fill="x", pady=(4, 6))

        self._metrics_var = tk.StringVar(value="Run to see propagation delays.")
        ttk.Label(
            outer,
            textvariable=self._metrics_var,
            font=("Consolas", 9),
            justify="left",
            foreground="#333333",
        ).pack(fill="x", pady=(0, 4))

        self._hydrate_fields()

    def _build_field_section(self, parent, title, fields) -> None:
        frame = ttk.LabelFrame(parent, text=title, padding=(8, 6))
        frame.pack(fill="x", pady=(0, 8))
        frame.columnconfigure(1, weight=1)
        for row, (attr, label, _tip) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=1)
            var = tk.StringVar()
            entry = ttk.Entry(frame, textvariable=var, width=12, justify="right")
            entry.grid(row=row, column=1, sticky="e", pady=1)
            self._vars[attr] = var

    def _hydrate_fields(self) -> None:
        for attr, var in self._vars.items():
            value = getattr(self.params, attr)
            if attr in _INT_FIELDS:
                var.set(str(int(value)))
            else:
                var.set(f"{value:g}")
        if self._stim_site_var is not None:
            self._stim_site_var.set(SITE_LABELS[self.params.stim_site])

    def _collect_params(self) -> AxonPropagationParameters | None:
        """Read the entry fields into a fresh parameter object, or None on error."""

        new = AxonPropagationParameters()
        try:
            for attr, var in self._vars.items():
                raw = var.get().strip()
                if attr in _INT_FIELDS:
                    setattr(new, attr, int(float(raw)))
                else:
                    setattr(new, attr, float(raw))
            # Map the site label back to its key.
            if self._stim_site_var is not None:
                label = self._stim_site_var.get()
                for key, text in SITE_LABELS.items():
                    if text == label:
                        new.stim_site = key
                        break
        except ValueError:
            messagebox.showerror(
                "Invalid input",
                "Please enter valid numbers in every field.",
                parent=self._param_window,
            )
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
        if self._param_window is not None:
            self._param_window.destroy()
        self._param_window = None
        self._vars = {}
        self._stim_site_var = None
        self._metrics_var = None

    # ------------------------------------------------------------- run

    def run(self) -> None:
        new = self._collect_params()
        if new is None:
            return
        self.params = new
        try:
            model = AxonPropagationModel(self.params)
            result = model.simulate()
        except Exception as exc:  # noqa: BLE001 - surface any solver error to the user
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
        self._update_metrics(result)
        self.open_graph()
        self._draw_graph()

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
            lines.append(f"{SITE_LABELS[site]:18s} {peak:6.1f} mV  {fired}{delay}")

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

    # ---------------------------------------------------- graph window

    def open_graph(self) -> None:
        if self._graph_window is not None and self._graph_window.winfo_exists():
            self._graph_window.deiconify()
            self._graph_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title("Axon AP Propagation - Voltage")
        window.geometry("760x560")
        window.minsize(420, 320)
        window.protocol("WM_DELETE_WINDOW", self._on_graph_close)
        self._graph_window = window

        figure = Figure(figsize=(7.4, 5.4), dpi=100)
        self._graph_figure = figure
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._graph_canvas = canvas

    def _draw_graph(self) -> None:
        if self._graph_figure is None or self.result is None:
            return
        figure = self._graph_figure
        figure.clear()
        result = self.result

        ax_v = figure.add_subplot(2, 1, 1)
        for site in SITE_ORDER:
            ax_v.plot(result.time_ms, result.site_trace(site),
                      color=SITE_COLORS[site], lw=1.6, label=SITE_LABELS[site])
        ax_v.set_ylabel("V (mV)")
        ax_v.set_title("Membrane voltage at the three recording sites")
        ax_v.legend(loc="upper right", fontsize=8)
        ax_v.grid(True, alpha=0.3)

        # Space-time (kymograph) view: voltage over position and time.
        ax_k = figure.add_subplot(2, 1, 2)
        v = result.voltage_mV  # (T, N)
        extent = [result.time_ms[0], result.time_ms[-1],
                  result.arc_length_um[-1], result.arc_length_um[0]]
        im = ax_k.imshow(v.T, aspect="auto", extent=extent, cmap="viridis",
                         vmin=-80, vmax=50, interpolation="nearest")
        ax_k.set_xlabel("time (ms)")
        ax_k.set_ylabel("position along axon (um)")
        ax_k.set_title("Propagation (voltage vs position and time)")
        figure.colorbar(im, ax=ax_k, label="V (mV)", pad=0.01)

        figure.tight_layout()
        if self._graph_canvas is not None:
            self._graph_canvas.draw()

    def _on_graph_close(self) -> None:
        if self._graph_window is not None:
            self._graph_window.destroy()
        self._graph_window = None
        self._graph_canvas = None
        self._graph_figure = None
