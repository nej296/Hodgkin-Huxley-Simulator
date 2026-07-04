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

# A single, restrained ink colour is used for the whole feature. The model
# schematic and the voltage graphs are deliberately monochrome and quiet so the
# science -- not the styling -- is what the student reads.
INK = "#1a1a1a"
MUTED = "#8a8a8a"
TRACE = "#1f2d3d"

# Titles for the three stacked voltage graphs, in top-to-bottom order.
GRAPH_TITLES: dict[str, str] = {
    "presynaptic": "Presynaptic Soma",
    "axon_middle": "Axon Proper",
    "postsynaptic": "Postsynaptic Soma",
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
        """Open (or raise) the parameters panel.

        Hitting the Multi-Compartment button opens only the parameters. The
        model schematic is a separate, optional window reached from the "Show
        model diagram" button in the panel (or the Graphs menu), so nothing
        stacks up on the user unasked.
        """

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
        window.geometry("620x500")
        window.minsize(420, 340)
        self._diagram_window = window

        figure = Figure(figsize=(6.0, 4.8), dpi=100)
        figure.patch.set_facecolor("white")
        cartoon_ax = figure.add_axes([0.06, 0.58, 0.88, 0.36])
        circuit_ax = figure.add_axes([0.06, 0.08, 0.88, 0.36])
        self._draw_cartoon(cartoon_ax)
        self._draw_circuit(circuit_ax)

        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        canvas.draw()
        self._diagram_figure = figure  # keep a reference

    def _draw_cartoon(self, ax) -> None:
        """Minimal black-and-white anatomy: soma - axon - soma."""

        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.set_aspect("equal")
        ax.axis("off")

        soma_r = 0.62
        pre = (1.5, 2.2)
        post = (8.5, 2.2)

        # Axon: a single clean line from soma edge to soma edge.
        ax.plot(
            [pre[0] + soma_r, post[0] - soma_r],
            [pre[1], post[1]],
            color=INK,
            lw=1.6,
            solid_capstyle="round",
            zorder=1,
        )
        # Somas: plain open circles.
        for centre in (pre, post):
            ax.add_patch(
                mpatches.Circle(centre, soma_r, facecolor="white",
                                edgecolor=INK, lw=1.6, zorder=2)
            )

        # Quiet anatomical labels only -- no markers, arrows or annotations that
        # give away what the student is meant to discover.
        ax.text(pre[0], pre[1] - soma_r - 0.35, "Presynaptic soma",
                ha="center", va="top", fontsize=9, color=INK)
        ax.text(5.0, 2.2 + 0.28, "Axon", ha="center", va="bottom", fontsize=9, color=INK)
        ax.text(post[0], post[1] - soma_r - 0.35, "Postsynaptic soma",
                ha="center", va="top", fontsize=9, color=INK)

    def _draw_circuit(self, ax) -> None:
        """Discretised-cable equivalent circuit of the axon membrane (monochrome)."""

        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.2)
        ax.axis("off")

        n_units = 4
        x0, x1 = 0.9, 9.1
        xs = np.linspace(x0, x1, n_units)
        top_y = 3.5          # intracellular rail
        bot_y = 0.55         # extracellular rail
        branch_top = 2.8
        branch_mid = 1.9

        # Intracellular rail, broken by axial resistors R_a between nodes.
        ax.plot([x0 - 0.35, xs[0]], [top_y, top_y], color=INK, lw=1.3, zorder=1)
        for i in range(n_units - 1):
            self._resistor(ax, xs[i], xs[i + 1], top_y, label="R_a")
        ax.plot([xs[-1], x1 + 0.35], [top_y, top_y], color=INK, lw=1.3, zorder=1)
        # Extracellular rail (common ground).
        ax.plot([x0 - 0.35, x1 + 0.35], [bot_y, bot_y], color=INK, lw=1.3, zorder=1)

        for x in xs:
            ax.plot([x, x], [top_y, branch_top], color=INK, lw=1.1)
            cap_x = x - 0.42
            g_x = x + 0.42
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
        """Zig-zag resistor centred between node x-positions xa and xb on rail cy."""

        body = 0.62
        cx = (xa + xb) / 2
        left = cx - body / 2
        right = cx + body / 2
        ax.plot([xa, left], [cy, cy], color=INK, lw=1.3)
        ax.plot([right, xb], [cy, cy], color=INK, lw=1.3)
        teeth = 6
        step = body / teeth
        pts_x = [left]
        pts_y = [cy]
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
        gap = 0.11
        plate = 0.34
        ax.plot([cx - plate / 2, cx + plate / 2], [cy + gap, cy + gap], color=INK, lw=1.6)
        ax.plot([cx - plate / 2, cx + plate / 2], [cy - gap, cy - gap], color=INK, lw=1.6)

    @staticmethod
    def _battery(ax, cx, cy) -> None:
        # Battery symbol (long +, short - plate) representing the ionic g/E branch.
        ax.plot([cx - 0.20, cx + 0.20], [cy + 0.10, cy + 0.10], color=INK, lw=1.9)  # long plate
        ax.plot([cx - 0.11, cx + 0.11], [cy - 0.06, cy - 0.06], color=INK, lw=1.2)  # short plate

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

        button_row = ttk.Frame(outer)
        button_row.pack(fill="x", pady=(4, 6))
        button_row.columnconfigure(0, weight=1)
        button_row.columnconfigure(1, weight=1)
        ttk.Button(button_row, text="Run propagation", command=self.run).grid(
            row=0, column=0, sticky="ew", padx=(0, 3)
        )
        ttk.Button(button_row, text="Show model diagram", command=self.open_diagram).grid(
            row=0, column=1, sticky="ew", padx=(3, 0)
        )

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
        window.geometry("560x680")
        window.minsize(380, 420)
        window.protocol("WM_DELETE_WINDOW", self._on_graph_close)
        self._graph_window = window

        figure = Figure(figsize=(5.4, 6.6), dpi=100)
        figure.patch.set_facecolor("white")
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

        # Three stacked graphs, one per recording site, all sharing identical
        # mV-vs-time axes so the traces can be compared directly by eye.
        v_all = result.voltage_mV
        v_min = float(np.min(v_all))
        v_max = float(np.max(v_all))
        pad = max(5.0, 0.08 * (v_max - v_min))
        y_lim = (v_min - pad, v_max + pad)
        x_lim = (float(result.time_ms[0]), float(result.time_ms[-1]))

        axes = figure.subplots(3, 1, sharex=True, sharey=True)
        for ax, site in zip(axes, SITE_ORDER):
            ax.plot(result.time_ms, result.site_trace(site), color=TRACE, lw=1.4)
            ax.set_title(GRAPH_TITLES[site], fontsize=10, color=INK, pad=4)
            ax.set_ylabel("Vm (mV)", fontsize=9)
            ax.set_xlim(x_lim)
            ax.set_ylim(y_lim)
            ax.grid(True, color="#e6e6e6", lw=0.8)
            ax.tick_params(labelsize=8)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        axes[-1].set_xlabel("Time (ms)", fontsize=9)

        figure.tight_layout(h_pad=1.4)
        if self._graph_canvas is not None:
            self._graph_canvas.draw()

    def _on_graph_close(self) -> None:
        if self._graph_window is not None:
            self._graph_window.destroy()
        self._graph_window = None
        self._graph_canvas = None
        self._graph_figure = None
