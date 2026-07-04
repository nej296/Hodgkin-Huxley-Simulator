"""Soma -> axon -> soma model for action-potential propagation.

This is the biophysical core of the "Multi-Compartment Cable Equation" feature.
It builds a single, simple neuron pair -- a presynaptic soma, an unbranched
axon, and a postsynaptic soma -- as a linear chain of Hodgkin-Huxley
compartments coupled by axial resistance, and integrates it with
:class:`~src.simulation.cable.CableNeuron`.

Keeping the geometry to one soma -> axon -> soma connection (rather than an
arbitrary circuit) is a deliberate teaching choice: it lets the app focus on how
a single action potential is initiated at one soma and propagates down the axon
to the other soma, with the voltage read out at three fixed sites.

Every compartment carries the same HH channel kinetics as the single-compartment
model; this module only adds geometry (soma vs axon dimensions) and names the
three recording/stimulus sites.

Units follow the rest of the project: um for user-facing lengths/diameters, mV,
ms, nA for the injected current, and ohm*cm for axial resistivity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models.hodgkin_huxley import HodgkinHuxleyParameters
from src.simulation.cable import CableNeuron, CableResult, Compartment

# Convert micrometres (user-facing units) to centimetres (simulation units).
UM_TO_CM = 1e-4

# The three fixed recording / stimulus sites.
SITE_PRESYNAPTIC = "presynaptic"
SITE_AXON_MIDDLE = "axon_middle"
SITE_POSTSYNAPTIC = "postsynaptic"
SITE_ORDER: tuple[str, ...] = (SITE_PRESYNAPTIC, SITE_AXON_MIDDLE, SITE_POSTSYNAPTIC)
SITE_LABELS: dict[str, str] = {
    SITE_PRESYNAPTIC: "Presynaptic soma",
    SITE_AXON_MIDDLE: "Middle of axon",
    SITE_POSTSYNAPTIC: "Postsynaptic soma",
}


@dataclass
class AxonPropagationParameters:
    """User-facing settings for the soma -> axon -> soma model.

    Morphometrics are given in micrometres. Defaults are chosen so the model is
    numerically stable under the explicit RK4 solver *and* shows a clean action
    potential travelling the full length of the axon to the postsynaptic soma.
    """

    # Morphometrics (um).
    soma_diameter_um: float = 20.0
    axon_length_um: float = 1000.0
    axon_diameter_um: float = 2.0
    axon_compartments: int = 50

    # Passive coupling.
    axial_resistivity_ohm_cm: float = 100.0

    # HH channel densities and reversal potentials (shared by all compartments).
    membrane_capacitance: float = 1.0
    g_na: float = 120.0
    g_k: float = 36.0
    g_l: float = 0.3
    e_na: float = 50.0
    e_k: float = -77.0
    e_l: float = -54.387

    # Stimulus (rectangular current pulse, in nA, injected at one site).
    stim_site: str = SITE_PRESYNAPTIC
    stim_current_nA: float = 5.0
    stim_start_ms: float = 1.0
    stim_end_ms: float = 2.0

    # Timebase.
    duration_ms: float = 16.0
    resting_voltage_mV: float = -65.0

    def hh_parameters(self) -> HodgkinHuxleyParameters:
        """Bundle the channel settings into HH parameters for the solver."""

        return HodgkinHuxleyParameters(
            membrane_capacitance=self.membrane_capacitance,
            g_na=self.g_na,
            g_k=self.g_k,
            g_l=self.g_l,
            e_na=self.e_na,
            e_k=self.e_k,
            e_l=self.e_l,
        )


@dataclass
class AxonPropagationResult:
    """Simulation output plus the compartment indices of the three sites."""

    time_ms: np.ndarray
    cable_result: CableResult
    site_index: dict[str, int]
    n_compartments: int
    arc_length_um: np.ndarray  # distance of each compartment centre along the chain
    dt_ms: float

    def site_trace(self, site: str) -> np.ndarray:
        """Return the voltage trace (mV) recorded at a named site."""

        return self.cable_result.voltage_mV[:, self.site_index[site]]

    @property
    def voltage_mV(self) -> np.ndarray:
        """Full (T, N) voltage field, for space-time / kymograph views."""

        return self.cable_result.voltage_mV


class AxonPropagationModel:
    """Builds and simulates one soma -> axon -> soma cable."""

    def __init__(self, parameters: AxonPropagationParameters | None = None) -> None:
        self.parameters = parameters or AxonPropagationParameters()
        self._build()

    def _build(self) -> None:
        p = self.parameters
        if p.axon_compartments < 1:
            raise ValueError("axon_compartments must be >= 1.")

        soma_radius_cm = 0.5 * p.soma_diameter_um * UM_TO_CM
        soma_length_cm = p.soma_diameter_um * UM_TO_CM
        axon_radius_cm = 0.5 * p.axon_diameter_um * UM_TO_CM
        segment_cm = (p.axon_length_um / p.axon_compartments) * UM_TO_CM

        compartments: list[Compartment] = [
            Compartment(length_cm=soma_length_cm, radius_cm=soma_radius_cm, parent=-1, type=1)
        ]
        for _ in range(p.axon_compartments):
            compartments.append(
                Compartment(
                    length_cm=segment_cm,
                    radius_cm=axon_radius_cm,
                    parent=len(compartments) - 1,
                    type=2,
                )
            )
        compartments.append(
            Compartment(
                length_cm=soma_length_cm,
                radius_cm=soma_radius_cm,
                parent=len(compartments) - 1,
                type=1,
            )
        )

        self.cable = CableNeuron(
            compartments,
            hh_parameters=p.hh_parameters(),
            axial_resistivity_ohm_cm=p.axial_resistivity_ohm_cm,
        )

        n = self.cable.n
        self.site_index: dict[str, int] = {
            SITE_PRESYNAPTIC: 0,
            SITE_AXON_MIDDLE: 1 + p.axon_compartments // 2,
            SITE_POSTSYNAPTIC: n - 1,
        }

        # Arc length (um) of each compartment centre, measured from the
        # presynaptic soma centre -- used for the space-time propagation view.
        lengths_um = np.array(
            [c.length_cm / UM_TO_CM for c in compartments], dtype=float
        )
        centres = np.cumsum(lengths_um) - lengths_um / 2.0
        self.arc_length_um = centres - centres[0]

    def stable_dt_ms(self) -> float:
        """A conservative RK4-stable time step for the current geometry."""

        return self.cable.max_stable_dt_ms()

    def simulate(self, dt_ms: float | None = None) -> AxonPropagationResult:
        """Integrate the model and return traces plus site indices."""

        p = self.parameters
        dt = dt_ms if dt_ms is not None else self.stable_dt_ms()
        result = self.cable.simulate(
            duration_ms=p.duration_ms,
            dt_ms=dt,
            resting_voltage_mV=p.resting_voltage_mV,
            stim_current_nA=p.stim_current_nA,
            stim_compartment=self.site_index[p.stim_site],
            stim_start_ms=p.stim_start_ms,
            stim_end_ms=p.stim_end_ms,
            store_gates=False,
        )
        return AxonPropagationResult(
            time_ms=result.time_ms,
            cable_result=result,
            site_index=dict(self.site_index),
            n_compartments=self.cable.n,
            arc_length_um=self.arc_length_um,
            dt_ms=dt,
        )
