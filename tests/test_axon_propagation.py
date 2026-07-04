"""Tests for the soma -> axon -> soma action-potential propagation model."""

from __future__ import annotations

import numpy as np

from src.simulation.axon_propagation import (
    AxonPropagationModel,
    AxonPropagationParameters,
    SITE_AXON_MIDDLE,
    SITE_POSTSYNAPTIC,
    SITE_PRESYNAPTIC,
)


def test_default_model_builds_expected_sites() -> None:
    model = AxonPropagationModel()
    # soma + axon compartments + soma.
    assert model.cable.n == model.parameters.axon_compartments + 2
    assert model.site_index[SITE_PRESYNAPTIC] == 0
    assert model.site_index[SITE_POSTSYNAPTIC] == model.cable.n - 1
    assert 0 < model.site_index[SITE_AXON_MIDDLE] < model.cable.n - 1


def test_default_simulation_is_finite_and_propagates() -> None:
    result = AxonPropagationModel().simulate()
    assert np.all(np.isfinite(result.voltage_mV))

    def peak_time(site: str) -> float:
        trace = result.site_trace(site)
        assert trace.max() > 0.0, f"{site} should spike"
        return float(result.time_ms[int(np.argmax(trace))])

    t_pre = peak_time(SITE_PRESYNAPTIC)
    t_mid = peak_time(SITE_AXON_MIDDLE)
    t_post = peak_time(SITE_POSTSYNAPTIC)
    # The action potential travels away from the stimulated presynaptic soma.
    assert t_pre < t_mid < t_post


def test_stimulating_postsynaptic_reverses_propagation_order() -> None:
    params = AxonPropagationParameters(stim_site=SITE_POSTSYNAPTIC)
    result = AxonPropagationModel(params).simulate()
    assert np.all(np.isfinite(result.voltage_mV))

    def peak_time(site: str) -> float:
        return float(result.time_ms[int(np.argmax(result.site_trace(site)))])

    # Stimulating the far soma makes it fire first.
    assert peak_time(SITE_POSTSYNAPTIC) < peak_time(SITE_PRESYNAPTIC)


def test_no_stimulus_stays_near_rest() -> None:
    params = AxonPropagationParameters(stim_current_nA=0.0)
    result = AxonPropagationModel(params).simulate()
    assert np.all(np.isfinite(result.voltage_mV))
    assert np.allclose(result.voltage_mV, params.resting_voltage_mV, atol=1.5)


def test_stable_dt_is_positive() -> None:
    assert AxonPropagationModel().stable_dt_ms() > 0.0
