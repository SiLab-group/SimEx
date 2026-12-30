"""Simple VSL example with SUMO 1.20.0, the version that reproduces the VSL use case of the WSC 2026 paper.

- Simulator tests: exact TTS with and without VSL control at a few demand values, as SimEx logs
  them (5 decimals) in the runs of docker/run_sumo_docker.sh compare.
- SimEx run tests: a full SimEx run per controller gives the same intervals and polynomials as the
  reference simex_output CSV in tests/data/simple_vsl_sumo-1.20.0/, and therefore the same figure.

The tests run only with SUMO 1.20.0.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')  # non-interactive backend, SimEx calls plt.show() after each plot

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples', 'simple_vsl'))

from simex import Simex
from simex.components.modifier import Modifier
from simex.components.validator import Validator
from simex.controllers.simulator_controller import SimulatorController
from tests.sumo_helpers import requires_sumo

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_reference_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'simple_vsl_sumo-1.20.0')
# One SUMO process per CPU core, at most SimEx's default of 14
_workers = min(14, os.cpu_count() or 1)

# Demand values [veh/h] of the first SimEx iteration: free flow, congestion onset and saturation
_mod_x_list = [[2600.0, 3338.4615384615386, 3444.6153846153848, 3553.846153846154, 3666.153846153846, 3900.0]]

_expected_tts_vsl = [346.13889, 503.125, 546.125, 584.81944, 678.40278, 784.58333]
_expected_tts_novsl = [346.13889, 481.09722, 514.30556, 595.33333, 655.15278, 769.77778]


@pytest.fixture
def simple_simulator(monkeypatch):
    monkeypatch.setenv('MODEL_PATH', os.path.join(_root, 'model_MD', ''))
    from simple_simulator import Simulator
    return Simulator


@requires_sumo("1.20.0")
def test_simulator_simple_vsl(simple_simulator):
    _, sim_y_list = SimulatorController.simulate_parallel(_mod_x_list, simple_simulator.sumo_simulator_vsl,
                                                          workers=_workers)
    assert sim_y_list == pytest.approx(_expected_tts_vsl, abs=1e-4)


@requires_sumo("1.20.0")
def test_simulator_simple_novsl(simple_simulator):
    _, sim_y_list = SimulatorController.simulate_parallel(_mod_x_list, simple_simulator.sumo_simulator_novsl,
                                                          workers=_workers)
    assert sim_y_list == pytest.approx(_expected_tts_novsl, abs=1e-4)


def _assert_same_simex_output(result_csv, reference_csv):
    """Same interval borders (CSV precision, 5 decimals) and the same polynomial coefficients per interval."""
    result = pd.read_csv(result_csv).sort_values('interval_start').reset_index(drop=True)
    reference = pd.read_csv(reference_csv).sort_values('interval_start').reset_index(drop=True)
    assert list(result.columns) == list(reference.columns)
    assert len(result) == len(reference), (
        f"intervals {result[['interval_start', 'interval_end']].values.tolist()} "
        f"!= {reference[['interval_start', 'interval_end']].values.tolist()}")
    np.testing.assert_allclose(result[['interval_start', 'interval_end']], reference[['interval_start', 'interval_end']],
                               rtol=0, atol=1e-4)
    coeff_cols = [c for c in reference.columns if c.startswith('exponent_max_degree')]
    for i in range(len(reference)):
        np.testing.assert_allclose(
            result.loc[i, coeff_cols].to_numpy(dtype=float), reference.loc[i, coeff_cols].to_numpy(dtype=float),
            rtol=1e-6, atol=0,
            err_msg=f"interval [{reference.loc[i, 'interval_start']}, {reference.loc[i, 'interval_end']}]")


def _run_simex(instance_name, simulator_function):
    # The SUMO runs are independent with a fixed seed, so the parallel run gives the reference results
    sim = Simex(instance_name=instance_name, smoothen=True)
    sim.settings.max_workers = _workers
    return sim.run_simex(
        simulator_function=simulator_function,
        modifier=Modifier.modifierA,
        validator=Validator.local_exploration_validator_A,
        parallel=True
    )


@requires_sumo("1.20.0")
def test_simex_run_simple_vsl(simple_simulator, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result_csv = _run_simex('simple_vsl', simple_simulator.sumo_simulator_vsl)
    _assert_same_simex_output(result_csv, os.path.join(_reference_dir, 'simex_output-simple_vsl.csv'))


@requires_sumo("1.20.0")
def test_simex_run_simple_novsl(simple_simulator, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result_csv = _run_simex('simple_novsl', simple_simulator.sumo_simulator_novsl)
    _assert_same_simex_output(result_csv, os.path.join(_reference_dir, 'simex_output-simple_novsl.csv'))
