import numpy as np
import pytest

import ansatzes_unified as A
from resources import count_resources


@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("layers", [1, 2])
def test_parameter_formula_matches_the_circuit(n, layers):
    A.configure(n, layers)
    for k, circuit in enumerate(A.get_circuits(), start=1):
        size = A.n_params(k, n, layers)
        assert count_resources(circuit, size).n_params == size


def test_states_are_normalized():
    rng = np.random.default_rng(0)
    A.configure(4, 2, output_mode="state")
    for k, circuit in enumerate(A.get_circuits(), start=1):
        psi = np.asarray(circuit(rng.uniform(0, 2 * np.pi, A.n_params(k, 4, 2))))
        assert psi.shape == (16,)
        assert np.linalg.norm(psi) == pytest.approx(1.0)


def test_batched_call_equals_single_calls():
    rng = np.random.default_rng(1)
    A.configure(4, 2, output_mode="state")
    for k, circuit in enumerate(A.get_circuits(), start=1):
        theta = rng.uniform(0, 2 * np.pi, (A.n_params(k, 4, 2), 3))
        batch = np.asarray(circuit(theta))
        single = np.array([np.asarray(circuit(theta[:, i])) for i in range(3)])
        np.testing.assert_allclose(batch, single, atol=1e-12)


def test_a09_applies_hadamards_in_every_layer():
    """Regression: they used to be applied only before the first layer."""
    A.configure(4, 3)
    # 4 Hadamards and 4 RX per layer
    assert count_resources(A.get_circuits()[8], A.n_params(9, 4, 3)).n_1q == 3 * 8


def test_unknown_output_mode_is_rejected():
    with pytest.raises(ValueError):
        A.configure(4, 1, output_mode="probs")
