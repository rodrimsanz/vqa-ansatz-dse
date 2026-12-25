import numpy as np
import pytest

import ansatzes_unified as A
from metrics import (expressibility, gradients, haar_bin_masses, heisenberg,
                     kl_divergence, local_x, tfim, trainability)


def energy_circuit(k, layers, hamiltonian):
    A.configure(4, layers, output_mode="expval")
    A.H = hamiltonian
    return A.get_circuits()[k - 1], A.n_params(k, 4, layers)


def test_haar_masses_form_a_distribution():
    masses = haar_bin_masses(4, np.linspace(0, 1, 76))
    assert masses.sum() == pytest.approx(1.0)
    assert (np.diff(masses) < 0).all()


def test_kl_divergence():
    p, q = np.array([0.5, 0.5]), np.array([0.25, 0.75])
    assert kl_divergence(p, p) == pytest.approx(0.0)
    assert kl_divergence(p, q) == pytest.approx(0.5 * np.log(2) + 0.5 * np.log(2 / 3))


def test_expressibility_ranks_circuits():
    """No entanglers (A01) < one layer of A14 < three layers of A14."""
    rng = np.random.default_rng(0)
    values = []
    for k, layers in [(1, 1), (14, 1), (14, 3)]:
        A.configure(4, layers, output_mode="state")
        circuit = A.get_circuits()[k - 1]
        values.append(expressibility(circuit, 4, A.n_params(k, 4, layers), rng))
    assert values == sorted(values)


def test_random_states_set_the_ceiling_of_expressibility():
    """Haar states would score infinity; 10,000 pairs limit them to about 2.7."""
    rng = np.random.default_rng(0)

    def haar(params):
        psi = rng.normal(size=(params.shape[1], 16)) + 1j * rng.normal(size=(params.shape[1], 16))
        return psi / np.linalg.norm(psi, axis=1, keepdims=True)

    values = [expressibility(haar, 4, 1, rng) for _ in range(20)]
    assert np.mean(values) == pytest.approx(2.73, abs=0.1)
    assert np.std(values) == pytest.approx(0.1, abs=0.05)


@pytest.mark.parametrize("k", [5, 9, 14])
def test_gradients_match_finite_differences(k):
    circuit, size = energy_circuit(k, 2, tfim(4))
    grads = gradients(circuit, size, np.random.default_rng(3), n_samples=2)
    theta = np.random.default_rng(3).uniform(0, 2 * np.pi, (size, 2))  # same draw
    h = 1e-5
    numeric = np.array([
        (np.asarray(circuit(theta + h * e)) - np.asarray(circuit(theta - h * e))) / (2 * h)
        for e in np.eye(size)[:, :, None]
    ])
    np.testing.assert_allclose(grads, numeric, atol=1e-7)


@pytest.mark.parametrize("k, layers, hamiltonian, published", [
    (10, 1, tfim(4), 0.6577),        # Sec. IV-B
    (10, 5, tfim(4), 0.4356),        # Table 3
    (15, 5, tfim(4), 0.4244),        # Table 3
    (3, 5, tfim(4), 0.2070),         # Table 3
    (10, 1, heisenberg(4), 0.659),   # Sec. IV-B
])
def test_trainability_matches_the_paper(k, layers, hamiltonian, published):
    circuit, size = energy_circuit(k, layers, hamiltonian)
    value = trainability(circuit, size, np.random.default_rng(0))
    assert value == pytest.approx(published, rel=0.05)


def test_a09_with_a_single_hadamard_layer(monkeypatch):
    """Sec. IV-B, Local-X: 0.493 is obtained with Hadamards before layer 1 only."""
    monkeypatch.setattr(A, "A09_HADAMARDS_EVERY_LAYER", False)
    circuit, size = energy_circuit(9, 2, local_x(4))
    assert trainability(circuit, size, np.random.default_rng(0)) == pytest.approx(0.493, rel=0.05)


def test_flat_landscape_has_zero_trainability():
    """A09 with one layer: its RX rotations do not change the TFIM energy."""
    circuit, size = energy_circuit(9, 1, tfim(4))
    assert trainability(circuit, size, np.random.default_rng(0), n_samples=50) == 0.0
