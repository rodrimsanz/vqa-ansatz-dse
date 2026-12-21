"""Expressibility and trainability of a parametrized quantum circuit.

Both follow Sec. III of the paper. All sampling is batched, so the full
4-qubit study runs in minutes on a laptop.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


# ---------------------------------------------------------------- Hamiltonians
def tfim(n: int, J: float = 1.0, h: float = 1.0):
    """Transverse-field Ising model, open boundaries (Eq. 9). Main benchmark."""
    return qml.Hamiltonian(
        [-J] * (n - 1) + [-h] * n,
        [qml.PauliZ(i) @ qml.PauliZ(i + 1) for i in range(n - 1)]
        + [qml.PauliX(i) for i in range(n)],
    )


def heisenberg(n: int):
    """Isotropic Heisenberg model, open boundaries (Eq. 14)."""
    paulis = (qml.PauliX, qml.PauliY, qml.PauliZ)
    ops = [P(i) @ P(i + 1) for i in range(n - 1) for P in paulis]
    return qml.Hamiltonian([1.0] * len(ops), ops)


def local_x(n: int):
    """Sum of single-qubit X terms (Appendix A)."""
    return qml.Hamiltonian([1.0] * n, [qml.PauliX(i) for i in range(n)])


# -------------------------------------------------------------- Expressibility
def haar_bin_masses(n_qubits: int, bin_edges: np.ndarray) -> np.ndarray:
    """Probability of each fidelity bin for Haar-random states.

    P(F) = (N-1)(1-F)^(N-2) with N = 2^n, integrated exactly over each bin.
    """
    N = 2**n_qubits
    return (1 - bin_edges[:-1]) ** (N - 1) - (1 - bin_edges[1:]) ** (N - 1)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """D_KL(p || q) in nats, with empty bins clipped to eps."""
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def expressibility(circuit, n_qubits, n_params, rng, n_pairs=10_000, n_bins=75):
    """Expr' = -log10 D_KL(circuit || Haar) (Eq. 8, Algorithm 1). Higher is better.

    `circuit` must return a statevector and accept parameters of shape
    (n_params, batch).
    """
    size = (n_params, n_pairs)
    psi = np.asarray(circuit(rng.uniform(0, 2 * np.pi, size)))
    phi = np.asarray(circuit(rng.uniform(0, 2 * np.pi, size)))
    fidelities = np.abs(np.sum(psi.conj() * phi, axis=1)) ** 2

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # A fidelity can exceed 1 by rounding; keep it in the last bin.
    counts, _ = np.histogram(np.clip(fidelities, 0.0, 1.0), bins=edges)
    return -np.log10(kl_divergence(counts / n_pairs, haar_bin_masses(n_qubits, edges)))


# ---------------------------------------------------------------- Trainability
def gradients(circuit, n_params, rng, n_samples=3_000):
    """Gradient dE/dtheta at random parameters, shape (n_params, n_samples)."""
    theta = pnp.array(rng.uniform(0, 2 * np.pi, (n_params, n_samples)), requires_grad=True)
    # Samples are independent, so the gradient of the sum holds each one's gradient.
    return np.asarray(qml.grad(lambda t: qml.math.sum(circuit(t)))(theta))


def trainability(circuit, n_params, rng, n_samples=3_000, tol=1e-10):
    """Mean gradient variance (Eq. 10, Algorithm 2). Higher is better.

    E[dE/dtheta] = 0, so Var is estimated by the mean square. Parameters whose
    gradient is identically zero do not act on the energy and are left out of
    the average, as in the paper.
    """
    grads = gradients(circuit, n_params, rng, n_samples)
    active = np.any(np.abs(grads) > tol, axis=1)
    return float(np.mean(grads[active] ** 2)) if active.any() else 0.0
