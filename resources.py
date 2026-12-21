"""Resource cost of an ansatz, and Pareto fronts (Secs. III-C, III-D, App. B)."""

from dataclasses import dataclass

import numpy as np
import pennylane as qml


# -------------------------------------------------------------- Circuit counts
@dataclass(frozen=True)
class Resources:
    n_params: int  # trainable parameters
    depth: int     # circuit depth, gates scheduled as early as possible
    n_2q: int      # two-qubit gates
    n_1q: int      # single-qubit gates


def count_resources(circuit, n_params: int) -> Resources:
    """Count the resources of a QNode, before any hardware compilation."""
    with qml.tape.QuantumTape() as tape:
        circuit.func(np.zeros(n_params))

    level = {}  # wire -> layers used so far
    for op in tape.operations:
        step = 1 + max(level.get(w, 0) for w in op.wires)
        level.update({w: step for w in op.wires})

    return Resources(
        n_params=sum(op.num_params for op in tape.operations),
        depth=max(level.values()),
        n_2q=sum(len(op.wires) == 2 for op in tape.operations),
        n_1q=sum(len(op.wires) == 1 for op in tape.operations),
    )


# -------------------------------------------------------------- Hardware model
@dataclass(frozen=True)
class Hardware:
    """Error rates and times that set the cost weights. Times in microseconds."""

    p_1q: float     # single-qubit gate error
    p_2q: float     # two-qubit gate error
    t1: float       # relaxation time
    t2_star: float  # dephasing time
    dt: float       # duration of one circuit layer

    @property
    def decoherence_per_layer(self) -> float:
        """dt / T2, with 1/T2 = 1/T1 + 1/(2 T2*)."""
        return self.dt * (1 / self.t1 + 1 / (2 * self.t2_star))

    def cost_weights(self) -> tuple[float, float, float]:
        """(alpha, beta, gamma) for parameters, depth and two-qubit gates (Eq. 13)."""
        w = np.array([self.p_1q, self.decoherence_per_layer, self.p_2q])
        return tuple(float(x) for x in w / w.sum())

    def fidelity(self, r: Resources) -> float:
        """Circuit fidelity in the multiplicative error model (Eq. 12)."""
        t = self.dt * r.depth
        gates = (1 - self.p_1q) ** r.n_1q * (1 - self.p_2q) ** r.n_2q
        return float(gates * (np.exp(-t / self.t2_star) + 1) / 2 * np.exp(-t / self.t1))


# Table 1 of the paper: median values of the IBM Kingston processor (Heron r2).
IBM_KINGSTON = Hardware(p_1q=2.464e-4, p_2q=1.969e-3, t1=256.57, t2_star=122.69, dt=0.068)


# ------------------------------------------------------------------------ Cost
def normalized_cost(resources, weights=None) -> np.ndarray:
    """Cost in [0, 1] of each circuit in a family (Eq. 11).

    Each count is min-max normalized over the family passed in, so costs are
    only comparable within one call.
    """
    weights = IBM_KINGSTON.cost_weights() if weights is None else weights
    x = np.array([[r.n_params, r.depth, r.n_2q] for r in resources], dtype=float)
    span = np.ptp(x, axis=0)
    span[span == 0] = 1.0  # a count shared by the whole family adds no cost
    return (x - x.min(axis=0)) / span @ np.asarray(weights)


# ---------------------------------------------------------------- Pareto front
def pareto_mask(*objectives) -> np.ndarray:
    """True for each point that no other point dominates. All are maximized.

    Pass a quantity to be minimized with a minus sign.
    """
    x = np.column_stack(objectives)
    at_least = (x[:, None, :] >= x[None, :, :]).all(axis=2)  # i >= j everywhere
    better = (x[:, None, :] > x[None, :, :]).any(axis=2)     # i > j somewhere
    return ~(at_least & better).any(axis=0)
