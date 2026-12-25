"""
ansatzes_unified.py - the 19 parametrized quantum circuits of Sim et al.
(Adv. Quantum Technol. 2, 1900070, 2019), as PennyLane QNodes.

Two differences with the original
---------------------------------
A10: the first RY layer is repeated in every layer; Sim et al. apply it once.
     The extra gates merge with the RY layer before them, so they add parameters
     and depth but no new states. One layer is identical.
A13, A14, A15: the second ring joins neighbours in the opposite direction. Sim et al.
     use a control range of 3 qubits. For 4 qubits both are the same circuit.

Output modes
------------
mode="expval"  ->  <H>          (trainability, VQE)
mode="state"   ->  statevector  (expressibility)

Basic usage
-----------
import ansatzes_unified as A

A.configure(4, 2, output_mode="expval")   # 4 qubits, 2 layers
A.H = my_hamiltonian                      # optional; default is sum(Z_i)
circuits = A.get_circuits()               # list of 19 QNodes
params   = np.random.uniform(0, 2 * np.pi, A.n_params(3, 4, 2))
energy   = circuits[2](params)            # ansatz A03

Every QNode also accepts a batch: pass an array of shape (n_params, batch) to
evaluate many parameter vectors in a single call.
"""

import pennylane as qml
from pennylane import numpy as np

# ─────────────────────────────────────────────
#  Module state
# ─────────────────────────────────────────────
n_qubits: int = 4
L: int = 1
mode: str = "expval"          # "expval" | "state"
dev = None
H = None
_circuits: list | None = None

# A09 opens every layer with Hadamards. Set to False to apply them only once,
# before the first layer, as earlier versions of this code did.
A09_HADAMARDS_EVERY_LAYER = True


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

class ParamStream:
    """Hands out the entries of a parameter array one after another."""
    def __init__(self, params):
        self.params = params
        self.i = 0

    def one(self):
        v = self.params[self.i]
        self.i += 1
        return v

    def take(self, n):
        v = self.params[self.i : self.i + n]
        self.i += n
        return v


def layer_rot(ps: ParamStream, wires, pattern: str = "RXRZ"):
    """Layer of single-qubit rotations."""
    pattern = pattern.upper()
    for w in wires:
        if pattern == "RXRZ":
            qml.RX(ps.one(), wires=w)
            qml.RZ(ps.one(), wires=w)
        elif pattern == "RY":
            qml.RY(ps.one(), wires=w)
        elif pattern == "RYRZ":
            qml.RY(ps.one(), wires=w)
            qml.RZ(ps.one(), wires=w)
        else:
            raise ValueError(f"Unsupported rotation pattern: {pattern!r}")


def apply_pairs(pairs, gate: str = "CNOT", ps: ParamStream | None = None):
    """Apply a two-qubit gate to each (control, target) pair."""
    gate = gate.upper()
    for a, b in pairs:
        if gate == "CNOT":
            qml.CNOT(wires=[a, b])
        elif gate == "CZ":
            qml.CZ(wires=[a, b])
        elif gate == "CRZ":
            qml.CRZ(ps.one() if ps else 0.0, wires=[a, b])
        elif gate == "CRX":
            qml.CRX(ps.one() if ps else 0.0, wires=[a, b])
        else:
            raise ValueError(f"Unsupported two-qubit gate: {gate!r}")


# ─────────────────────────────────────────────
#  Connectivity patterns
# ─────────────────────────────────────────────

def pairs_chain(n):
    return [(n - i, n - i - 1) for i in range(1, n)]

def pairs_brick(n, offset=1):
    assert offset in (1, 2)
    return [(i, i - 1) for i in range(offset, n, 2)]

def pairs_all2all(n):
    return [(c, t) for c in range(n - 1, -1, -1)
            for t in range(n - 1, -1, -1) if c != t]

def pairs_ring(n):
    return [(i, (i + 1) % n) for i in range(n - 1, -1, -1)]

def pairs_ring_inverse(n):
    order = [n - 1] + list(range(n - 1))
    return [(i % n, (i - 1) % n) for i in order]


# ─────────────────────────────────────────────
#  Parameter counts
# ─────────────────────────────────────────────

def per_layer_budget(n: int) -> int:
    """Largest number of parameters per layer in the family (A05 and A06)."""
    return 4 * n + n * (n - 1)


def n_params(ansatz: int, n: int, layers: int) -> int:
    """Exact number of trainable parameters of ansatz 1..19."""
    per_layer = {
        1: 2 * n, 2: 2 * n, 3: 3 * n - 1, 4: 3 * n - 1,
        5: n * n + 3 * n, 6: n * n + 3 * n, 7: 5 * n - 1, 8: 5 * n - 1,
        9: n, 10: 2 * n, 11: 4 * n - 4, 12: 4 * n - 4,
        13: 4 * n, 14: 4 * n, 15: 2 * n, 16: 3 * n - 1, 17: 3 * n - 1,
        18: 3 * n, 19: 3 * n,
    }
    return layers * per_layer[ansatz]


# ─────────────────────────────────────────────
#  Final measurement: expval or state
# ─────────────────────────────────────────────

def _measurement():
    """Measurement that matches the active output mode."""
    if mode == "state":
        return qml.state()
    return qml.expval(H)


# ─────────────────────────────────────────────
#  Configuration and QNode construction
# ─────────────────────────────────────────────

def configure(
    n: int,
    L_layers: int,
    output_mode: str = "expval",
    device_name: str = "default.qubit",
):
    """
    Set the module state and rebuild the 19 QNodes.

    Parameters
    ----------
    n           : number of qubits
    L_layers    : number of ansatz layers
    output_mode : "expval" (expectation value of H) or "state" (statevector)
    device_name : PennyLane device name
    """
    global n_qubits, L, mode, dev, H, _circuits
    n_qubits = int(n)
    L = int(L_layers)
    mode = output_mode.lower()

    if mode not in ("expval", "state"):
        raise ValueError(f"output_mode must be 'expval' or 'state', not {mode!r}")

    dev = qml.device(device_name, wires=n_qubits)

    # Default Hamiltonian: sum(Z_i)
    H = qml.Hamiltonian(
        [1.0] * n_qubits,
        [qml.PauliZ(i) for i in range(n_qubits)],
    )

    # ── Definition of the 19 ansatzes ──────────────────────────────────────

    @qml.qnode(dev, interface="autograd")
    def circuit1(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit2(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_chain(n_qubits), "CNOT")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit3(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_chain(n_qubits), "CRZ", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit4(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_chain(n_qubits), "CRX", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit5(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_all2all(n_qubits), "CRZ", ps)
            layer_rot(ps, range(n_qubits), "RXRZ")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit6(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_all2all(n_qubits), "CRX", ps)
            layer_rot(ps, range(n_qubits), "RXRZ")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit7(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CRZ", ps)
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 2), "CRZ", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit8(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CRX", ps)
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 2), "CRX", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit9(params):
        ps = ParamStream(params)
        for layer in range(L):
            if layer == 0 or A09_HADAMARDS_EVERY_LAYER:
                for w in range(n_qubits):
                    qml.Hadamard(wires=w)
            apply_pairs(pairs_chain(n_qubits), "CZ")
            for w in range(n_qubits):
                qml.RX(ps.one(), wires=w)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit10(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_chain(n_qubits), "CZ")
            qml.CZ(wires=[n_qubits - 1, 0])
            layer_rot(ps, range(n_qubits), "RY")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit11(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RYRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CNOT")
            if n_qubits > 2:
                for w in range(1, n_qubits - 1):
                    qml.RY(ps.one(), wires=w)
                    qml.RZ(ps.one(), wires=w)
            apply_pairs(pairs_brick(n_qubits, 2), "CNOT")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit12(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RYRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CZ")
            if n_qubits > 2:
                for w in range(1, n_qubits - 1):
                    qml.RY(ps.one(), wires=w)
                    qml.RZ(ps.one(), wires=w)
            apply_pairs(pairs_brick(n_qubits, 2), "CZ")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit13(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring(n_qubits), "CRZ", ps)
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring_inverse(n_qubits), "CRZ", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit14(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring(n_qubits), "CRX", ps)
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring_inverse(n_qubits), "CRX", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit15(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring(n_qubits), "CNOT")
            layer_rot(ps, range(n_qubits), "RY")
            apply_pairs(pairs_ring_inverse(n_qubits), "CNOT")
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit16(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CRZ", ps)
            apply_pairs(pairs_brick(n_qubits, 2), "CRZ", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit17(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_brick(n_qubits, 1), "CRX", ps)
            apply_pairs(pairs_brick(n_qubits, 2), "CRX", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit18(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_ring(n_qubits), "CRZ", ps)
        return _measurement()

    @qml.qnode(dev, interface="autograd")
    def circuit19(params):
        ps = ParamStream(params)
        for _ in range(L):
            layer_rot(ps, range(n_qubits), "RXRZ")
            apply_pairs(pairs_ring(n_qubits), "CRX", ps)
        return _measurement()

    _circuits = [
        circuit1,  circuit2,  circuit3,  circuit4,  circuit5,
        circuit6,  circuit7,  circuit8,  circuit9,  circuit10,
        circuit11, circuit12, circuit13, circuit14, circuit15,
        circuit16, circuit17, circuit18, circuit19,
    ]


def get_circuits() -> list:
    """Return the 19 QNodes in order: ansatz k is at position k - 1."""
    if _circuits is None:
        raise RuntimeError("Call configure() first.")
    return list(_circuits)


# ── Default initialisation ─────────────────────────────────────────────
configure(n_qubits, L, mode)
