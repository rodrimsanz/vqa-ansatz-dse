# vqa-ansatz-dse

[![tests](https://github.com/rodrimsanz/vqa-ansatz-dse/actions/workflows/tests.yml/badge.svg)](https://github.com/rodrimsanz/vqa-ansatz-dse/actions/workflows/tests.yml)
[![IEEE TQE](https://img.shields.io/badge/IEEE%20TQE-10.1109%2FTQE.2026.3721256-e9b85c)](https://doi.org/10.1109/TQE.2026.3721256)
[![arXiv](https://img.shields.io/badge/arXiv-2603.22142-8492c6)](https://arxiv.org/abs/2603.22142)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**Choose a quantum circuit by how good it is and what it costs to run, instead of by habit.**

Variational quantum algorithms depend on a circuit template, the *ansatz*, that is usually picked by rule of thumb. This code treats that choice as a design problem. It scores 19 known templates on three things and keeps the ones that no other circuit beats:

- **Expressibility:** how much of the state space the circuit can reach.
- **Trainability:** how large its gradients are, so that it can be optimized.
- **Resource cost:** parameters, depth and two-qubit gates, weighted by the error rates of a real processor.

It accompanies the paper *Efficiently Architecting VQAs: Expressibility–Trainability–Resources Pareto-Optimality*, published in IEEE Transactions on Quantum Engineering (2026).

![Design space and metric space](assets/main_figure.png)

## Result

![Expressibility against trainability for 57 circuits](results/pareto_n4.png)

Each point is one circuit on 4 qubits. The lines join the best trade-offs under three cost budgets. Expressive circuits are harder to train, and a tight budget leaves only shallow ones: within 10 % of the maximum cost, no circuit on the front has more than 3 two-qubit gates.

## Run it

```bash
git clone https://github.com/rodrimsanz/vqa-ansatz-dse
cd vqa-ansatz-dse
pip install -r requirements.txt

python reproduce.py --quick   # first look, under a minute
python reproduce.py           # paper settings, about 3 minutes
```

This writes `results/metrics_n4.csv`, with every metric for every circuit, and the figure above. For a guided tour, open [`vqe_analysis.ipynb`](vqe_analysis.ipynb).

To compare circuits for your own problem, pass its Hamiltonian:

```python
import pennylane as qml
from reproduce import evaluate, pareto_front

H = qml.Hamiltonian([1.0, 0.5], [qml.PauliZ(0) @ qml.PauliZ(1), qml.PauliX(2)])
df = evaluate(n=4, hamiltonian=H)
print(pareto_front(df, max_cost=0.2))
```

## How the cost is defined

Each count is scaled to [0, 1] over the circuits compared, then added up:

```math
\text{Cost} = \alpha \, \mathcal{N}(N_\text{param}) + \beta \, \mathcal{N}(\text{Depth}) + \gamma \, \mathcal{N}(N_{2q})
```

The weights are the relative error of a single-qubit gate, one layer of decoherence and a two-qubit gate. For the IBM Kingston processor, (α, β, γ) = (0.089, 0.197, 0.714), so two-qubit gates dominate. To use another device, build a `Hardware` object in [`resources.py`](resources.py) with its error rates and coherence times.

## What is inside

| File | Contents |
|---|---|
| `ansatzes_unified.py` | The 19 circuits of [Sim et al. (2019)](https://doi.org/10.1002/qute.201900070), for any number of qubits and layers. Two small differences with the original are listed at the top of the file |
| `metrics.py` | Expressibility, trainability and the three Hamiltonians of the paper |
| `resources.py` | Resource counts, hardware-based cost and Pareto fronts |
| `reproduce.py` | Runs the 4-qubit study and draws the figure |
| `vqe_analysis.ipynb` | The same study step by step |
| `tests/` | Checks against values published in the paper |

Run the tests with `pip install -r requirements-dev.txt` and `pytest`.

## Scope

- All simulations are noiseless. Hardware errors enter only through the cost.
- Resources are counted before compiling to a device, so routing overhead is not included.
- The metrics are sampled estimates. Circuits that are nearly tied can enter or leave a front from one seed to another.
- Expressibility has a ceiling set by the number of samples. With 10,000 pairs, perfectly random states score about 2.7 ± 0.1, so circuits above about 2.6 cannot be ranked.
- The cost weights and the reference values in the tests come from the journal version. The first arXiv version (v1) weights the three counts equally and gives a maximum depth of 48 instead of 43, so its fronts are different.
- The repository covers the 4-qubit study. The synthetic circuits and the VQE scaling study up to 14 qubits are described in the paper, not here (the second one only in the journal version).

## Cite

```bibtex
@article{sanz2026efficiently,
  title   = {Efficiently Architecting {VQAs}: Expressibility--Trainability--Resources {Pareto}-Optimality},
  author  = {Sanz, Rodrigo M. and Angl{\'e}s-Castillo, Andreu and Alarc{\'o}n, Eduard and Almud{\'e}ver, Carmen G.},
  journal = {IEEE Transactions on Quantum Engineering},
  volume  = {7},
  pages   = {3104517},
  year    = {2026},
  doi     = {10.1109/TQE.2026.3721256}
}
```

Released under the [MIT License](LICENSE).
