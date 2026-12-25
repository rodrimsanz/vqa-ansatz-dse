"""Evaluate the 57 circuits of the paper (19 ansatzes, L = 1, 2, 3) on 4 qubits.

    python reproduce.py            # paper settings, a few minutes
    python reproduce.py --quick    # fewer samples, for a first look

Writes results/metrics_n4.csv and results/pareto_n4.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ansatzes_unified as A
from metrics import expressibility, tfim, trainability
from resources import count_resources, normalized_cost, pareto_mask

INK, CORAL = "#1c1c1c", "#f06b54"
LAYER_COLORS = {1: "#e9b85c", 2: "#8492c6", 3: "#9cc4cc"}
BUDGETS = {"No cost limit": (1.0, CORAL), "Cost ≤ 0.20": (0.2, "#4a5aa8"), "Cost ≤ 0.10": (0.1, "#3f7d5a")}


def evaluate(n=4, layers=(1, 2, 3), hamiltonian=None, n_pairs=10_000,
             n_samples=3_000, n_trials=5, seed=42, verbose=True) -> pd.DataFrame:
    """One row per circuit: both metrics (mean and std over trials), counts and cost."""
    hamiltonian = tfim(n) if hamiltonian is None else hamiltonian
    rng = np.random.default_rng(seed)
    rows, resources = [], []

    for L in layers:
        A.configure(n, L, output_mode="state")
        state_circuits = A.get_circuits()
        expr = [
            [expressibility(c, n, A.n_params(k, n, L), rng, n_pairs) for _ in range(n_trials)]
            for k, c in enumerate(state_circuits, start=1)
        ]

        A.configure(n, L, output_mode="expval")
        A.H = hamiltonian
        for k, circuit in enumerate(A.get_circuits(), start=1):
            size = A.n_params(k, n, L)
            train = [trainability(circuit, size, rng, n_samples) for _ in range(n_trials)]
            r = count_resources(circuit, size)
            resources.append(r)
            rows.append({
                "circuit": f"A{k:02d}-L{L}", "ansatz": k, "layers": L,
                "expressibility": np.mean(expr[k - 1]), "expressibility_std": np.std(expr[k - 1]),
                "trainability": np.mean(train), "trainability_std": np.std(train),
                "n_params": r.n_params, "depth": r.depth, "n_2q": r.n_2q, "n_1q": r.n_1q,
            })
        if verbose:
            print(f"L = {L} done")

    df = pd.DataFrame(rows).set_index("circuit")
    df["cost"] = normalized_cost(resources)
    df["score"] = df.expressibility * df.trainability
    return df


def pareto_front(df: pd.DataFrame, max_cost: float = 1.0) -> pd.DataFrame:
    """Best expressibility-trainability trade-offs among circuits within a cost budget."""
    allowed = df[df.cost <= max_cost + 1e-12]
    front = allowed[pareto_mask(allowed.expressibility, allowed.trainability)]
    return front.sort_values("trainability")


def plot_pareto(df: pd.DataFrame, ax=None):
    """Expressibility against trainability, with one front per cost budget."""
    ax = ax or plt.subplots(figsize=(8, 5.2), layout="constrained")[1]
    for L, group in df.groupby("layers"):
        ax.scatter(group.trainability, group.expressibility, s=46, zorder=3,
                   color=LAYER_COLORS.get(L, "white"), edgecolor=INK, linewidth=1.1, label=f"L = {L}")
    for (label, (budget, color)), style in zip(BUDGETS.items(), ("-", "--", ":")):
        front = pareto_front(df, budget)
        ax.plot(front.trainability, front.expressibility, style, color=color, lw=2.2, zorder=2, label=label)
    labels = {"A10-L1": (7, 7), "A12-L3": (8, 7), "A08-L1": (8, 7), "A04-L1": (-12, -20), "A01-L1": (7, 7)}
    for name, offset in labels.items():
        if name in df.index:
            ax.annotate(name, (df.trainability[name], df.expressibility[name]),
                        xytext=offset, textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Trainability (mean gradient variance)")
    ax.set_ylabel(r"Expressibility, $-\log_{10} D_{KL}$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    return ax


def main():
    parser = argparse.ArgumentParser(description="Reproduce the 4-qubit study of the paper.")
    parser.add_argument("--quick", action="store_true", help="fewer samples and a single trial")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    settings = {"n_pairs": 2_000, "n_samples": 300, "n_trials": 1} if args.quick else {}
    df = evaluate(**settings)

    args.out.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(args.out / "metrics_n4.csv")
    plot_pareto(df).figure.savefig(args.out / "pareto_n4.png", dpi=180)

    for label, (budget, _) in BUDGETS.items():
        print(f"\n{label}: {', '.join(pareto_front(df, budget).index)}")
    print("\nBest expressibility x trainability:")
    print(df.nlargest(5, "score")[["score", "cost", "n_2q", "depth", "n_params"]].round(3))


if __name__ == "__main__":
    main()
