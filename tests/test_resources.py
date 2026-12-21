"""Resource counts, cost weights and Pareto logic against the published values."""

import numpy as np
import pytest

import ansatzes_unified as A
from resources import IBM_KINGSTON, count_resources, normalized_cost, pareto_mask


@pytest.fixture(scope="module")
def family():
    """Resources of the 57 circuits studied in the paper."""
    out = {}
    for layers in (1, 2, 3):
        A.configure(4, layers)
        for k, circuit in enumerate(A.get_circuits(), start=1):
            out[f"A{k:02d}-L{layers}"] = count_resources(circuit, A.n_params(k, 4, layers))
    return out


@pytest.fixture(scope="module")
def cost(family):
    return dict(zip(family, normalized_cost(list(family.values()))))


def test_weights_match_the_paper():
    assert IBM_KINGSTON.cost_weights() == pytest.approx((0.0894, 0.1966, 0.7140), abs=1e-4)


def test_most_expensive_circuits(family, cost):
    for name in ("A05-L3", "A06-L3"):
        r = family[name]
        assert (r.n_2q, r.n_params) == (36, 84)
        assert r.depth == 43  # as plotted in Fig. 5
        assert cost[name] == pytest.approx(1.0)
    assert min(cost.values()) >= 0


def test_weakest_correlation_between_counts(family):
    """Fig. 4: parameters against two-qubit gates, just over 0.73 (Spearman)."""
    import pandas as pd
    counts = pd.DataFrame([(r.n_params, r.depth, r.n_2q) for r in family.values()])
    corr = counts.rank().corr().to_numpy()
    assert corr.min() == corr[0, 2]
    assert corr.min() == pytest.approx(0.73, abs=0.005)


def test_cost_budgets_match_table_4(cost):
    within_10 = ["A08-L1", "A04-L1", "A01-L3", "A01-L2", "A01-L1"]
    within_20 = ["A11-L2", "A12-L2", "A17-L2", "A04-L2", "A19-L1", "A15-L1", "A10-L1"]
    # On the unconstrained front, but absent from the 20 % one: they must cost more.
    above_20 = ["A08-L2", "A14-L1", "A13-L1", "A15-L2", "A10-L2"]
    assert all(cost[c] <= 0.10 for c in within_10)
    assert all(0.10 < cost[c] <= 0.20 for c in within_20)
    assert all(cost[c] > 0.20 for c in above_20)


def test_cost_tracks_infidelity(family, cost):
    """Appendix B reports a Pearson correlation of 0.998."""
    infidelity = [1 - IBM_KINGSTON.fidelity(r) for r in family.values()]
    assert np.corrcoef(list(cost.values()), infidelity)[0, 1] > 0.995


def test_pareto_mask():
    x = np.array([0, 1, 2, 1, 2])
    y = np.array([2, 1, 0, 0, 0])
    # (1, 0) is dominated; the two equal points (2, 0) do not dominate each other.
    assert pareto_mask(x, y).tolist() == [True, True, True, False, True]
    # Minimizing y instead leaves only the cheapest point with the largest x.
    assert pareto_mask(x, -y).tolist() == [False, False, True, False, True]
