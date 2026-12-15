import unittest
from fractions import Fraction as F

import numpy as np

from elicitation.networks.affine import route, seed_solutions
from elicitation.networks.costs import catalog_cost, fee_moments
from elicitation.networks.reference import Design, independent_cap
from elicitation.networks.screening import decide
from elicitation.networks.search import CompactDesign


def audit_reference():
    for k in range(1, 7):
        rng = np.random.default_rng(200 + k)
        for _ in range(20):
            rows = [(int(rng.integers(1, 1 << k)), int(rng.integers(2))) for j in range(5)]
            actual = sorted(map(int, seed_solutions(rows, k)))
            expected = [
                s for s in range(1 << k) if all(((s & c).bit_count() & 1 == b for c, b in rows))
            ]
            assert actual == expected
    edges = np.array([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=np.int32)
    d = Design(edges, 4)
    c = np.array([1, 2, 3, 4], dtype=np.uint32)
    f = np.array([0, 1, 0, 1], dtype=np.int8)
    sets, counts = d.certify(c, f)
    bits = np.array([route(c, f, s) for s in range(d.N)])
    a = 2 * bits - 1
    assert np.array_equal(a.sum(0), np.zeros(4)) and np.array_equal(a.T @ a, d.N * np.eye(4))
    active = np.array([len(set(edges[np.arange(4), r])) for r in bits])
    assert np.array_equal(4 - counts, active)
    c2, f2, sets2, inactive2, _ = d.optimize(
        c, f, (sets, counts), "graph_aware", np.ones(4, dtype=int), 3, proposals=100
    )
    other = d.certify(c2, f2)
    assert np.array_equal(other[1], inactive2)
    assert independent_cap(4, edges) == 4
    fees = np.array([1, 2, 4, 1])
    c2, f2, sets2, inactive2, _ = d.optimize(
        c, f, (sets, counts), "fee_greedy", fees, 3, proposals=100
    )
    actual = np.array(
        [sum(fees[list(set(edges[np.arange(4), route(c2, f2, s)]))]) / 2 for s in range(d.N)]
    )
    expected = sum((int(v) * (1 - len(ss) / d.N) / 2 for v, ss in zip(fees, sets2)))
    assert actual.mean() == expected
    return {
        "passed": True,
        "affine_systems_exhaustively_checked": 120,
        "complete_small_seed_distribution_checked": True,
        "incremental_updates_match_rebuild": True,
        "half_unit_fee_enumeration_matches": True,
    }


def selfcheck():
    rng = np.random.default_rng(20_261_203)
    cases = 0
    for n in range(2, 9):
        for extra in range(5):
            edges = [(i, (i + 1) % n) for i in range(n)]
            for _ in range(extra):
                u, v = rng.choice(n, 2, replace=False)
                edges.append((int(u), int(v)))
            edges = np.array(edges, dtype=np.int32)
            d = CompactDesign(edges, n)
            old = Design(edges, n)
            codes = rng.choice(np.arange(1, d.N, dtype=np.uint32), d.m, replace=False)
            flips = rng.integers(0, 2, d.m, dtype=np.int8)
            sets, hist = old.certify(codes, flips)
            counts, actual = d.certify(codes, flips)
            assert np.array_equal(counts, [len(s) for s in sets]) and np.array_equal(
                actual, hist
            )
            fees = rng.choice(np.array([1, 2, 4], dtype=np.int64), n)
            _, weighted = d.certify(codes, flips, fees)
            expected = np.zeros(d.N, dtype=np.int64)
            for w, s in zip(fees, sets):
                expected[s] += w
            assert np.array_equal(weighted, expected)
            for method in ["degree_greedy", "fee_greedy", "graph_aware"]:
                a = old.optimize(
                    codes, flips, (sets, hist), method, fees, 177, seconds=60, proposals=32
                )
                b = d.optimize(
                    codes,
                    flips,
                    (counts, actual),
                    method,
                    fees,
                    177,
                    seconds=60,
                    proposals=32,
                    checkpoints=(8, 32),
                )
                assert (
                    np.array_equal(a[0], b[0])
                    and np.array_equal(a[1], b[1])
                    and np.array_equal(a[3], b[3])
                )
                assert [x["proposals"] for x in b[4]["trace"]] == [8, 32]
            cases += 1
    try:
        d.certify(codes, flips, np.full(n, 0.5))
    except AssertionError:
        pass
    else:
        raise AssertionError("Fractional fees were silently truncated")
    return {
        "passed": True,
        "full_seed_distributions_and_weighted_costs_checked": cases,
        "optimizer_prefixes_identical_to_reference": 3 * cases,
        "fractional_currency_input_rejected": True,
        "representation": "hybrid exact affine-character transform; on-demand changed-vertex seeds",
        "contract_changed": False,
    }


class NetworkTests(unittest.TestCase):
    def test_optimizer(self):
        self.assertTrue(selfcheck()["passed"])
        self.assertTrue(audit_reference()["passed"])

    def test_precision(self):
        value, lower = fee_moments(np.array([1, 2]), np.array([1, 4]))
        self.assertEqual(value, F(7, 4))
        self.assertEqual(lower, value)
        value, _ = fee_moments(np.array([200]), np.array([2]))
        self.assertEqual(float(value), 1)
        self.assertLess(
            catalog_cost({"method": "independent"}, value),
            catalog_cost({"method": "random", "expected_fee": 1.0}, value),
        )

    def test_capacity(self):
        fixture = [
            {"method": "independent", "hard_capacity": 4, "cost_exact": F(7, 2)},
            {"method": "random", "hard_capacity": 3, "cost_exact": F(3)},
        ]
        self.assertEqual(decide(4, 3, F(3), F(4), [], F(0))[0], "infeasible")
        self.assertEqual(decide(3, 3, F(3), F(7, 2), fixture, F(0))[0], "search_required")
        self.assertEqual(
            decide(3, 3, F(3), F(7, 2), fixture, F(0), True)[1]["method"], "random"
        )
