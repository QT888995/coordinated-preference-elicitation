import json
from fractions import Fraction as F
from itertools import product

import numpy as np

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import seed_for

from .counts import states
from .optimization import optimize
from .sampling import full_lift, sample
from .solver import certify


def route_lp(p, m, r, fees, limits, capacity):
    actions = states(p, m, r)[0]
    k = len(actions)
    routes = np.array(list(product(range(k), repeat=m)), dtype=np.int64)
    load = np.zeros((len(routes), p), dtype=np.int64)
    for j, route in enumerate(routes):
        for a in route:
            for v in actions[a]:
                load[j, v] += 1
    keep = (load <= limits).all(1) & ((load > 0).sum(1) <= capacity)
    routes = routes[keep]
    load = load[keep]
    rows = [np.ones(len(routes), dtype=np.int64)]
    rhs = [F(1)]
    for t in range(m):
        for a in range(k - 1):
            rows.append((routes[:, t] == a).astype(np.int64))
            rhs.append(F(1, k))
        for u in range(t):
            for a in range(k - 1):
                for b in range(k - 1):
                    rows.append(((routes[:, t] == a) & (routes[:, u] == b)).astype(np.int64))
                    rhs.append(F(1, k * k))
    costs = [sum((F(c) for c, w in zip(fees, x) if w)) for x in load]
    result = certify(costs, np.array(rows, dtype=np.int64), rhs)
    result.pop("seconds", None)
    return result


def main():
    rows = []
    for p in [2, 3]:
        for m in [2, 3, 4]:
            for r in sorted({1, p - 1}):
                fees = [F(1, 2), 2] if p == 2 else [F(1, 2), 1, 2]
                l0 = -(-(m * r + p - r) // p)
                for limits in [[m] * p, [l0] + [m] * (p - 1)]:
                    for b in range(1, p + 1):
                        reduced = optimize(p, m, r, fees, limits, b)
                        full = route_lp(p, m, r, fees, limits, b)
                        assert full["status"] == reduced["status"]
                        if full["status"] == "optimal":
                            assert full["value"] == reduced["value"]
                            routes, ps = full_lift(reduced)
                            k = len(states(p, m, r)[0])
                            for t in range(m):
                                for a in range(k):
                                    assert sum(
                                        (
                                            prob
                                            for route, prob in zip(routes, ps)
                                            if route[t] == a
                                        )
                                    ) == F(1, k)
                                for u in range(t):
                                    for a in range(k):
                                        for z in range(k):
                                            assert sum(
                                                (
                                                    prob
                                                    for route, prob in zip(routes, ps)
                                                    if route[t] == a and route[u] == z
                                                )
                                            ) == F(1, k * k)
                            for seed in [seed_for(4), seed_for(5)]:
                                rng = np.random.default_rng(seed)
                                for _ in range(200):
                                    actual = sample(reduced, rng)
                                    w = [sum((v in a for a in actual)) for v in range(p)]
                                    assert sum((z > 0 for z in w)) <= b and all(
                                        (z <= cap for z, cap in zip(w, limits))
                                    )
                        rows.append(
                            {
                                "p": p,
                                "m": m,
                                "r": r,
                                "fees": list(map(str, fees)),
                                "limits": limits,
                                "capacity": b,
                                "status": full["status"],
                                "value": full.get("value"),
                                "full_route_certificate": full,
                                "count_certificate": reduced,
                            }
                        )
    for r, expected in [(1, F(7, 6)), (2, F(7, 3))]:
        boundary = optimize(3, 1, r, [F(1, 2), 1, 2], [1] * 3, r)
        assert boundary["status"] == "optimal" and F(boundary["value"]) == expected
    a = [(0, 1), (2, 3)]
    b = [(0, 2), (1, 3)]
    assert [sum((v in x for x in a)) for v in range(5)] == [
        sum((v in x for x in b)) for v in range(5)
    ]
    assert sorted(a) != sorted(b)
    report = {
        "passed": True,
        "full_route_cells": len(rows),
        "single_task_boundaries_checked": 2,
        "all_optima_or_infeasibility_match": True,
        "all_small_lifts_have_exact_one_and_two_task_tables": True,
        "heterogeneous_fee_and_identity_limit_checks": True,
        "load_only_multisubset_counterexample": {"a": a, "b": b},
        "rows": rows,
        "new_formal_performance_measurement": False,
    }
    (BASE / "results/panel_design_minimal_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))
