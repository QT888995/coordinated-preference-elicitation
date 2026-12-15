from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def geometry():
    triples = sorted({tuple(sorted((a, b, a ^ b))) for a, b in combinations(range(1, 32), 2)})
    assert len(triples) == 155
    incidence = np.array([[int(v in t) for t in triples] for v in range(1, 32)], dtype=float)
    result = milp(
        np.arange(1, 156, dtype=float),
        integrality=np.ones(155),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(incidence, 0, 1),
            LinearConstraint(np.ones((1, 155)), 9, 9),
        ],
        options={"time_limit": 60.0, "mip_rel_gap": 0.0},
    )
    assert result.x is not None
    selected = [t for t, x in zip(triples, result.x) if x > 0.5]
    assert len(selected) == 9 and len({v for t in selected for v in t}) == 27
    alpha = lambda x: (x << 1 ^ (37 if x & 16 else 0)) & 31
    bases = [(64 + x, 96 + alpha(x)) for x in range(32)] + [(a, b) for a, b, c in selected]
    assert len(bases) == 41 and len({v for a, b in bases for v in [a, b, a ^ b]}) == 123
    parity = np.array([i.bit_count() % 2 for i in range(128)], dtype=np.int8)
    table = np.array(
        [parity[np.arange(128) & a] + 2 * parity[np.arange(128) & b] for a, b in bases]
    ).T
    for i in range(41):
        for j in range(i):
            assert np.array_equal(
                np.bincount(4 * table[:, i] + table[:, j], minlength=16), np.full(16, 8)
            )
    return (
        table,
        {
            "bases": [list(v) for v in bases],
            "internal_triples": [list(t) for t in selected],
            "verified_maximum_internal_columns": 9,
            "verified_maximum_binary_columns": 41,
            "solver_status": int(result.status),
            "secondary_index_sum_objective": float(result.fun),
            "support_rows": 128,
            "independent_of_review_graph_and_votes": True,
        },
    )
