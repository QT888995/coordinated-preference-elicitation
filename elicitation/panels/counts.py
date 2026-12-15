from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np


def compositions(m, k):
    if k == 1:
        yield (m,)
    else:
        for x in range(m + 1):
            for tail in compositions(m - x, k - 1):
                yield ((x,) + tail)


@lru_cache(maxsize=24)
def states(p, m, r):
    assert p >= 2 and m >= 1 and (1 <= r <= p)
    actions = tuple(combinations(range(p), r))
    k = len(actions)
    assert (
        comb(m + k - 1, k - 1) <= 200000
    ), "Enumerated state limit; use the registered small action alphabets."
    counts = np.array(list(compositions(m, k)), dtype=np.int64)
    incidence = np.array([[int(v in a) for v in range(p)] for a in actions], dtype=np.int64)
    loads = counts @ incidence
    rows = [np.ones(len(counts), dtype=np.int64)]
    rhs = [F(1)]
    for a in range(k - 1):
        rows.append(counts[:, a])
        rhs.append(F(m, k))
    if m > 1:
        for a in range(k - 1):
            rows.append(counts[:, a] * (counts[:, a] - 1))
            rhs.append(F(m * (m - 1), k * k))
        for a in range(k - 1):
            for b in range(a + 1, k - 1):
                rows.append(counts[:, a] * counts[:, b])
                rhs.append(F(m * (m - 1), k * k))
    return (actions, counts, loads, np.array(rows, dtype=np.int64), tuple(rhs))


def verify_count_law(counts, probabilities, m, k):
    ps = list(map(F, probabilities))
    assert sum(ps) == 1 and min(ps) > 0
    assert all((sum(map(int, n)) == m for n in counts))
    for a in range(k):
        assert sum((p * int(n[a]) for p, n in zip(ps, counts))) == F(m, k)
        if m > 1:
            for b in range(k):
                value = sum(
                    (p * int(n[a]) * (int(n[b]) - int(a == b)) for p, n in zip(ps, counts))
                )
                assert value == F(m * (m - 1), k * k)
