from itertools import combinations

import numpy as np


def spaces(k):
    result = []
    for pivots in combinations(range(6), k):
        free = [
            (i, j) for i, p in enumerate(pivots) for j in range(p + 1, 6) if j not in pivots
        ]
        for value in range(1 << len(free)):
            rows = [1 << p for p in pivots]
            for bit, (i, j) in enumerate(free):
                rows[i] |= (value >> bit & 1) << j
            result.append(tuple(rows))
    result.sort()
    assert len(result) == len(set(result)) == [1, 63, 651, 1395][k]
    return result


def span(basis):
    points = {0}
    for row in basis:
        points |= {p ^ row for p in points}
    return points


def hash_table(bases):
    k = len(bases[0])
    tags = np.zeros((len(bases), 64), dtype=np.int8)
    parity = np.array([i.bit_count() % 2 for i in range(64)], dtype=np.int8)
    for j in range(k):
        codes = np.array([b[j] for b in bases])
        tags |= parity[codes[:, None] & np.arange(64)] << j
    assert all(
        (
            np.array_equal(np.bincount(row, minlength=1 << k), np.full(1 << k, 64 >> k))
            for row in tags
        )
    )
    return tags


def maxima(costs, tags, k):
    result = np.full((len(tags), 1 << k), -1, dtype=np.int16)
    np.maximum.at(
        result, (np.arange(len(tags))[:, None], tags), np.broadcast_to(costs, tags.shape)
    )
    assert result.min() > 0
    return result


def permutation(a, b):
    left = sorted(range(len(a)), key=lambda s: (int(a[s]), s))
    right = sorted(range(len(b)), key=lambda s: (int(b[s]), s))[::-1]
    result = [None] * len(a)
    for s, t in zip(left, right):
        result[s] = t
    return result


def selection_key(c):
    return (
        c["joint_cap"],
        c["support_size"],
        c["center_role"],
        tuple(c["H_basis"]),
        tuple(c["K_basis"]),
        tuple(c["mapping"]),
    )


def sample_source_routes(design, rng):
    hb, kb, pi = (design["H_basis"], design["K_basis"], design["mapping"])

    def tag(u, basis):
        return sum(((row & u).bit_count() % 2 << j for j, row in enumerate(basis)))

    s = int(rng.integers(1 << design["k"]))
    first = [u for u in range(64) if tag(u, hb) == s]
    second = [v for v in range(64) if tag(v, kb) == pi[s]]
    u = first[int(rng.integers(len(first)))]
    v = second[int(rng.integers(len(second)))]
    return (u, v) if design["center_role"] == "expert" else (v, u)
