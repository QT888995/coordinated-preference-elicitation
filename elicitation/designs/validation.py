from fractions import Fraction

import numpy as np

from .arrays import choices, loads


def certify(table, ids, columns, permutations):
    omitted = choices(table, columns, permutations)
    n = len(table)
    onehot = np.eye(4, dtype=np.int16)[omitted].reshape(n, -1)
    expected = np.full((128, 128), n // 16, dtype=np.int16)
    for t in range(32):
        expected[4 * t : 4 * t + 4, 4 * t : 4 * t + 4] = n // 4 * np.eye(4, dtype=np.int16)
    assert np.array_equal(onehot.T @ onehot, expected)
    contacts = np.count_nonzero(loads(omitted, ids), axis=1)
    return {
        "columns": columns.tolist(),
        "permutations": permutations.tolist(),
        "support_size": n,
        "capacity": int(contacts.max()),
        "mean_contacts_exact": str(Fraction(int(contacts.sum()), n)),
        "contacts_by_route": contacts.tolist(),
        "categorical_moments_exact": True,
    }


def multiply(a, b):
    value = 0
    for bit in range(2):
        if b & 1 << bit:
            value ^= a << bit
    return value ^ 7 if value & 4 else value


def binary_table(bases):
    used = [v for a, b in bases for v in [a, b, a ^ b]]
    assert len(used) == len(set(used)) and all((0 < v < 128 for v in used))
    return np.array(
        [
            [(state & a).bit_count() % 2 + 2 * ((state & b).bit_count() % 2) for a, b in bases]
            for state in range(128)
        ],
        dtype=np.int64,
    )
