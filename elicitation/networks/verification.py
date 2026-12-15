import numpy as np

from .enumeration import solutions


def low_basis(equations, k):
    mask = (1 << k) - 1
    basis = {}
    for code, bit in equations:
        row = int(code) | int(bit) << k
        while row & mask:
            pivot = (row & mask & -(row & mask)).bit_length() - 1
            if pivot in basis:
                row ^= basis[pivot]
            else:
                basis[pivot] = row
                break
        else:
            if row:
                return None
    return [(row & mask, row >> k) for row in basis.values()]


def check_vector(contacts, incidence, codes, flips, k):
    states = 1 << k
    n = len(incidence)
    residual = n - contacts.astype(np.int64)
    coefficients = np.zeros(states, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    for v, edges in enumerate(incidence):
        basis = low_basis(((codes[e], bit ^ int(flips[e])) for e, bit in edges), k)
        if basis is None:
            continue
        rank = len(basis)
        counts[v] = states >> rank
        if rank > k - rank:
            indices = np.array(solutions(basis, k), dtype=np.int64)
            assert len(indices) == counts[v]
            residual[indices] -= 1
        else:
            chars = np.array([0], dtype=np.int64)
            signs = np.array([1], dtype=np.int64)
            for c, bit in basis:
                chars = np.r_[chars, chars ^ c]
                signs = np.r_[signs, signs * (-1 if bit else 1)]
            coefficients[chars] += signs * counts[v]
    for bit in range(k - 1, -1, -1):
        span = 1 << bit
        view = residual.reshape(-1, 2, span)
        left = view[:, 0, :].copy()
        view[:, 0, :] = left + view[:, 1, :]
        view[:, 1, :] = left - view[:, 1, :]
    assert np.array_equal(residual, coefficients)
    return counts
