from fractions import Fraction as F

import numpy as np


def rational(v):
    return F(float(v)).limit_denominator(10**8)


def recover_dual(ae, au, c, result):
    matrix = np.vstack((ae, au))
    guess = [rational(v) for v in np.r_[result.eqlin.marginals, result.ineqlin.marginals]]
    basis = {}
    order = list(np.flatnonzero(result.x > 1e-10)) + list(
        np.flatnonzero(abs(result.lower.marginals) < 1e-07)
    )
    equations = [([F(int(v)) for v in matrix[:, j]], c[j]) for j in dict.fromkeys(order)]
    for i, v in enumerate(result.ineqlin.marginals):
        if abs(v) < 1e-09:
            row = [F(0)] * len(guess)
            row[len(ae) + i] = F(1)
            equations.append((row, F(0)))
    for row, target in equations:
        for p in sorted(basis):
            if row[p]:
                scale = row[p]
                old, oldrhs = basis[p]
                row = [v - scale * w for v, w in zip(row, old)]
                target -= scale * oldrhs
        pivot = next((i for i, v in enumerate(row) if v), None)
        if pivot is None:
            assert target == 0
            continue
        scale = row[pivot]
        basis[pivot] = ([v / scale for v in row], target / scale)
        if len(basis) == len(guess):
            break
    for p in sorted(basis, reverse=True):
        row, target = basis[p]
        guess[p] = target - sum((v * x for i, (v, x) in enumerate(zip(row, guess)) if i != p))
    return (guess[: len(ae)], guess[len(ae) :])
