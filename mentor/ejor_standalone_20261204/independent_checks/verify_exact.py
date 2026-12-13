"""Exact verifier extracted unchanged from the independent supervisory audit."""
from fractions import Fraction as F
from collections import Counter
import math,numpy as np
COUNTS=Counter()

def verify(cert, c, a, b, u=None, rhs=None):
    c = list(map(F, c)); b = list(map(F, b)); rhs = list(map(F, rhs or []))
    u = np.empty((0, len(c)), dtype=int) if u is None else np.asarray(u, dtype=int)
    a = np.asarray(a, dtype=int)
    if cert['status'] == 'infeasible':
        y = list(map(F, cert['farkas']))
        assert len(y) == len(b) + len(rhs) and all(v >= 0 for v in y[len(b):])
        value = sum(v * w for v, w in zip(b + rhs, y))
        assert value == F(cert['negative_rhs']) < 0
        den = math.lcm(*(v.denominator for v in y))
        matrix = np.vstack((a, u)).astype(object)
        assert all(v >= 0 for v in matrix.T @ np.array([int(v * den) for v in y], dtype=object))
        COUNTS['farkas'] += 1
        return None
    assert cert['status'] == 'optimal'
    support, p = cert['support'], list(map(F, cert['probabilities']))
    assert len(support) == len(set(support)) == len(p) and all(v > 0 for v in p)
    for row, target in zip(a, b):
        assert sum(int(row[j]) * mass for j, mass in zip(support, p)) == target
    for row, target in zip(u, rhs):
        assert sum(int(row[j]) * mass for j, mass in zip(support, p)) <= target
    y = list(map(F, cert['equality_dual'])); z = list(map(F, cert['inequality_dual']))
    assert len(y) == len(b) and len(z) == len(rhs) and all(v <= 0 for v in z)
    den = math.lcm(*(v.denominator for v in c + y + z))
    slack = np.array([int(v * den) for v in c], dtype=object) - a.T.astype(object) @ np.array([int(v * den) for v in y], dtype=object)
    if len(u):
        slack -= u.T.astype(object) @ np.array([int(v * den) for v in z], dtype=object)
    assert all(v >= 0 for v in slack)
    primal = sum(c[j] * mass for j, mass in zip(support, p))
    dual = sum(v * w for v, w in zip(b, y)) + sum(v * w for v, w in zip(rhs, z))
    assert primal == dual == F(cert['value'])
    COUNTS['exact_primal_dual'] += 1
    return support, p
