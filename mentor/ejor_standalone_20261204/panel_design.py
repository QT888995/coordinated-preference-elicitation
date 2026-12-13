"""Identity-preserving task-count LP and uniform multiset-permutation sampler."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations, permutations, product
from collections import Counter
from functools import lru_cache
from math import comb, factorial
import os, json
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
from exact_lp import certify

BASE = Path(__file__).resolve().parent


def compositions(m, k):
    if k == 1:
        yield (m,)
    else:
        for x in range(m + 1):
            for tail in compositions(m - x, k - 1):
                yield (x,) + tail


@lru_cache(maxsize=24)
def states(p, m, r):
    assert p >= 2 and m >= 1 and 1 <= r <= p
    actions = tuple(combinations(range(p), r)); k = len(actions)
    assert comb(m + k - 1, k - 1) <= 200000, 'Enumerated state limit; use the registered small action alphabets.'
    counts = np.array(list(compositions(m, k)), dtype=np.int64)
    incidence = np.array([[int(v in a) for v in range(p)] for a in actions], dtype=np.int64)
    loads = counts @ incidence
    rows = [np.ones(len(counts), dtype=np.int64)]
    rhs = [F(1)]
    for a in range(k - 1):
        rows.append(counts[:, a]); rhs.append(F(m, k))
    if m > 1:
        for a in range(k - 1):
            rows.append(counts[:, a] * (counts[:, a] - 1)); rhs.append(F(m * (m - 1), k * k))
        for a in range(k - 1):
            for b in range(a + 1, k - 1):
                rows.append(counts[:, a] * counts[:, b]); rhs.append(F(m * (m - 1), k * k))
    return actions, counts, loads, np.array(rows, dtype=np.int64), tuple(rhs)


def verify_count_law(counts, probabilities, m, k):
    ps = list(map(F, probabilities)); assert sum(ps) == 1 and min(ps) > 0
    assert all(sum(map(int, n)) == m for n in counts)
    for a in range(k):
        assert sum(p * int(n[a]) for p, n in zip(ps, counts)) == F(m, k)
        if m > 1:
            for b in range(k):
                value = sum(p * int(n[a]) * (int(n[b]) - int(a == b)) for p, n in zip(ps, counts))
                assert value == F(m * (m - 1), k * k)


def optimize(p, m, r, fees, limits, capacity, reserve=None, premium=F(0), alpha=None):
    fees = tuple(map(F, fees)); limits = tuple(map(int, limits)); premium = F(premium)
    assert len(fees) == len(limits) == p and min(fees) > 0 and all(0 <= x <= m for x in limits)
    assert all((4 * x).denominator == 1 for x in fees + (premium,))
    actions, counts, loads, ae, rhs = states(p, m, r)
    activation = (loads > 0).sum(1)
    keep = np.flatnonzero((loads <= np.array(limits)).all(1) & (activation <= capacity))
    c4 = (loads[keep] > 0) @ np.array([int(4 * x) for x in fees], dtype=np.int64)
    if reserve is not None:
        c4 = c4 + int(4 * premium) * np.maximum(activation[keep] - reserve, 0)
    au = None; bu = None
    if alpha is not None:
        assert reserve is not None and 0 <= F(alpha) <= 1
        au = (activation[keep] > reserve).astype(np.int64)[None, :]; bu = [F(alpha)]
    result = certify(c4.tolist(), ae[:, keep], rhs, au, bu)
    result.pop('seconds', None)
    result.update(p=p, m=m, r=r, action_count=len(actions), enumerated_states=len(counts),
                  allowed_states=len(keep), fees=list(map(str, fees)), limits=list(limits),
                  capacity_budget=capacity, reserve=reserve, premium=str(premium),
                  alpha=None if alpha is None else str(F(alpha)))
    if result['status'] == 'optimal':
        indices = keep[result.pop('support')]; support = counts[indices]
        ps = list(map(F, result['probabilities']))
        verify_count_law(support, ps, m, len(actions))
        ws = loads[indices]
        assert (ws <= np.array(limits)).all() and max((ws > 0).sum(1)) <= capacity
        result['counts'] = support.tolist(); result['value'] = str(F(result['value']) / 4)
        hist = Counter(); cost = F(0)
        for w, prob in zip(ws, ps):
            a = int(sum(w > 0)); hist[a] += prob
            cost += prob * sum(f for f, z in zip(fees, w) if z > 0)
        result.update(expected_fee=str(cost), expected_active=str(sum(a * prob for a, prob in hist.items())),
                      active_distribution={str(a): str(prob) for a, prob in sorted(hist.items())},
                      hard_capacity=max(hist), personal_maximum=ws.max(0).tolist(),
                      certified_overlap_and_query_margins=True)
    return result


def symmetric_workload_baseline(p, m, r, fees, limits, capacity):
    """Best reviewer-invariant law for one-query or one-omission designs."""
    assert r in (1, p - 1)
    fees = tuple(map(F, fees)); common = min(limits)
    occ = sorted({tuple(sorted(n)) for n in compositions(m, p)})
    kept = []
    for n in occ:
        w = n if r == 1 else tuple(m - x for x in n)
        if max(w) <= common and sum(x > 0 for x in w) <= capacity:
            kept.append(n)
    ae = np.array([[1] * len(kept), [sum(x * (x - 1) for x in n) for n in kept]], dtype=np.int64)
    costs = [F(sum((x if r == 1 else m - x) > 0 for x in n), p) * sum(fees) for n in kept]
    result = certify(costs, ae, [F(1), F(m * (m - 1), p)])
    result.pop('seconds', None)
    if result['status'] == 'optimal':
        result['occupancies'] = [list(kept[j]) for j in result.pop('support')]
    return result


def multiset_routes(n):
    n = list(map(int, n)); m = sum(n)
    def visit(prefix):
        if len(prefix) == m:
            yield tuple(prefix); return
        for a, remaining in enumerate(n):
            if remaining:
                n[a] -= 1; yield from visit(prefix + [a]); n[a] += 1
    yield from visit([])


def full_lift(law):
    routes = []; ps = []
    for n, weight in zip(law['counts'], map(F, law['probabilities'])):
        denominator = factorial(law['m'])
        for x in n:
            denominator //= factorial(x)
        current = list(multiset_routes(n)); assert len(current) == denominator
        routes.extend(current); ps.extend([weight / denominator] * denominator)
    assert len(routes) == len(set(routes)) and sum(ps) == 1
    return np.array(routes, dtype=np.int16), ps


def sample(law, rng):
    j = int(rng.choice(len(law['counts']), p=[float(F(x)) for x in law['probabilities']]))
    types = rng.permutation(np.repeat(np.arange(law['action_count']), law['counts'][j]))
    return tuple(states(law['p'], law['m'], law['r'])[0][a] for a in types)


if __name__ == '__main__':
    law = optimize(3, 3, 1, [F(1, 2), 1, 2], [3, 3, 3], 3)
    assert law['status'] == 'optimal'
    routes, ps = full_lift(law)
    for t in range(3):
        for a in range(3):
            assert sum(p for route, p in zip(routes, ps) if route[t] == a) == F(1, 3)
        for u in range(t):
            for a in range(3):
                for b in range(3):
                    assert sum(p for route, p in zip(routes, ps) if route[t] == a and route[u] == b) == F(1, 9)
    print(json.dumps({'self_check_passed': True, 'exact_fee': law['value'], 'lifted_routes': len(routes)}))
