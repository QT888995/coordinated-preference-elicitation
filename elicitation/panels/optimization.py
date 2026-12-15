from collections import Counter
from fractions import Fraction as F

import numpy as np

from .counts import compositions, states, verify_count_law
from .solver import certify


def optimize(p, m, r, fees, limits, capacity, reserve=None, premium=F(0), alpha=None):
    fees = tuple(map(F, fees))
    limits = tuple(map(int, limits))
    premium = F(premium)
    assert (
        len(fees) == len(limits) == p and min(fees) > 0 and all((0 <= x <= m for x in limits))
    )
    assert all(((4 * x).denominator == 1 for x in fees + (premium,)))
    actions, counts, loads, ae, rhs = states(p, m, r)
    activation = (loads > 0).sum(1)
    keep = np.flatnonzero((loads <= np.array(limits)).all(1) & (activation <= capacity))
    c4 = (loads[keep] > 0) @ np.array([int(4 * x) for x in fees], dtype=np.int64)
    if reserve is not None:
        c4 = c4 + int(4 * premium) * np.maximum(activation[keep] - reserve, 0)
    au = None
    bu = None
    if alpha is not None:
        assert reserve is not None and 0 <= F(alpha) <= 1
        au = (activation[keep] > reserve).astype(np.int64)[None, :]
        bu = [F(alpha)]
    result = certify(c4.tolist(), ae[:, keep], rhs, au, bu)
    result.pop("seconds", None)
    result.update(
        p=p,
        m=m,
        r=r,
        action_count=len(actions),
        enumerated_states=len(counts),
        allowed_states=len(keep),
        fees=list(map(str, fees)),
        limits=list(limits),
        capacity_budget=capacity,
        reserve=reserve,
        premium=str(premium),
        alpha=None if alpha is None else str(F(alpha)),
    )
    if result["status"] == "optimal":
        indices = keep[result.pop("support")]
        support = counts[indices]
        ps = list(map(F, result["probabilities"]))
        verify_count_law(support, ps, m, len(actions))
        ws = loads[indices]
        assert (ws <= np.array(limits)).all() and max((ws > 0).sum(1)) <= capacity
        result["counts"] = support.tolist()
        result["value"] = str(F(result["value"]) / 4)
        hist = Counter()
        cost = F(0)
        for w, prob in zip(ws, ps):
            a = int(sum(w > 0))
            hist[a] += prob
            cost += prob * sum((f for f, z in zip(fees, w) if z > 0))
        result.update(
            expected_fee=str(cost),
            expected_active=str(sum((a * prob for a, prob in hist.items()))),
            active_distribution={str(a): str(prob) for a, prob in sorted(hist.items())},
            hard_capacity=max(hist),
            personal_maximum=ws.max(0).tolist(),
            certified_overlap_and_query_margins=True,
        )
    return result


def symmetric_workload_baseline(p, m, r, fees, limits, capacity):
    assert r in (1, p - 1)
    fees = tuple(map(F, fees))
    common = min(limits)
    occ = sorted({tuple(sorted(n)) for n in compositions(m, p)})
    kept = []
    for n in occ:
        w = n if r == 1 else tuple((m - x for x in n))
        if max(w) <= common and sum((x > 0 for x in w)) <= capacity:
            kept.append(n)
    ae = np.array(
        [[1] * len(kept), [sum((x * (x - 1) for x in n)) for n in kept]], dtype=np.int64
    )
    costs = [F(sum(((x if r == 1 else m - x) > 0 for x in n)), p) * sum(fees) for n in kept]
    result = certify(costs, ae, [F(1), F(m * (m - 1), p)])
    result.pop("seconds", None)
    if result["status"] == "optimal":
        result["occupancies"] = [list(kept[j]) for j in result.pop("support")]
    return result
