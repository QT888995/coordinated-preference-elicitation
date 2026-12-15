from fractions import Fraction as F

import numpy as np

from elicitation.paths import seed_for

from .affine import route
from .registry import law_name


def evaluate(d, row, seed, method, fee_name, fees, codes, flips, initial, out):
    n = d.n
    edges = d.edges
    proposals = 0
    maximum = None
    cc, ff = (codes.copy(), flips.copy())
    counts, inactive = initial
    if method != "random":
        cc, ff, counts, inactive, info = d.optimize(
            codes,
            flips,
            initial,
            method,
            fees,
            seed_for(seed),
            seconds=10.0,
            proposals=2048 if row["trace"] else 512,
            checkpoints=(32, 128, 512, 2048) if row["trace"] else (),
        )
        proposals = info["proposals"]
    checked = d.certify(cc, ff)
    assert np.array_equal(checked[0], counts) and np.array_equal(checked[1], inactive)
    weighted = d.certify(cc, ff, weights=fees)[1]
    contacts = n - inactive
    fee_units = int(fees.sum()) - weighted
    cap = int(contacts.max())
    mean = F(int(contacts.sum()), d.N)
    cost = F(int(fee_units.sum()), 2 * d.N)
    assert cost == F(d.N * int(fees.sum()) - int(counts @ fees), 2 * d.N)
    assert len(set(map(int, cc))) == d.m and 0 < int(cc.min()) <= int(cc.max()) < d.N
    if d.m <= 128:
        bits = np.array([route(cc, ff, s) for s in range(d.N)], dtype=np.int64)
        signs = 2 * bits - 1
        assert not np.any(signs.sum(0)) and np.array_equal(
            signs.T @ signs, d.N * np.eye(d.m, dtype=np.int64)
        )
        loads = np.zeros((d.N, n), dtype=np.int64)
        for e, (u, v) in enumerate(edges):
            loads[:, u] += 1 - bits[:, e]
            loads[:, v] += bits[:, e]
        assert np.array_equal((loads > 0).sum(1), contacts)
        maximum = loads.max(0).tolist()
    np.savez_compressed(
        out / law_name(seed, fee_name, method),
        codes=cc,
        flips=ff,
        contacts=contacts,
        fee_half_units=fee_units,
    )
    return (cap, mean, cost, proposals, maximum)
