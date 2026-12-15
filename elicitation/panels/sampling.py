from fractions import Fraction as F
from math import factorial

import numpy as np

from .counts import states


def multiset_routes(n):
    n = list(map(int, n))
    m = sum(n)

    def visit(prefix):
        if len(prefix) == m:
            yield tuple(prefix)
            return
        for a, remaining in enumerate(n):
            if remaining:
                n[a] -= 1
                yield from visit(prefix + [a])
                n[a] += 1

    yield from visit([])


def full_lift(law):
    routes = []
    ps = []
    for n, weight in zip(law["counts"], map(F, law["probabilities"])):
        denominator = factorial(law["m"])
        for x in n:
            denominator //= factorial(x)
        current = list(multiset_routes(n))
        assert len(current) == denominator
        routes.extend(current)
        ps.extend([weight / denominator] * denominator)
    assert len(routes) == len(set(routes)) and sum(ps) == 1
    return (np.array(routes, dtype=np.int16), ps)


def sample(law, rng):
    j = int(rng.choice(len(law["counts"]), p=[float(F(x)) for x in law["probabilities"]]))
    types = rng.permutation(np.repeat(np.arange(law["action_count"]), law["counts"][j]))
    return tuple((states(law["p"], law["m"], law["r"])[0][a] for a in types))
