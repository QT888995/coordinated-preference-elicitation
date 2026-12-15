from collections import Counter
from fractions import Fraction as F

import numpy as np

from .reference import q2


def fee_moments(degree, fees):
    by_degree = Counter()
    for d, w in zip(degree, fees):
        by_degree[int(d)] += int(w)
    independent = sum((F(w, 2) * (1 - F(1, 1 << d)) for d, w in by_degree.items()))
    lower = sum((F(w, 2) * q2(d) for d, w in by_degree.items()))
    return (independent, lower)


def catalog_cost(record, independent):
    return independent if record["method"] == "independent" else F(record["expected_fee"])


def input_costs(path, n, scenario):
    with np.load(path) as z:
        degree = np.bincount(z["edges"].ravel(), minlength=n)
        fees = np.full(n, 2, dtype=np.int64) if scenario == "unit" else z["fee_units"]
        return fee_moments(degree, fees)
