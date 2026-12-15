import sys
from fractions import Fraction

import numpy as np

from elicitation.paths import NETWORKS, load_json, sha


def configure_exact_serialization():
    sys.set_int_max_str_digits(10000)
    value = Fraction(1, 1 << 19949)
    assert Fraction(str(value)) == value


def registry():
    return load_json(NETWORKS / "inputs/case_registry.json")["cases"]


def load_case(row):
    path = NETWORKS / row["input"]
    if sha(path) != row["sha256"]:
        raise ValueError(row["id"])
    with np.load(path, allow_pickle=False) as data:
        edges = data["edges"]
        n = len(data["source_person_ids"])
        fees = data["fee_units"]
    assert edges.shape == (row["queries"], 2) and n == row["people"]
    degree = np.bincount(edges.ravel(), minlength=n)
    assert len(degree) == n and 0 < degree.min() <= degree.max() <= 19949
    assert fees.shape == (n,) and np.issubdtype(fees.dtype, np.integer) and (fees.min() > 0)
    return (edges, degree, fees)


def records(case, include_xor=True):
    for suffix in ["", "__degree3"] if include_xor else [""]:
        directory = NETWORKS / "results" / (case + suffix)
        items = load_json(directory / "result.json")
        assert items["status"] == "complete"
        for item in items["records"]:
            yield (directory, item)


def law_name(seed, fee, method):
    return f"start_{seed}_{fee}_{method}.npz"
