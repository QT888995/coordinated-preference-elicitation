from collections import Counter
from fractions import Fraction as F

import numpy as np

from elicitation.paths import DATA, OUTPUT, load_json, write

from .arrays import templates
from .spread import geometry


def capacity_series():
    source = DATA / "designs"
    batches = {
        name: load_json(source / (name + ".json")) for name in ("median", "compact", "binary41")
    }
    assert all((len(v) == 32 for v in batches.values()))
    assert all(
        (a["task_ids"] == b["task_ids"] == c["task_ids"] for a, b, c in zip(*batches.values()))
    )
    expected = load_json(DATA / "benchmarks/capacity_distributions.json")
    assert len(expected) == 32
    peaks = []
    for row in expected:
        family = row["family"]
        group = {"gf4_xor": "median", "binary41": "binary41"}.get(family, "compact")
        capacities = []
        for batch in batches[group]:
            if row["method"] == "independent":
                capacities.append(
                    batches["median"][len(capacities)]["independent_three_capacity"]
                )
                continue
            (law,) = [
                x
                for x in batch["laws"]
                if x.get("family", family) == family
                and x["method"] == row["method"]
                and (x["seed"] in (None, row["start"]))
            ]
            if "contacts_by_route" in law:
                assert max(law["contacts_by_route"]) == law["capacity"]
            capacities.append(law["capacity"])
        assert capacities == row["capacity"]
        peaks.append(
            {k: row[k] for k in ("family", "start", "method")} | {"peak": max(capacities)}
        )
    return peaks


def community():
    batches = load_json(DATA / "designs/community.json")
    lower = []
    for batch in batches:
        counts = Counter((v for panel in batch["panels"] for v in panel))
        bound = F(0)
        for d in counts.values():
            mu = F(3 * d, 4)
            nu = mu**2 + F(3 * d, 16)
            k = int(nu / mu)
            bound += ((2 * k + 1) * mu - nu) / (k * (k + 1))
        lower.append(-(-bound.numerator // bound.denominator))
        assert lower[-1] == batch["pairwise_uniform_capacity_lower"]
        for law in batch["laws"]:
            assert max(law["route_contact_counts"]) == law["capacity"]
    independent = [b["independent_capacity"] for b in batches]
    plans = [
        [
            law["capacity"]
            for b in batches
            for law in b["laws"]
            if law["method"] == "graph_aware" and law["seed"] == seed
        ]
        for seed in [1, 2]
    ]
    assert len(batches) == 64 and all((len(p) == 64 for p in plans))
    return dict(
        independent_sum=sum(independent),
        coordinated_sums=list(map(sum, plans)),
        independent_peak=max(independent),
        coordinated_peaks=list(map(max, plans)),
        peak_lower=max(lower),
        binding_batches=lower.count(max(independent)),
    )


def run():
    arrays, _ = templates()
    binary, _ = geometry()
    assert [v.shape[1] for v in (arrays["gf4"], arrays["binary"], binary)] == [85, 37, 41]
    orders = load_json(DATA / "designs/batch_orders.json")
    count = 0
    for batch in orders:
        for law in batch["laws"]:
            x = law["contacts_by_route"]
            assert (
                max(x) == law["capacity"] and abs(np.mean(x) - law["expected_contacts"]) < 1e-12
            )
            count += 1
    assert len(orders) == 672 and count == 3360
    result = dict(
        multipref=capacity_series(),
        community=community(),
        batch_orders=len(orders),
        assignments=count,
    )
    write(OUTPUT / "staffing.json", result)
    print(result["community"])
