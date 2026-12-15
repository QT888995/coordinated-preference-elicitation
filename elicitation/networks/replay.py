from collections import Counter
from fractions import Fraction as F

import numpy as np

from elicitation.paths import OUTPUT, seed_for, write

from .costs import fee_moments
from .evaluation import evaluate
from .reference import independent_cap
from .registry import configure_exact_serialization, load_case, records, registry
from .search import CompactDesign

METHODS = ("independent", "random", "degree_greedy", "fee_greedy", "graph_aware", "degree3_xor")


def replay_case(row, output):
    edges, degree, weights = load_case(row)
    n = len(degree)
    d = CompactDesign(edges, n)
    cap0 = independent_cap(n, edges)
    mean0 = sum((v * (1 - F(1, 1 << k)) for k, v in Counter(map(int, degree)).items()))
    original = {(r["seed"], r["fee_scenario"], r["method"]): r for _, r in records(row["id"])}
    assert len(original) == 24
    result = []
    folder = output / row["id"]
    folder.mkdir()
    for seed in (3, 4):
        rng = np.random.default_rng(np.random.SeedSequence([seed_for(seed), n, d.m]))
        codes = rng.choice(np.arange(1, d.N, dtype=np.uint32), d.m, replace=False)
        flips = rng.integers(0, 2, d.m, dtype=np.int8)
        initial = d.certify(codes, flips)
        for fee_name in ["unit", "fixed_hash_fee"]:
            fees = np.full(n, 2, dtype=np.int64) if fee_name == "unit" else weights
            for method in METHODS:
                if method == "independent":
                    cap, mean, cost, proposals, maximum = (
                        cap0,
                        mean0,
                        fee_moments(degree, fees)[0],
                        0,
                        None,
                    )
                else:
                    cap, mean, cost, proposals, maximum = evaluate(
                        d, row, seed, method, fee_name, fees, codes, flips, initial, folder
                    )
                ref = original[seed, fee_name, method]
                result.append(
                    dict(
                        case=row["id"],
                        seed=seed,
                        method=method,
                        fee_scenario=fee_name,
                        queries=d.m,
                        hard_capacity=cap,
                        expected_active=str(mean),
                        expected_fee=str(cost),
                        proposals=proposals,
                        personal_maximum_if_small_enumerated=maximum,
                        reference_capacity=ref["hard_capacity"],
                        reference_expected_fee=ref["expected_fee"],
                        same_reference_resources=cap == ref["hard_capacity"]
                        and float(cost) == ref["expected_fee"]
                        and (float(mean) == ref["expected_contacts"]),
                    )
                )
                write(folder / "records.json", result)
    return result


def run(case, all_cases=False):
    configure_exact_serialization()
    jobs = [r for r in registry() if all_cases or r["id"] == case]
    if not jobs:
        raise ValueError(f"Unknown case {case}")
    count = matches = 0
    for row in jobs:
        results = replay_case(row, OUTPUT)
        count += len(results)
        matches += sum((r["same_reference_resources"] for r in results))
        print(row["id"], count, matches, flush=True)
    report = dict(cases=len(jobs), certified_records=count, reference_matches=matches)
    write(OUTPUT / "report.json", report)
