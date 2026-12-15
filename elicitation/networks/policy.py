from collections import Counter
from fractions import Fraction as F
from math import ceil

import numpy as np

from elicitation.paths import NETWORKS

from .costs import catalog_cost, fee_moments
from .reference import q2
from .registry import configure_exact_serialization, law_name, load_case, records, registry


def menu(case, start, fee_profile, budget, include_xor=True):
    configure_exact_serialization()
    if start not in (3, 4) or fee_profile not in ("unit", "fixed_hash_fee") or budget < 0:
        raise ValueError("Invalid start, fees or staffing budget")
    row = next((r for r in registry() if r["id"] == case), None)
    if row is None:
        raise ValueError("Unknown case")
    _, degree, weights = load_case(row)
    fees = np.full(row["people"], 2, dtype=np.int64) if fee_profile == "unit" else weights
    independent, lower = fee_moments(degree, fees)
    activation_lower = sum((count * q2(d) for d, count in Counter(map(int, degree)).items()))
    capacity_lower = ceil(activation_lower)
    rows = []
    for directory, record in records(case, include_xor):
        if (
            record["seed"] != start
            or record["fee_scenario"] != fee_profile
            or record["hard_capacity"] > budget
        ):
            continue
        value = catalog_cost(record, independent)
        law = None
        if record["method"] != "independent":
            file = directory / law_name(start, fee_profile, record["method"])
            if not file.exists():
                raise FileNotFoundError(file)
            law = file.relative_to(NETWORKS).as_posix()
        rows.append(
            {
                "method": record["method"],
                "design_start": start,
                "hard_capacity": record["hard_capacity"],
                "expected_fee_exact": str(value),
                "law_file": law,
            }
        )
    chosen = (
        min(rows, key=lambda r: (F(r["expected_fee_exact"]), r["hard_capacity"], r["method"]))
        if rows
        else None
    )
    return {
        "status": "feasible_catalog_policy"
        if chosen
        else "certified_capacity_infeasible"
        if capacity_lower > budget
        else "catalog_empty",
        "case": case,
        "staffing_budget": budget,
        "fee_profile": fee_profile,
        "chosen": chosen,
        "all_feasible_candidates": rows,
        "activation_lower_bound": str(activation_lower),
        "capacity_lower_bound": capacity_lower,
        "fee_lower_bound": str(lower),
        "independent_expected_fee": str(independent),
        "selection_uses_opinions": False,
        "draw_route_seed_after_selection": True,
        "catalog_empty_is_not_global_infeasibility": True,
    }
