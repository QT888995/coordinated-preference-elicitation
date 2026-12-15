import json
from fractions import Fraction as F
from math import ceil

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import case_file, write

from .frontiers import FEES, GRID
from .optimization import optimize
from .quotes import minimax_catalog

PRICES = GRID["pricing"]
ALPHAS = list(map(F, PRICES["alpha"]))
PREMIUMS = list(map(F, PRICES["premiums"]))
INTERVALS = [tuple(map(F, row)) for row in PRICES["intervals"]]


def main():
    out = BASE / "results/panel_pricing"
    out.mkdir(exist_ok=True)
    rows = []
    decisions = []
    uncertain = []
    for m, r in PRICES["cases"]:
        l0 = ceil(F(m * r + 5 - r, 5))
        for fee_id in PRICES["fees"]:
            fees = FEES[fee_id]
            for limit_id, limits in [
                ("unrestricted", [m] * 5),
                ("identity", [l0, l0, m, m, m]),
            ]:
                for alpha in ALPHAS:
                    current = []
                    for b in GRID["staffing"]:
                        for premium in PREMIUMS:
                            key = f"m{m}_r{r}_{fee_id}_{limit_id}_b{b}_a{str(alpha).replace('/', '-')}_l{str(premium).replace('/', '-')}"
                            path = case_file(out, key)
                            if path.exists():
                                row = json.loads(path.read_text(encoding="utf-8"))
                            else:
                                row = optimize(
                                    5,
                                    m,
                                    r,
                                    fees,
                                    limits,
                                    5,
                                    reserve=b,
                                    premium=premium,
                                    alpha=alpha,
                                )
                                row.update(case=key, fee_id=fee_id, limit_id=limit_id)
                                if row["status"] == "optimal":
                                    hist = {
                                        int(a): F(p)
                                        for a, p in row["active_distribution"].items()
                                    }
                                    row["expected_overflow"] = str(
                                        sum((max(a - b, 0) * p for a, p in hist.items()))
                                    )
                                    row["overflow_probability"] = str(
                                        sum((p for a, p in hist.items() if a > b))
                                    )
                                    assert F(row["overflow_probability"]) <= alpha
                                write(path, row)
                            rows.append(row)
                            if row["status"] == "optimal":
                                current.append(row)
                    for rho in list(map(F, ["0", "1/4", "1"])):
                        for premium in PREMIUMS:
                            if current:
                                chosen = min(
                                    current,
                                    key=lambda row: (
                                        F(row["expected_fee"])
                                        + premium * F(row["expected_overflow"])
                                        + rho * row["reserve"],
                                        row["reserve"],
                                        row["case"],
                                    ),
                                )
                                decisions.append(
                                    {
                                        "m": m,
                                        "r": r,
                                        "fee_id": fee_id,
                                        "limit_id": limit_id,
                                        "alpha": str(alpha),
                                        "rho": str(rho),
                                        "premium": str(premium),
                                        "case": chosen["case"],
                                        "reserve": chosen["reserve"],
                                        "total_scenario_cost": str(
                                            F(chosen["expected_fee"])
                                            + premium * F(chosen["expected_overflow"])
                                            + rho * chosen["reserve"]
                                        ),
                                        "hard_capacity": chosen["hard_capacity"],
                                        "expected_active": chosen["expected_active"],
                                        "overflow_probability": chosen["overflow_probability"],
                                    }
                                )
                        for lower, upper in INTERVALS:
                            if current:
                                result = minimax_catalog(current, lower, upper, rho)
                                result.update(
                                    m=m,
                                    r=r,
                                    fee_id=fee_id,
                                    limit_id=limit_id,
                                    alpha=str(alpha),
                                    rho=str(rho),
                                    interval=[str(lower), str(upper)],
                                )
                                assert F(result["overflow_probability"]) <= alpha
                                uncertain.append(result)
                    print(
                        json.dumps(
                            {
                                "pricing_family": [m, r, fee_id, limit_id, str(alpha)],
                                "rows": len(rows),
                            }
                        ),
                        flush=True,
                    )
    assert len(rows) == GRID["price_count"]
    write(
        BASE / "results/panel_pricing_summary.json",
        {
            "passed": True,
            "cells": len(rows),
            "optimal_cells": sum((row["status"] == "optimal" for row in rows)),
            "decision_rows": len(decisions),
            "quote_interval_rows": len(uncertain),
            "decisions": decisions,
            "uncertain": uncertain,
            "original_strict_alphas_retained": True,
            "scenario_cost_units": "normal activation units, not measured prices",
            "formal_performance_timing": False,
        },
    )
