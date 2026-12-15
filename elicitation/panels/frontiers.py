import csv
import json
from collections import Counter
from fractions import Fraction as F
from math import ceil

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import PANELS, case_file, checked_json, write

from .optimization import optimize, symmetric_workload_baseline

GRID = checked_json(PANELS / "parameters.json")
FEES = {key: list(map(F, fees)) for key, fees in GRID["fees"].items()}


def main():
    out = BASE / "results/panel_frontiers"
    out.mkdir(exist_ok=True)
    jobs = GRID["task_budget_pairs"]
    rows = []
    for m, r in jobs:
        l0 = ceil(F(m * r + 5 - r, 5))
        profiles = {"unrestricted": [m] * 5, "common": [l0] * 5, "identity": [l0, l0, m, m, m]}
        for fee_id, fees in FEES.items():
            for limit_id, limits in profiles.items():
                for b in GRID["staffing"]:
                    key = f"m{m:02d}_r{r}_{fee_id}_{limit_id}_b{b}"
                    path = case_file(out, key)
                    if path.exists():
                        row = json.loads(path.read_text(encoding="utf-8"))
                    else:
                        row = optimize(5, m, r, fees, limits, b)
                        row.update(case=key, fee_id=fee_id, limit_id=limit_id)
                        row["independent_expected_fee"] = str(
                            sum(fees) * (1 - F(5 - r, 5) ** m)
                        )
                        row["independent_expected_active"] = str(5 * (1 - F(5 - r, 5) ** m))
                        row["independent_hard_capacity"] = min(5, m * r)
                        row["independent_feasible"] = b >= min(5, m * r) and min(limits) >= m
                        if r in (1, 4):
                            row["reviewer_symmetric_baseline"] = symmetric_workload_baseline(
                                5, m, r, fees, limits, b
                            )
                            baseline = row["reviewer_symmetric_baseline"]
                            if row["status"] == baseline["status"] == "optimal":
                                assert F(row["value"]) <= F(baseline["value"])
                        write(path, row)
                    rows.append(row)
        print(json.dumps({"completed_m_r": [m, r], "cells": len(rows)}), flush=True)
    assert len(rows) == len({r["case"] for r in rows}) == GRID["profile_count"]
    improvements = [
        r
        for r in rows
        if r["status"] == "optimal"
        and r.get("reviewer_symmetric_baseline", {}).get("status") == "optimal"
        and (F(r["value"]) < F(r["reviewer_symmetric_baseline"]["value"]))
    ]
    frontier = [
        {
            "case": r["case"],
            "m": r["m"],
            "r": r["r"],
            "fee": r["fee_id"],
            "limits": r["limit_id"],
            "B": r["capacity_budget"],
            "status": r["status"],
            "fee_exact": r.get("value"),
            "mean_active_exact": r.get("expected_active"),
            "hard_capacity": r.get("hard_capacity"),
            "symmetric_fee_exact": r.get("reviewer_symmetric_baseline", {}).get("value"),
            "independent_fee_exact": r["independent_expected_fee"],
            "independent_feasible": r["independent_feasible"],
        }
        for r in rows
    ]
    with (BASE / "results/panel_frontiers.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=frontier[0])
        writer.writeheader()
        writer.writerows(frontier)
    report = {
        "passed": True,
        "protocol_sha256": GRID["reference_protocol_sha256"]["allocation"],
        "cells": len(rows),
        "statuses": dict(Counter((r["status"] for r in rows))),
        "strict_identity_cost_improvements": len(improvements),
        "improvement_cases": [r["case"] for r in improvements],
        "formal_performance_timing": False,
        "state_counts": {f"m{r['m']}_r{r['r']}": r["enumerated_states"] for r in rows},
        "rows": frontier,
    }
    write(BASE / "results/panel_frontier_summary.json", report)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ["rows", "improvement_cases"]
            },
            indent=2,
        )
    )
