import json
from collections import defaultdict
from fractions import Fraction as F

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import write


def main():
    rows = json.loads(
        (BASE / "results/panel_frontier_summary.json").read_text(encoding="utf-8")
    )["rows"]
    comparable = [
        r for r in rows if r["fee_exact"] is not None and r["symmetric_fee_exact"] is not None
    ]
    gains = [r for r in comparable if F(r["fee_exact"]) < F(r["symmetric_fee_exact"])]
    merged = defaultdict(list)
    for row in gains:
        merged[
            row["m"],
            row["r"],
            row["fee"],
            row["limits"],
            row["fee_exact"],
            row["symmetric_fee_exact"],
        ].append(row["B"])
    improvement = [
        {
            "m": key[0],
            "r": key[1],
            "fee": key[2],
            "limits": key[3],
            "B": budgets,
            "lp_fee": key[4],
            "symmetric_fee": key[5],
            "relative_gain_percent": float(100 * (F(key[5]) - F(key[4])) / F(key[5])),
        }
        for key, budgets in sorted(merged.items())
    ]
    write(
        BASE / "results/evidence_summary.json",
        {
            "resource_cells": len(rows),
            "optimal": sum((r["status"] == "optimal" for r in rows)),
            "infeasible": sum((r["status"] == "infeasible" for r in rows)),
            "same_B_limits_contract_comparisons": len(comparable),
            "strict_improvement_cells": len(gains),
            "tied_cells": len(comparable) - len(gains),
            "improvement_groups": improvement,
        },
    )
