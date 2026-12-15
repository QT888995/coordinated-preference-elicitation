from collections import defaultdict
from fractions import Fraction as F
from math import comb, log10
from statistics import mean

from elicitation.paths import PANELS, case_file
from elicitation.paths import load_json as load

from .records import export


def model_certificates():
    source = load(PANELS / "results/panel_frontier_summary.json")
    groups = defaultdict(list)
    for row in source["rows"]:
        if row["r"] != 5:
            groups[row["m"], row["r"]].append(row)
    rows = []
    for (m, r), group in sorted(groups.items()):
        opt = [x for x in group if x["status"] == "optimal"]
        records = []
        for x in opt:
            record = load(case_file(PANELS / "results/panel_frontiers", x["case"]))
            assert (
                record["exact_primal_dual_equality"]
                and record["all_column_dual_slacks_nonnegative"]
            )
            assert F(record["value"]) == F(x["fee_exact"])
            records.append(record)
        k = comb(5, r)
        states = comb(m + k - 1, k - 1)
        assert states == source["state_counts"][f"m{m}_r{r}"]
        supports = [sum((F(p) > 0 for p in x["probabilities"])) for x in records]
        rows.append(
            [
                f"{m} / {r}",
                k,
                m * log10(k),
                states,
                F(k**m, states),
                len(opt),
                mean(supports),
                max(supports),
            ]
        )
    assert len(rows) == 15
    export(
        "04_counts",
        [
            "Tasks / r",
            "Query\ntypes",
            "log10\nroutes",
            "Count\nstates",
            "Route/count\nratio",
            "Certified\noptima",
            "Mean saved\nsupport",
            "Maximum\nsupport",
        ],
        rows,
    )
