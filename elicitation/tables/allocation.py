import re
from collections import defaultdict
from fractions import Fraction as F

from elicitation.paths import NETWORKS
from elicitation.paths import load_json as load

from .records import avg, export


def family(z):
    cap = re.match("netease_c(\\d+)_", z["case_id"])
    if cap:
        return "Capability " + cap[1]
    return {
        "netease": "Pooled native",
        "enron_proxy": "Email proxy",
        "synthetic_enron_fitted": "Fitted extension",
    }[z["source"]]


def network_menu():
    cases = load(NETWORKS / "inputs/case_registry.json")["cases"]
    allowed = {z["id"] for z in cases}
    data = load(NETWORKS / "analysis/degree3_aggregate.json")["rows"]
    groups = defaultdict(list)
    data = [z for z in data if z["case_id"] in allowed]
    assert len(data) == 620
    for z in data:
        groups[family(z), z["fee_scenario"]].append(z)
    rows = []
    order = {f"Capability {v}": i for i, v in enumerate([50, 52, 53, 56, 69, 126])}
    order.update({"Pooled native": 6, "Email proxy": 7, "Fitted extension": 8})
    for (name, fee), zs in sorted(
        groups.items(), key=lambda kv: (order[kv[0][0]], kv[0][1] != "unit")
    ):
        comparable = [z for z in zs if z["best_original_feasible_fee"] is not None]
        added = sum((z["new_nondominated_resource_point"] for z in zs))
        rows.append(
            [
                name + (" / Unit" if fee == "unit" else " / Hash"),
                len(zs),
                len(comparable),
                sum((z["strict_same_budget_fee_improvement"] for z in zs)),
                sum((z["newly_certified_budget"] for z in zs)),
                F(100 * added, len(zs)),
                avg((z["end_to_end_policy_seconds"] for z in zs)),
            ]
        )
    assert (
        sum((x[1] for x in rows)) == 620
        and sum((x[3] for x in rows)) == 455
        and (sum((x[4] for x in rows)) == 68)
    )
    export(
        "02_allocation",
        [
            "Input family / fee",
            "Settings",
            "Comparable\nbudgets",
            "Lower-fee\nsettings",
            "New lower\nbudgets",
            "New-point\nshare (%)",
            "Mean complete\ntime (s)",
        ],
        rows,
    )
