from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache

from elicitation.paths import PANELS, case_file
from elicitation.paths import load_json as load

from .records import avg, export


@lru_cache(None)
def price_case(case):
    return load(case_file(PANELS / "results/panel_pricing", case))


def pricing():
    p = load(PANELS / "results/panel_pricing_summary.json")
    groups = defaultdict(list)
    for z in p["decisions"]:
        groups[z["m"], z["r"], z["fee_id"], z["limit_id"], z["rho"]].append(z)
    raw = []
    for (m, r, fee, lim, rho), zs in sorted(
        groups.items(), key=lambda kv: (*kv[0][:-1], F(kv[0][-1]))
    ):
        assert len(zs) == 35
        normal = [F(price_case(z["case"])["expected_fee"]) for z in zs]
        premiums = [F(price_case(z["case"])["expected_overflow"]) * F(z["premium"]) for z in zs]
        assert all(
            (
                F(z["total_scenario_cost"]) == a + b + F(rho) * z["reserve"]
                for z, a, b in zip(zs, normal, premiums)
            )
        )
        raw.append(
            (
                (m, r, fee, lim),
                [
                    F(rho),
                    avg((z["reserve"] for z in zs)),
                    avg(normal),
                    avg(premiums),
                    avg((F(z["total_scenario_cost"]) for z in zs)),
                    100 * avg((F(z["overflow_probability"]) for z in zs)),
                ],
            )
        )
    families = defaultdict(list)
    for family, nums in raw:
        families[family].append(nums)
    merged = defaultdict(list)
    for key, values in families.items():
        merged[key[:3], tuple((tuple(v) for v in values))].append(key[3])
    rows = []
    fee_name = {"unit": "Unit", "forward": "Forward"}
    for (head, signature), limits in sorted(merged.items(), key=lambda z: str(z[0])):
        m, r, fee = head
        label = f"{m}/{r} {fee_name[fee]} / " + (
            "both limits" if len(limits) == 2 else limits[0]
        )
        rows.extend([[label, *nums] for nums in signature])
    export(
        "05_pricing",
        [
            "Tasks/r fee / limits",
            "Reserve\nprice",
            "Mean\nreserve",
            "Mean normal\nfee",
            "Mean extra\nfee",
            "Mean total\nfee",
            "Mean overflow\nprob. (%)",
        ],
        rows,
    )
