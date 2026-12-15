from collections import defaultdict

from elicitation.paths import NETWORKS
from elicitation.paths import load_json as load

from .records import avg, export


def large_networks():
    methods = {
        "independent": "Independent",
        "random": "Random",
        "degree_greedy": "Degree greedy",
        "fee_greedy": "Fee greedy",
        "graph_aware": "Graph aware",
        "degree3_xor": "XOR",
    }
    method_order = list(methods)
    rows = []
    nraw = 0
    for case, label in [("netease_hash100000", "100k"), ("netease_all_full", "999,799")]:
        all_records = []
        for suffix in ["", "__degree3"]:
            data = load(NETWORKS / "results" / (case + suffix) / "result.json")
            all_records.extend(data["records"])
        nraw += len(all_records)
        groups = defaultdict(list)
        for z in all_records:
            method = z["method"]
            if method not in methods:
                assert "degree3" in method or "xor" in method.lower(), method
                method = "degree3_xor"
            groups[z["fee_scenario"], method].append(z)
        for fee in ["unit", "fixed_hash_fee"]:
            for method in method_order:
                zs = sorted(groups[fee, method], key=lambda z: z["seed"])
                assert len(zs) == 2
                label0 = f"{label} " + ("U" if fee == "unit" else "H") + " / " + methods[method]
                rows.append(
                    [
                        label0,
                        zs[0]["hard_capacity"],
                        zs[1]["hard_capacity"],
                        avg((z["expected_fee"] for z in zs)),
                        1000000.0 * avg((avg(z["route_generation_seconds"]) for z in zs)),
                        avg((z["preprocessing_seconds"] for z in zs)),
                        avg((z["optimization"]["optimization_wall_seconds"] for z in zs)),
                        1000 * avg((z["final_full_support_verification_seconds"] for z in zs)),
                        avg((z["end_to_end_policy_seconds"] for z in zs)),
                    ]
                )
    assert nraw == 48 and len(rows) == 24
    export(
        "03_scale",
        [
            "Tasks fee / method",
            "Capacity\nstart 1",
            "Capacity\nstart 2",
            "Expected\nfee",
            "Draw\n(µs)",
            "Preparation\n(s)",
            "Search\n(s)",
            "Final check\n(ms)",
            "Total\n(s)",
        ],
        rows,
    )
