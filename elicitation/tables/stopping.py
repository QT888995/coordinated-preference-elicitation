from collections import defaultdict
from fractions import Fraction as F

from elicitation.paths import NETWORKS
from elicitation.paths import load_json as load

from .records import export


def screening():
    allowed = {z["id"] for z in load(NETWORKS / "inputs/case_registry.json")["cases"]}
    data = load(NETWORKS / "analysis/fallback_decisions.json")["rows"]
    data = [z for z in data if z["case_id"] in allowed]
    groups = defaultdict(list)
    for z in data:
        groups[z["fee_scenario"], z["strategy"], z["relative_tolerance"]].append(z)
    rows = []
    for (fee, strategy, tol), zs in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0] != "unit", kv[0][1] != "independent_primary", F(kv[0][2])),
    ):
        stops = sum((z["status"] == "certified_stop" for z in zs))
        used = sum((z["shared_phase_accounting_seconds_used"] for z in zs))
        avoided = sum((z["avoided_recorded_work_seconds"] for z in zs))
        full = sum((z["complete_shared_phase_accounting_seconds"] for z in zs))
        assert abs(used + avoided - full) <= 1e-08 * max(full, 1)
        label = (
            ("Unit" if fee == "unit" else "Hash")
            + " / "
            + ("Independent rule" if strategy == "independent_primary" else "Sequential rule")
        )
        rows.append(
            [
                label,
                100 * F(tol),
                len(zs),
                stops,
                F(100 * stops, len(zs)),
                used,
                avoided,
                100 * avoided / full,
            ]
        )
    assert len(rows) == 16 and len(data) == 19616
    export(
        "06_stopping",
        [
            "Fee / stopping rule",
            "Tolerance\n(%)",
            "Budget\nsettings",
            "Certified\nstops",
            "Stop rate\n(%)",
            "Recorded work\nused (s)",
            "Recorded work\navoided (s)",
            "Work avoided\n(%)",
        ],
        rows,
    )
