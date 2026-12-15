import hashlib
import json
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

import numpy as np

from elicitation.paths import OUTPUT as BASE

from .verification import verify


def compositions(total, parts):
    if parts == 1:
        yield (total,)
    else:
        for head in range(total + 1):
            for tail in compositions(total - head, parts - 1):
                yield ((head,) + tail)


@lru_cache(maxsize=24)
def problem(p, m, r):
    actions = tuple(combinations(range(p), r))
    k = len(actions)
    counts = np.array(list(compositions(m, k)), dtype=np.int64)
    loads = counts @ np.array(
        [[int(v in a) for v in range(p)] for a in actions], dtype=np.int64
    )
    active = (loads > 0).sum(axis=1)
    matrix = [np.ones(len(counts), dtype=np.int64)]
    target = [F(1)]
    for a in range(k - 1):
        matrix.append(counts[:, a])
        target.append(F(m, k))
    if m > 1:
        for a in range(k - 1):
            matrix.append(counts[:, a] * (counts[:, a] - 1))
            target.append(F(m * (m - 1), k * k))
        for a, b in combinations(range(k - 1), 2):
            matrix.append(counts[:, a] * counts[:, b])
            target.append(F(m * (m - 1), k * k))
    return (counts, loads, active, np.array(matrix), target)


def check_labeled(row):
    p, m, r = (row[k] for k in ["p", "m", "r"])
    counts, loads, active, matrix, target = problem(p, m, r)
    allowed = np.flatnonzero(
        (loads <= row["limits"]).all(axis=1) & (active <= row["capacity_budget"])
    )
    assert len(counts) == row["enumerated_states"] and len(allowed) == row["allowed_states"]
    fees = list(map(F, row["fees"]))
    objective = (loads[allowed] > 0) @ np.array([int(4 * x) for x in fees], dtype=np.int64)
    reserve = row["reserve"]
    if reserve is not None:
        objective += int(4 * F(row["premium"])) * np.maximum(active[allowed] - reserve, 0)
    upper, rhs = (None, None)
    if row["alpha"] is not None:
        upper = [(active[allowed] > reserve).astype(int)]
        rhs = [F(row["alpha"])]
    cert = dict(row)
    if row["status"] == "optimal":
        lookup = {tuple(n): j for j, n in enumerate(counts[allowed].tolist())}
        cert["support"] = [lookup[tuple(n)] for n in row["counts"]]
        cert["value"] = str(4 * F(row["value"]))
        ps = list(map(F, row["probabilities"]))
        k = len(counts[0])
        for a in range(k):
            assert sum((w * n[a] for w, n in zip(ps, row["counts"]))) == F(m, k)
            for b in range(k):
                assert sum(
                    (w * n[a] * (n[b] - (a == b)) for w, n in zip(ps, row["counts"]))
                ) == F(m * (m - 1), k * k)
        selected_load = loads[allowed[cert["support"]]]
        hist = Counter()
        for w, weight in zip(selected_load, ps):
            hist[int(sum(w > 0))] += weight
        assert dict(hist) == {int(a): F(v) for a, v in row["active_distribution"].items()}
        assert max(hist) == row["hard_capacity"]
        assert sum((a * w for a, w in hist.items())) == F(row["expected_active"])
        assert sum(
            (
                weight * sum((f for f, x in zip(fees, w) if x))
                for w, weight in zip(selected_load, ps)
            )
        ) == F(row["expected_fee"])
        assert selected_load.max(axis=0).tolist() == row["personal_maximum"]
        if reserve is not None and "expected_overflow" in row:
            assert sum((max(a - reserve, 0) * w for a, w in hist.items())) == F(
                row["expected_overflow"]
            )
            assert sum((w for a, w in hist.items() if a > reserve)) == F(
                row["overflow_probability"]
            )
    verify(cert, objective.tolist(), matrix[:, allowed], target, upper, rhs)


def check_symmetric(row):
    baseline = row.get("reviewer_symmetric_baseline")
    if baseline is None:
        return False
    p, m, r = (row["p"], row["m"], row["r"])
    assert r in (1, p - 1)
    partitions = sorted({tuple(sorted(n)) for n in compositions(m, p)})
    kept = []
    for n in partitions:
        w = n if r == 1 else tuple((m - x for x in n))
        if max(w) <= min(row["limits"]) and sum((x > 0 for x in w)) <= row["capacity_budget"]:
            kept.append(n)
    matrix = np.array(
        [[1] * len(kept), [sum((x * (x - 1) for x in n)) for n in kept]], dtype=np.int64
    )
    fees = sum(map(F, row["fees"]))
    cost = [fees * F(sum(((x if r == 1 else m - x) > 0 for x in n)), p) for n in kept]
    cert = dict(baseline)
    if cert["status"] == "optimal":
        cert["support"] = [kept.index(tuple(n)) for n in cert["occupancies"]]
    verify(cert, cost, matrix, [F(1), F(m * (m - 1), p)])
    return True


def main(source=BASE):
    rows = []
    totals = Counter()
    for family in ["panel_frontiers", "panel_pricing"]:
        paths = sorted((source / "results" / family).glob("*/*.json"))
        assert len(paths) == (855 if family == "panel_frontiers" else 1400)
        for path in paths:
            raw = path.read_bytes()
            row = json.loads(raw)
            check_labeled(row)
            totals[family + "_" + row["status"]] += 1
            totals["symmetric_baselines"] += int(check_symmetric(row))
            rows.append(
                {
                    "path": str(path.relative_to(source)),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        print(json.dumps({"finished": family, "checked": len(paths)}), flush=True)
    report = {
        "passed": True,
        "post_result_correctness_audit": True,
        "totals": dict(totals),
        "producing_optimizer_imported": False,
        "formal_performance_timing": False,
        "inputs": rows,
    }
    (BASE / "certificate_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=2))
