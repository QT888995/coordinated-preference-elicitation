import json
from fractions import Fraction as F
from itertools import combinations

import numpy as np

from elicitation.paths import OUTPUT as BASE

from .counts import states
from .solver import certify


def main():
    reports = []
    for r, limit in [(2, 3), (3, 4), (3, 3)]:
        actions, counts, loads, _, _ = states(5, 4, r)
        pairs = (
            actions
            if r == 2
            else tuple((tuple((v for v in range(5) if v not in a)) for a in actions))
        )
        duplicate = (counts * (counts - 1)).sum(1) // 2
        intersect = np.zeros(len(counts), dtype=np.int64)
        for a, b in combinations(range(len(actions)), 2):
            if len(set(pairs[a]) & set(pairs[b])) == 1:
                intersect += counts[:, a] * counts[:, b]
        activation = (loads > 0).sum(1)
        keep = np.flatnonzero((loads <= limit).all(1))
        ae = np.array(
            [np.ones(len(keep), dtype=np.int64), duplicate[keep], intersect[keep]],
            dtype=np.int64,
        )
        result = certify(activation[keep].tolist(), ae, [F(1), F(3, 5), F(18, 5)])
        result.pop("seconds", None)
        assert result["status"] == "optimal"
        support = keep[result.pop("support")]
        result.update(
            r=r,
            m=4,
            personal_limit=limit,
            templates=[
                {
                    "queried_subsets": [
                        list(actions[a]) for a, x in enumerate(counts[j]) for _ in range(int(x))
                    ],
                    "omitted_pairs": [
                        list(pairs[a]) for a, x in enumerate(counts[j]) for _ in range(int(x))
                    ],
                    "loads": loads[j].tolist(),
                    "active": int(activation[j]),
                    "duplicate_pairs": int(duplicate[j]),
                    "intersecting_distinct_pairs": int(intersect[j]),
                }
                for j in support
            ],
            lift="independent uniform reviewer and task permutations; allowed because this certificate uses common fees and limits",
        )
        all_dual = list(map(F, result["equality_dual"]))
        assert all(
            (
                F(int(activation[j]))
                >= all_dual[0]
                + all_dual[1] * int(duplicate[j])
                + all_dual[2] * int(intersect[j])
                for j in keep
            )
        )
        reports.append(result)
    out = {
        "passed": True,
        "scope": "postprocessing the fixed m=4 registry, not a new selected experiment",
        "certificates": reports,
    }
    (BASE / "results/four_task_short_certificates.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, indent=2))
