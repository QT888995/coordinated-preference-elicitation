from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations

from elicitation.paths import PANELS
from elicitation.paths import load_json as load

from .records import avg, export


def ranking_profiles():
    rel = "inputs/taste_valid_tasks.json"
    tasks = load(PANELS / rel)
    canonical = defaultdict(list)
    for t in tasks:
        canonical[t["canonical"]].append(t)
    valid = {
        k
        for k, ts in canonical.items()
        if len(ts) == (5 if ts[0]["track"] == "aesthetics" else 4)
    }
    tasks = [t for t in tasks if t["canonical"] in valid]
    assert len(tasks) == 715 and len(valid) == 159
    groups = defaultdict(list)
    for t in tasks:
        groups[t["track"], t["dimension"], t["split"]].append(t)
    split_name = {
        "training-design": "Train",
        "development": "Dev",
        "external-replay": "External",
    }
    dims = {
        "color_harmony": "Color harmony",
        "image_quality": "Image quality",
        "layout_balance": "Layout balance",
        "overall_aesthetics": "Overall aesthetics",
        "prompt_alignment": "Prompt alignment",
        "text_image_alignment": "Text-image alignment",
        "creativity": "Creativity",
    }
    rows = []
    split_order = {"training-design": 0, "development": 1, "external-replay": 2}
    for (track, dim, split), ts in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1], split_order[kv[0][2]])
    ):
        distinct = []
        discord = []
        top = []
        margin = []
        dispersion = []
        for t in ts:
            ranks = t["borda3"]
            assert len(ranks) == 5 and all((sorted(x) == [0, 1, 2, 3] for x in ranks))
            distinct.append(len({tuple(x) for x in ranks}))
            discord.append(
                F(
                    sum(
                        (
                            (a[i] - a[j]) * (b[i] - b[j]) < 0
                            for a, b in combinations(ranks, 2)
                            for i, j in combinations(range(4), 2)
                        )
                    ),
                    60,
                )
            )
            top.append(F(max(Counter((row.index(3) for row in ranks)).values()), 5))
            target = [F(sum((x[j] for x in ranks)), 15) for j in range(4)]
            ordered = sorted(target, reverse=True)
            margin.append(ordered[0] - ordered[1])
            popvar = sum(((F(x[j], 3) - target[j]) ** 2 for x in ranks for j in range(4))) / 5
            assert (
                popvar
                == sum(
                    (
                        F(a[j] - b[j], 3) ** 2
                        for a, b in combinations(ranks, 2)
                        for j in range(4)
                    )
                )
                / 25
            )
            dispersion.append(popvar)
        label = (
            ("A " if track == "aesthetics" else "D ")
            + dims.get(dim, dim.replace("_", " ").capitalize())
            + " / "
            + split_name[split]
        )
        rows.append(
            [
                label,
                len(ts),
                avg(distinct),
                avg(discord),
                avg(top),
                avg(margin),
                avg(dispersion),
            ]
        )
    assert len(rows) == 27
    export(
        "01_rankings",
        [
            "Criterion / split",
            "Tasks",
            "Rank types",
            "Pairwise\ndisagreement",
            "Top-vote\nshare",
            "Best-score\nmargin",
            "Score\ndispersion",
        ],
        rows,
    )
