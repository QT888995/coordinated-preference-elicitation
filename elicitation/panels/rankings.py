import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from elicitation.paths import PANELS


def matched_panels():
    ranks = pq.read_table(PANELS / "taste/rankings.parquet").to_pylist()
    assets = {
        int(r["asset_id"]): r
        for r in pq.read_table(PANELS / "taste/assets.parquet").to_pylist()
    }
    prompts = {
        int(r["prompt_id"]): r
        for r in pq.read_table(PANELS / "taste/prompts.parquet").to_pylist()
    }
    tasks = json.loads((PANELS / "inputs/taste_valid_tasks.json").read_text(encoding="utf-8"))
    models = sorted({r["model"] for r in assets.values()})
    raw = defaultdict(list)
    for row in ranks:
        raw[
            row["track"],
            row["dimension"],
            int(row["prompt_id"]),
            int(row["eval_round_stage_id"]),
        ].append(row)
    valid_keys = set()
    grouped = defaultdict(list)
    for task in tasks:
        key = (task["track"], task["dimension"], task["prompt_id"], task["session"])
        rows = raw[key]
        assert len(rows) == 20 and len(task["people"]) == 5 and (len(task["assets"]) == 4)
        matrix = np.zeros((5, 4), dtype=np.int64)
        for row in rows:
            matrix[
                task["people"].index(row["evaluator_id"]),
                models.index(assets[row["asset_id"]]["model"]),
            ] = (
                4 - row["rank"]
            )
        assert matrix.tolist() == task["borda3"] and all(
            (sorted(row) == [0, 1, 2, 3] for row in matrix)
        )
        assert sorted({row["asset_id"] for row in rows}) == task["assets"]
        grouped[task["canonical"]].append(task)
        valid_keys.add(key)
    excluded = [key for key in raw if key not in valid_keys]
    assert len(tasks) == 719 and {key[2] for key in excluded} == {213, 217}
    complete = {
        track: [
            sorted(ts, key=lambda t: t["dimension"])
            for ts in grouped.values()
            if ts[0]["track"] == track and len(ts) == m
        ]
        for track, m in [("aesthetics", 5), ("descriptions", 4)]
    }
    for track, briefs in complete.items():
        assert len(briefs) == (79 if track == "aesthetics" else 80)
        for brief in briefs:
            assert len({prompts[t["prompt_id"]]["prompt_text"] for t in brief}) == 1
            assert all(
                (
                    t["assets"] == brief[0]["assets"] and t["people"] == brief[0]["people"]
                    for t in brief
                )
            )
    audit = {
        "passed": True,
        "raw_rank_rows": len(ranks),
        "valid_criterion_tasks": 719,
        "ranking_bundles": 3595,
        "excluded_prompt_ids": [213, 217],
        "complete_matched_panels": {k: len(v) for k, v in complete.items()},
        "group_join": "exact asset set and exact prompt text; criterion-specific released prompt IDs",
        "cohorts": {track: complete[track][0][0]["people"] for track in complete},
        "source_query": "one released four-model ranking bundle, originally derived from six pair comparisons",
    }
    return (complete, audit)
