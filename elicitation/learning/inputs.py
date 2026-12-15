from collections import defaultdict

from elicitation.paths import DATA, PANELS, load_json, sha


def verified_tasks(model):
    metadata = load_json(DATA / "learning" / (model + ".json"))
    path = PANELS / "inputs/taste_valid_tasks.json"
    if sha(path) != metadata["data_sha256"]:
        raise ValueError("Ranking input changed")
    groups = defaultdict(list)
    for row in load_json(path):
        groups[row["canonical"]].append(row)
    complete = {
        k: v for k, v in groups.items() if len(v) == (5 if v[0]["track"] == "aesthetics" else 4)
    }
    tasks = sorted(
        [r for rr in complete.values() for r in rr],
        key=lambda r: (r["track"], r["canonical"], r["dimension"]),
    )
    assert len(complete) == 159 and len(tasks) == 715
    return (tasks, metadata["protocol_sha256"])
