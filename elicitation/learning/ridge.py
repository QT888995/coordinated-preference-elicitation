import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import PANELS, seed_for, sha, write

from .inputs import verified_tasks
from .risk import brief_counts, propagate


def main():
    tasks, protocol = verified_tasks("ridge")
    (BASE / "results").mkdir()
    categories = sorted({(r["track"], r["dimension"]) for r in tasks})
    x = np.array(
        [[1] + [int((r["track"], r["dimension"]) == c) for c in categories] for r in tasks],
        dtype=float,
    )
    values = np.array([r["borda3"] for r in tasks]) / 3
    target = values.mean(1)
    train = np.array([i for i, r in enumerate(tasks) if r["split"] == "training-design"])
    assert len(train) > 10
    partitions = {
        name: np.array([i for i, r in enumerate(tasks) if r["split"] == name])
        for name in ["training-design", "development", "external-replay"]
    }
    models = {"criterion_head": x, "generator_only": np.ones((len(tasks), 1))}
    maprows = {index: t for t, index in enumerate(train)}
    order = {}
    for track in ["aesthetics", "descriptions"]:
        order[track] = sorted(
            [i for i in train if tasks[i]["track"] == track],
            key=lambda i: hashlib.sha256(
                ("head-order:" + tasks[i]["canonical"] + ":" + tasks[i]["dimension"]).encode()
            ).hexdigest(),
        )
    maps, expectation = propagate(models, train, target, values, partitions, tasks)

    def metric(pred, indices):
        count = brief_counts(tasks, indices)
        return float(
            np.mean(
                [
                    np.mean(
                        [
                            ((pred[i] - target[i]) ** 2).mean()
                            for i in indices
                            if tasks[i]["canonical"] == key
                        ]
                    )
                    for key in count
                ]
            )
        )

    baseline = [
        {
            "split": split,
            "constant_half_mse": metric(np.full_like(target, 0.5), indices),
            "briefs": len(brief_counts(tasks, indices)),
            "criterion_tasks": len(indices),
        }
        for split, indices in partitions.items()
    ]
    laws = {
        r: json.loads((PANELS / "laws" / f"budget_{r}.json").read_text()) for r in range(1, 6)
    }
    out = BASE / "results/linear_head"
    out.mkdir(exist_ok=True)
    assert not (out / "SUMMARY.json").exists()
    runs = []
    for r in range(1, 6):
        subsets = np.array(list(combinations(range(5), r)))
        for seed in range(3, 23):
            for mi, method in enumerate(["independent", "moment"]):
                yhat = np.zeros((len(train), 4))
                observed = []
                contacts = []
                maxload = 0
                ids = set()
                for ti, (track, indices) in enumerate(order.items()):
                    for start in range(0, len(indices), 5):
                        selected = indices[start : start + 5]
                        rng = np.random.default_rng(
                            np.random.SeedSequence([seed_for(seed), r, ti, start // 5, mi, 177])
                        )
                        if method == "independent":
                            route = subsets[rng.integers(len(subsets), size=len(selected))]
                        else:
                            law = laws[r]
                            u = int(rng.integers(law["denominator"]))
                            cum = 0
                            for row in law["routes"]:
                                cum += row["integer_weight"]
                                if u < cum:
                                    route = np.array(row["route"][: len(selected)])
                                    break
                        active = set()
                        load = defaultdict(int)
                        for index, people in zip(selected, route):
                            yhat[maprows[index]] = values[index, people].mean(0)
                            who = [tasks[index]["people"][int(p)] for p in people]
                            observed.append(
                                {
                                    "task_index": int(index),
                                    "reviewer_indices": list(map(int, people)),
                                }
                            )
                            active.update(who)
                            ids.update(who)
                            for person in who:
                                load[person] += 1
                        contacts.append(len(active))
                        maxload = max(maxload, max(load.values()))
                fitted = {}
                for name, (features, linear) in maps.items():
                    theta = linear @ yhat
                    pred = features @ theta
                    fitted[name] = {
                        split: metric(pred, indices) for split, indices in partitions.items()
                    }
                name = f"r{r}_seed{seed}_{method}"
                np.savez_compressed(out / (name + ".npz"), collected_targets=yhat)
                runs.append(
                    {
                        "name": name,
                        "r": r,
                        "seed": seed,
                        "method": method,
                        "query_budget": r * len(train),
                        "session_contact_events": sum(contacts),
                        "sequence_realized_peak": max(contacts),
                        "maximum_personal_session_load": maxload,
                        "different_ids": len(ids),
                        "fits": fitted,
                        "observed": observed,
                    }
                )
        print(
            json.dumps(
                {"r": r, "collected_design_runs": len(runs), "linear_fits": 2 * len(runs)}
            ),
            flush=True,
        )
    write(out / "ALL_COLLECT_AND_FIT_RUNS.json", runs)
    write(out / "EXACT_RISK_PROPAGATION.json", expectation)
    np.savez_compressed(
        out / "DESIGN_AND_FULL_TARGETS.npz",
        features=x,
        full_targets=target,
        train_indices=train,
        **{k + "_indices": v for k, v in partitions.items()},
    )
    result = {
        "passed": True,
        "registered_seeds": 20,
        "collection_runs": len(runs),
        "actual_linear_fits": 2 * len(runs),
        "training_criterion_tasks": len(train),
        "complete_briefs": len({r["canonical"] for r in tasks}),
        "feature_categories": categories,
        "lambda_nonintercept": 1,
        "baseline": baseline,
        "exact_external_risks": [r for r in expectation if r["split"] == "external-replay"],
        "protocol_sha256": protocol,
        "source_code_sha256": sha(Path(__file__)),
    }
    write(out / "SUMMARY.json", result)
    print(
        json.dumps({k: v for k, v in result.items() if k != "exact_external_risks"}, indent=2)
    )
