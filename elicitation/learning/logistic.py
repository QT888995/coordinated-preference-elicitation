import json
import time
from itertools import combinations

import numpy as np
from scipy.special import expit

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import PANELS, sha

from .contrasts import paired_differences
from .inputs import verified_tasks
from .optimization import fit

PAIRS = list(combinations(range(4), 2))


def main():
    started = time.perf_counter()
    tasks, protocol = verified_tasks("logistic")
    ranks = np.array([t["borda3"] for t in tasks])
    assert ranks.shape == (715, 5, 4) and np.all(np.sort(ranks, axis=2) == np.arange(4))
    labels = np.stack([ranks[:, :, a] > ranks[:, :, b] for a, b in PAIRS], axis=2).astype(float)
    full = labels.mean(1)
    with np.load(BASE / "results/linear_head/DESIGN_AND_FULL_TARGETS.npz") as z:
        x = z["features"].copy()
        train = z["train_indices"].copy()
        splits = {
            k[:-8]: z[k].copy()
            for k in z.files
            if k.endswith("_indices") and k != "train_indices"
        }
        assert np.array_equal((ranks / 3).mean(1), z["full_targets"])
    maprows = {int(t): j for j, t in enumerate(train)}
    splitbriefs = {
        k: sorted({tasks[i]["canonical"] for i in indices}) for k, indices in splits.items()
    }
    brief_indices = {
        k: [
            [int(i) for i in indices if tasks[i]["canonical"] == brief]
            for brief in splitbriefs[k]
        ]
        for k, indices in splits.items()
    }
    assert len(splitbriefs["external-replay"]) == 60
    collections = json.loads(
        (BASE / "results/linear_head/ALL_COLLECT_AND_FIT_RUNS.json").read_text(encoding="utf-8")
    )
    assert len(collections) == 200
    rows = []
    saved = {}
    out = BASE / "results/logistic"
    out.mkdir(exist_ok=True)
    full_reference = {}
    for run in collections:
        yhat = np.zeros((len(train), 6))
        borda = np.zeros((len(train), 4))
        for obs in run["observed"]:
            i = obs["task_index"]
            people = obs["reviewer_indices"]
            assert len(people) == run["r"] and len(set(people)) == len(people)
            yhat[maprows[i]] = labels[i, people].mean(0)
            borda[maprows[i]] = (ranks[i, people] / 3).mean(0)
        with np.load(BASE / "results/linear_head" / (run["name"] + ".npz")) as z:
            assert np.array_equal(borda, z["collected_targets"])
        for model, features in [
            ("criterion", x),
            ("generator_pair_only", np.ones((len(tasks), 1))),
        ]:
            beta, optimization = fit(features[train], yhat)
            z = features @ beta
            probability = expit(z)
            ce = np.mean(np.logaddexp(0, z) - full * z, axis=1)
            mse = np.mean((probability - full) ** 2, axis=1)
            losses = {}
            for split, indices in brief_indices.items():
                brief_ce = np.array([ce[ix].mean() for ix in indices])
                brief_mse = np.array([mse[ix].mean() for ix in indices])
                losses[split] = {"ce": float(brief_ce.mean()), "mse": float(brief_mse.mean())}
                if split == "external-replay":
                    saved[run["name"] + "_" + model] = np.stack((brief_ce, brief_mse))
            np.savez_compressed(
                out / (run["name"] + "_" + model + ".npz"),
                beta=beta,
                collected_pair_targets=yhat,
            )
            row = {
                k: run[k]
                for k in [
                    "name",
                    "r",
                    "seed",
                    "method",
                    "query_budget",
                    "session_contact_events",
                    "sequence_realized_peak",
                ]
            }
            row.update(model=model, losses=losses, optimization=optimization)
            rows.append(row)
            if run["r"] == 5:
                full_reference[model] = losses
        if len(rows) % 40 == 0:
            print(json.dumps({"actual_CPU_fits": len(rows)}), flush=True)
    external = "external-replay"
    aggregate, delta, contrasts = paired_differences(rows, saved)
    constant = {
        "ce": float(np.log(2)),
        "mse": float(
            np.mean([np.mean((full[ix] - 0.5) ** 2) for ix in brief_indices[external]])
        ),
    }
    np.savez_compressed(
        out / "EXTERNAL_BRIEF_LOSSES.npz",
        brief_ids=np.array(splitbriefs[external]),
        paired_differences=delta,
        **saved
    )
    report = {
        "passed": True,
        "actual_fits": len(rows),
        "collection_records_reused": len(collections),
        "training_tasks": len(train),
        "external_briefs": 60,
        "complete_panel_reference": full_reference,
        "constant_reference": constant,
        "aggregate": aggregate,
        "primary_contrasts": contrasts,
        "rows": rows,
        "objective": "sum of soft Bernoulli cross-entropies plus one half squared nonintercept coefficients; lambda1",
        "six_pairs_count_as_six_queries": False,
        "data_status": "fixed public grouped replay; no new sealed confirmation",
        "bootstrap_unit": "canonical brief; fixed twenty-fit average; descriptive intervals conditional on the public panel",
        "final_risk_identity_claimed": False,
        "protocol_sha256": protocol,
        "wall_seconds": time.perf_counter() - started,
        "sources": {
            p.name: sha(p)
            for p in [
                PANELS / "inputs/taste_valid_tasks.json",
                BASE / "results/linear_head/ALL_COLLECT_AND_FIT_RUNS.json",
                BASE / "results/linear_head/DESIGN_AND_FULL_TARGETS.npz",
            ]
        },
    }
    (BASE / "results/LOGISTIC_VALIDATION.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in report.items() if k not in ["rows", "sources"]}, indent=2)
    )
