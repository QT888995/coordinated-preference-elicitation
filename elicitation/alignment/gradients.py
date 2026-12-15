import json
from itertools import product

import numpy as np


def compress(coeff, p):
    unique, inverse = np.unique(coeff, axis=0, return_inverse=True)
    weight = np.bincount(inverse, weights=p, minlength=len(unique))
    keep = weight > 0
    return (unique[keep], weight[keep] / weight[keep].sum())


def gradient_updates(votes, h, archive):
    assert h.shape == (8, 540672) and votes.shape == (8, 2, 2)
    delta = np.diff(votes, axis=2)[:, :, 0].T.astype(int)
    complete = (0.5 - votes.mean((1, 2))) @ h / 8
    basis = -h / 32
    independent = np.array(list(product([-1, 1], repeat=8)), dtype=np.int8)
    weights = {}
    laws = {}
    moments = {}
    for role, j in [("expert", 0), ("normal", 1)]:
        a = archive[f"b000_{role}__signs"]
        p = archive[f"b000_{role}__p__covariance_preserving"]
        keep = p > 1e-14
        a = a[keep]
        p = p[keep]
        p = p / p.sum()
        assert np.max(abs(p @ a)) < 1e-09 and np.max(abs(a.T * p @ a - np.eye(8))) < 1e-09
        laws[role] = (a, p)
        moments[role] = {
            "first_max_abs": float(np.max(abs(p @ a))),
            "second_max_abs": float(np.max(abs(a.T * p @ a - np.eye(8)))),
        }
    for name, (ae, pe), (an, pn) in [
        (
            "independent",
            (independent, np.full(256, 1 / 256)),
            (independent, np.full(256, 1 / 256)),
        ),
        ("covariance_preserving", laws["expert"], laws["normal"]),
    ]:
        coeff = (ae[:, None, :] * delta[0] + an[None, :, :] * delta[1]).reshape(-1, 8)
        p = (pe[:, None] * pn[None, :]).reshape(-1)
        weights[name] = compress(coeff, p)
    del h
    results = []
    mean_vectors = {}
    columns = np.linspace(0, 540671, 32, dtype=int)
    for name, (coeff, p) in weights.items():
        models = [
            ("sgd_unclipped", None),
            ("sgd_clip1", 1.0),
            ("sgd_clip0.1", 0.1),
            ("sgd_clip0.01", 0.01),
            ("adam_clip1", 1.0),
            ("adam_clip0.1", 0.1),
            ("adam_clip0.01", 0.01),
        ]
        accum = {
            key: {
                "mean": np.zeros(540672),
                "second": 0.0,
                "projected_second": np.zeros((32, 32)),
                "clipped_probability": 0.0,
            }
            for key, _ in models
        }
        normmin = float("inf")
        normmax = 0
        for start in range(0, len(p), 16):
            g = complete[None, :] + coeff[start : start + 16] @ basis
            w = p[start : start + 16]
            norm = np.linalg.norm(g, axis=1)
            normmin = min(normmin, float(norm.min()))
            normmax = max(normmax, float(norm.max()))
            for key, clip in models:
                u = (
                    g
                    if clip is None
                    else g * np.minimum(1, clip / np.maximum(norm, 1e-300))[:, None]
                )
                if key.startswith("adam"):
                    u = u / (np.abs(u) + 1e-08)
                u = -0.0001 * u
                row = accum[key]
                row["mean"] += w @ u
                row["second"] += float(w @ (u * u).sum(1))
                projected = u[:, columns]
                row["projected_second"] += projected.T * w @ projected
                if clip is not None:
                    row["clipped_probability"] += float(w @ (norm > clip))
        for key, _ in models:
            row = accum[key]
            mu = row["mean"]
            mean_vectors[name + "__" + key] = mu
            results.append(
                {
                    "law": name,
                    "update": key,
                    "distinct_label_coefficient_routes": len(p),
                    "original_joint_routes": 65536
                    if name == "independent"
                    else len(laws["expert"][1]) * len(laws["normal"][1]),
                    "mean_update_norm": float(np.linalg.norm(mu)),
                    "update_covariance_trace": row["second"] - float(mu @ mu),
                    "projected_covariance": (
                        row["projected_second"] - np.outer(mu[columns], mu[columns])
                    ).tolist(),
                    "probability_clipping_active": row["clipped_probability"],
                    "raw_gradient_norm_range": [normmin, normmax],
                    "mean_update_difference_from_independent": float(
                        np.linalg.norm(mu - mean_vectors["independent__" + key])
                    )
                    if name != "independent"
                    else 0,
                }
            )
        print(
            json.dumps(
                {
                    "law": name,
                    "unique_gradient_routes": len(p),
                    "gradient_norm_min": normmin,
                    "gradient_norm_max": normmax,
                }
            ),
            flush=True,
        )
    a = next(
        (r for r in results if r["law"] == "independent" and r["update"] == "sgd_unclipped")
    )
    b = next(
        (
            r
            for r in results
            if r["law"] == "covariance_preserving" and r["update"] == "sgd_unclipped"
        )
    )
    assert (
        b["mean_update_difference_from_independent"] < 1e-10
        and abs(a["update_covariance_trace"] - b["update_covariance_trace"]) < 1e-10
    )
    fixture = {
        "independent_like": {"g": [-2, 0, 2], "p": [0.25, 0.5, 0.25]},
        "moment_match": {"g": [-1, 2], "p": [2 / 3, 1 / 3]},
    }
    for r in fixture.values():
        x = np.array(r["g"])
        p = np.array(r["p"])
        r.update(
            mean=float(p @ x),
            second=float(p @ (x * x)),
            clip1_mean=float(p @ np.clip(x, -1, 1)),
            first_adam_mean=float(p @ (x / (abs(x) + 1e-08))),
        )
    assert (
        abs(fixture["independent_like"]["mean"] - fixture["moment_match"]["mean"]) < 1e-12
        and fixture["independent_like"]["second"] == fixture["moment_match"]["second"]
    )
    return (results, mean_vectors, fixture, moments)
