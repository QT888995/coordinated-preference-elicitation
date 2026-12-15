from collections import defaultdict

import numpy as np


def brief_counts(tasks, indices):
    result = defaultdict(int)
    for i in indices:
        result[tasks[i]["canonical"]] += 1
    return result


def propagate(models, train, target, values, partitions, tasks):
    maps = {}
    expectation = []
    for name, features in models.items():
        xt = features[train]
        penalty = np.eye(xt.shape[1])
        penalty[0, 0] = 0
        linear = np.linalg.solve(xt.T @ xt + penalty, xt.T)
        theta = linear @ target[train]
        maps[name] = (features, linear)
        for split, indices in partitions.items():
            counts = brief_counts(tasks, indices)
            weights = np.array(
                [1 / (len(counts) * counts[tasks[i]["canonical"]]) for i in indices]
            )
            hat = features[indices] @ theta
            bias = float(weights @ ((hat - target[indices]) ** 2).mean(1))
            influence = features[indices] @ linear
            for r in range(1, 6):
                variance = (
                    ((values[train] - target[train, None, :]) ** 2).mean(1).mean(1)
                    * (5 - r)
                    / (4 * r)
                )
                noise = float(weights @ (influence * influence @ variance))
                expectation.append(
                    {
                        "head": name,
                        "split": split,
                        "r": r,
                        "complete_census_head_mse": bias,
                        "exact_sampling_mse": noise,
                        "exact_expected_total_mse": bias + noise,
                        "independent_and_moment_equal": True,
                    }
                )
    return (maps, expectation)
