import numpy as np

from elicitation.paths import seed_for


def paired_contrast(first, second, index, split, primary):
    n = len(first[0])
    rng = np.random.default_rng(seed_for(index))
    draws = rng.integers(0, n, size=(10000, n))
    result = {}
    for loss, x, y in zip(("ce", "mse"), first, second):
        gains = x - y
        tail = 0.05 / 6 if primary and split == "multipref" and (loss == "ce") else 0.025
        result[loss + "_gain"] = float(gains.mean())
        result[loss + "_interval"] = np.quantile(
            gains[draws].mean(1), [tail, 1 - tail]
        ).tolist()
    return result
