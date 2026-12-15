import numpy as np
from scipy.special import expit

from .metrics import fit


def calibrate(score, target, weight):
    result = fit(score, target, weight)
    result.pop("development_expected_binary_brier")
    standardized = (
        (score - result["center"]) / result["scale"]
        if result["scale"] > 1e-10
        else np.zeros_like(score)
    )
    p = expit(result["intercept"] + result["slope"] * standardized)
    result["development_consensus_mse"] = float(weight @ (p - target) ** 2)
    return result
