import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def transformed(score, c):
    x = (score - c["center"]) / c["scale"] if c["scale"] > 1e-10 else np.zeros_like(score)
    return c["intercept"] + c["slope"] * x


def losses(score, target):
    return (np.logaddexp(0.0, score) - target * score, (expit(score) - target) ** 2)


def fit(score, target, weight):
    center = float(weight @ score)
    scale = float(np.sqrt(weight @ (score - center) ** 2))
    x = (score - center) / scale if scale > 1e-10 else np.zeros_like(score)

    def objective(b):
        z = b[0] + b[1] * x
        residual = weight * (expit(z) - target)
        return (
            float(weight @ (np.logaddexp(0.0, z) - target * z) + 0.0005 * b[1] ** 2),
            np.array([residual.sum(), residual @ x + 0.001 * b[1]]),
        )

    result = minimize(
        objective,
        np.zeros(2),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-09, "ftol": 1e-13, "maxiter": 500},
    )
    assert result.success and np.max(np.abs(objective(result.x)[1])) < 2e-06
    z = result.x[0] + result.x[1] * x
    p = expit(z)
    return {
        "center": center,
        "scale": scale,
        "intercept": float(result.x[0]),
        "slope": float(result.x[1]),
        "development_soft_ce": float(weight @ (np.logaddexp(0.0, z) - target * z)),
        "development_expected_binary_brier": float(weight @ (p * p - 2 * target * p + target)),
    }
