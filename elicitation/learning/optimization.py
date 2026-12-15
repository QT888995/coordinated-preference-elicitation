import numpy as np
from scipy.special import expit


def fit(x, y):
    p = x.shape[1]
    beta = np.zeros((p, 6))
    penalty = np.r_[0.0, np.ones(p - 1)]
    objective = lambda b: float(
        np.sum(np.logaddexp(0, x @ b) - y * (x @ b)) + 0.5 * np.sum(penalty[:, None] * b * b)
    )
    for iteration in range(100):
        probability = expit(x @ beta)
        grad = x.T @ (probability - y) + penalty[:, None] * beta
        if np.max(abs(grad)) < 1e-10:
            return (
                beta,
                {
                    "iterations": iteration,
                    "gradient_max": float(np.max(abs(grad))),
                    "objective": objective(beta),
                },
            )
        direction = np.column_stack(
            [
                np.linalg.solve(
                    x.T @ ((probability[:, j] * (1 - probability[:, j]))[:, None] * x)
                    + np.diag(penalty),
                    grad[:, j],
                )
                for j in range(6)
            ]
        )
        old = objective(beta)
        scale = 1.0
        for step in range(40):
            candidate = beta - scale * direction
            if (
                objective(candidate)
                <= old - 0.0001 * scale * float(np.sum(grad * direction)) + 1e-12
            ):
                beta = candidate
                break
            scale *= 0.5
        else:
            raise AssertionError("fixed Newton line search failed")
    raise AssertionError("fixed Newton convergence limit reached")
