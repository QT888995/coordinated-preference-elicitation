import numpy as np


def paired_differences(rows, saved):
    aggregate = []
    external = "external-replay"
    delta = []
    for r in range(1, 6):
        for model in ["criterion", "generator_pair_only"]:
            for method in ["independent", "moment"]:
                rr = [
                    z
                    for z in rows
                    if z["r"] == r and z["model"] == model and (z["method"] == method)
                ]
                assert len(rr) == 20
                aggregate.append(
                    {
                        "r": r,
                        "model": model,
                        "method": method,
                        "CE": float(np.mean([z["losses"][external]["ce"] for z in rr])),
                        "MSE": float(np.mean([z["losses"][external]["mse"] for z in rr])),
                        "design_seed_CE_range": [
                            float(min((z["losses"][external]["ce"] for z in rr))),
                            float(max((z["losses"][external]["ce"] for z in rr))),
                        ],
                        "query_budget": rr[0]["query_budget"],
                    }
                )
        delta.append(
            np.mean(
                [
                    saved[f"r{r}_seed{seed}_moment_criterion"]
                    - saved[f"r{r}_seed{seed}_independent_criterion"]
                    for seed in range(3, 23)
                ],
                axis=0,
            )
        )
    delta = np.stack(delta, axis=-1)
    assert delta.shape == (2, 60, 5)
    rng = np.random.default_rng(2_026_120_329)
    bootstrap = np.empty((5000, 2, 5))
    for start in range(0, 5000, 100):
        ix = rng.integers(60, size=(100, 60))
        bootstrap[start : start + 100] = np.mean(delta[:, ix, :], axis=2).transpose(1, 0, 2)
    contrasts = []
    for i, r in enumerate(range(1, 6)):
        contrasts.append(
            {
                "r": r,
                "CE_difference_coord_minus_independent": float(delta[0, :, i].mean()),
                "descriptive_simultaneous_95_CE_interval": np.quantile(
                    bootstrap[:, 0, i], [0.005, 0.995]
                ).tolist(),
                "MSE_difference_coord_minus_independent": float(delta[1, :, i].mean()),
                "descriptive_95_MSE_interval": np.quantile(
                    bootstrap[:, 1, i], [0.025, 0.975]
                ).tolist(),
            }
        )
    return (aggregate, delta, contrasts)
