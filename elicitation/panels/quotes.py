from fractions import Fraction as F
from itertools import combinations


def minimax_catalog(policies, lower, upper, rho):
    def cost(row, premium):
        return (
            F(row["expected_fee"])
            + premium * F(row["expected_overflow"])
            + rho * row["reserve"]
        )

    best = [min((cost(row, price) for row in policies)) for price in [lower, upper]]
    regret = [
        [cost(row, price) - value for price, value in zip([lower, upper], best)]
        for row in policies
    ]
    options = [(max(d), [(j, F(1))]) for j, d in enumerate(regret)]
    for i, j in combinations(range(len(policies)), 2):
        a, b = regret[i]
        c, d = regret[j]
        denominator = a - b - (c - d)
        if denominator:
            x = (d - c) / denominator
            if 0 <= x <= 1:
                options.append(
                    (max(x * a + (1 - x) * c, x * b + (1 - x) * d), [(i, x), (j, 1 - x)])
                )
    value, mix = min(options, key=lambda z: (z[0], z[1]))
    mix = [(j, x) for j, x in mix if x]
    assert sum((x for j, x in mix)) == 1
    return {
        "worst_regret": str(value),
        "policy_mixture": [
            {"case": policies[j]["case"], "probability": str(x)} for j, x in mix
        ],
        "expected_reserve": str(sum((x * policies[j]["reserve"] for j, x in mix))),
        "hard_capacity": max((policies[j]["hard_capacity"] for j, x in mix)),
        "expected_fee": str(sum((x * F(policies[j]["expected_fee"]) for j, x in mix))),
        "expected_overflow": str(
            sum((x * F(policies[j]["expected_overflow"]) for j, x in mix))
        ),
        "overflow_probability": str(
            sum((x * F(policies[j]["overflow_probability"]) for j, x in mix))
        ),
        "candidate_policies": len(policies),
        "scope": "finite lawful candidate catalog, before route sampling",
    }
