from fractions import Fraction as F

ORDER = ["independent", "random", "degree_greedy", "fee_greedy", "graph_aware"]
TOLERANCES = [F(0), F(1, 1000), F(1, 200), F(1, 100)]


def decide(lower_capacity, budget, lower_cost, ind_cost, candidates, tolerance, earliest=False):
    if lower_capacity > budget:
        return ("infeasible", None)
    for p in candidates if earliest else candidates[:1]:
        if (
            p["hard_capacity"] <= budget
            and p["cost_exact"] - lower_cost <= tolerance * ind_cost
        ):
            return ("certified_stop", p)
    return ("search_required", None)
