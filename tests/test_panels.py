import unittest
from fractions import Fraction
from itertools import combinations, product

from elicitation.panels.fixtures import route_lp
from elicitation.panels.optimization import optimize
from elicitation.panels.sampling import full_lift


class CountTests(unittest.TestCase):
    def test_ordered_pairs(self):
        fees = [Fraction(1, 2), 1, 2]
        for r in [1, 2]:
            inputs = (3, 3, r, fees, [3] * 3, 3)
            result = optimize(*inputs)
            self.assertEqual(Fraction(result["value"]), Fraction(route_lp(*inputs)["value"]))
            routes, weights = full_lift(result)
            for i, j in combinations(range(3), 2):
                for a, b in product(range(3), repeat=2):
                    mass = sum(
                        (p for path, p in zip(routes, weights) if path[i] == a and path[j] == b)
                    )
                    self.assertEqual(mass, Fraction(1, 9))

    def test_joint_workload_limit(self):
        self.assertEqual(
            optimize(5, 32, 4, [1] * 5, [26, 26, 32, 32, 32], 5)["status"], "infeasible"
        )

    def test_census(self):
        decision = optimize(3, 1, 3, [1, 2, 3], [1, 1, 1], 3)
        self.assertEqual(Fraction(decision["value"]), 6)
