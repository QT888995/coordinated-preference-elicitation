import unittest

from elicitation.alignment.inputs import METHODS, read_design
from elicitation.designs.replay import capacity_series, community


class AllocationTests(unittest.TestCase):
    def test_peaks(self):
        rows = capacity_series()
        for method, value in [("independent", 94), ("graph_aware", 83)]:
            self.assertEqual([r["peak"] for r in rows if r["method"] == method], [value] * 8)

    def test_community(self):
        report = community()
        self.assertEqual(report["peak_lower"], 96)
        self.assertEqual(report["independent_sum"], 6075)
        self.assertEqual(report["coordinated_sums"], [6036, 6036])
        self.assertEqual(report["binding_batches"], 7)

    def test_judgment_budget(self):
        for method in METHODS:
            for seed in (1, 2):
                assignment, _ = read_design(method, seed)
                expected = 4096 if method.endswith("full4") else 3072
                self.assertEqual(assignment["resources"]["labels"], expected)
