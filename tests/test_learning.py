import unittest

import numpy as np

from elicitation.alignment.metrics import losses, transformed


class PredictionTests(unittest.TestCase):
    def test_extreme_scores(self):
        ce, mse = losses(np.array([-1000.0, 1000.0]), np.array([0.0, 1.0]))
        np.testing.assert_allclose(ce, 0.0, atol=1e-12)
        np.testing.assert_allclose(mse, 0.0, atol=1e-12)

    def test_constant(self):
        c = {"center": 2, "scale": 0, "slope": 4, "intercept": -0.5}
        np.testing.assert_allclose(transformed(np.arange(8), c), -0.5)
