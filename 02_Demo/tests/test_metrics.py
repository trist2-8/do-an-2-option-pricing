import unittest

import numpy as np
import pandas as pd

from option_pricing.metrics import bound_metrics, error_metrics


class ErrorMetricTests(unittest.TestCase):
    def test_zero_prices_are_safe_and_error_units_are_explicit(self):
        result = error_metrics([0, 10], [1, 12], [100, 200])
        self.assertAlmostEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(result["normalized_mae"], .01)

    def test_empty_or_nonfinite_data_is_rejected(self):
        for reference, prediction, strike in [([], [], []), ([0], [np.nan], [1]), ([0], [1], [0])]:
            with self.assertRaises(ValueError):
                error_metrics(reference, prediction, strike)

    def test_bound_checks_use_maturity_column_and_retain_raw_violations(self):
        frame = pd.DataFrame({"S": [100., 100., 100.], "K": [100., 100., 100.],
                              "T": [1., 1., 1.], "r": [0., 0., 0.],
                              "sigma": [.2, .2, .2], "q": [0., 0., 0.],
                              "split": ["test", "test", "test"]})
        metrics = bound_metrics(frame, [-1., 10., 101.])
        self.assertEqual(metrics["lower_bound_violations"], 1)
        self.assertEqual(metrics["upper_bound_violations"], 1)
        self.assertAlmostEqual(metrics["bound_violation_rate"], 2 / 3)
        with self.assertRaises(ValueError):
            bound_metrics(frame, np.zeros((3, 1)))

    def test_column_vectors_cannot_silently_broadcast(self):
        with self.assertRaises(ValueError):
            error_metrics([1., 2.], [[1.], [2.]], [100., 100.])


if __name__ == "__main__":
    unittest.main()
