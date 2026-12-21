"""Numerical and statistical checks for the pricing methods."""

import unittest

import numpy as np

from option_pricing.pricing import (
    black_scholes_call,
    call_bounds,
    crr_call,
    monte_carlo_call,
)


class BlackScholesTests(unittest.TestCase):
    def test_known_at_the_money_price(self):
        price = black_scholes_call(100, 100, 1, 0.05, 0.2)
        self.assertAlmostEqual(price, 10.450583572185565, places=11)

    def test_expiry_and_zero_volatility_are_exact(self):
        self.assertEqual(black_scholes_call(120, 100, 0, 0.05, 0.2), 20.0)
        self.assertEqual(black_scholes_call(80, 100, 0, 0.05, 0.2), 0.0)
        expected = max(110 * np.exp(-0.03 * 2) - 100 * np.exp(-0.05 * 2), 0)
        self.assertAlmostEqual(
            black_scholes_call(110, 100, 2, 0.05, 0, q=0.03), expected
        )

    def test_broadcasting_and_financial_bounds(self):
        spot = np.array([[50.0], [100.0], [150.0]])
        maturity = np.array([0, 0.01, 1, 3])
        price = black_scholes_call(spot, 100, maturity, -0.02, 0.3, q=0.04)
        lower, upper = call_bounds(spot, 100, maturity, -0.02, 0.3, q=0.04)
        self.assertEqual(price.shape, (3, 4))
        self.assertTrue(np.all(price >= lower))
        self.assertTrue(np.all(price <= upper))
        self.assertTrue(np.all(np.diff(price, axis=0) >= 0))

    def test_scale_homogeneity(self):
        base = black_scholes_call(110, 100, 0.4, 0.03, 0.2, q=0.01)
        scaled = black_scholes_call(770, 700, 0.4, 0.03, 0.2, q=0.01)
        self.assertAlmostEqual(scaled, 7 * base, places=11)

    def test_invalid_inputs(self):
        for arguments in [
            (0, 100, 1, 0.05, 0.2),
            (100, -1, 1, 0.05, 0.2),
            (100, 100, -1, 0.05, 0.2),
            (100, 100, 1, 0.05, -0.2),
            (100, 100, 1, np.nan, 0.2),
            (100, 100, np.inf, 0.05, 0.2),
        ]:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    black_scholes_call(*arguments)


class CRRTests(unittest.TestCase):
    def test_convergence_to_analytic_price(self):
        arguments = (100, 100, 1, 0.05, 0.2)
        exact = black_scholes_call(*arguments)
        coarse_error = abs(crr_call(*arguments, steps=25) - exact)
        fine_error = abs(crr_call(*arguments, steps=1000) - exact)
        self.assertLess(fine_error, coarse_error)
        self.assertLess(fine_error, 0.003)

    def test_dividend_and_negative_rate_case(self):
        arguments = (115, 100, 1.5, -0.01, 0.35)
        exact = black_scholes_call(*arguments, q=0.03)
        self.assertAlmostEqual(
            crr_call(*arguments, steps=1500, q=0.03), exact, delta=0.006
        )

    def test_tree_matches_one_step_replication(self):
        S, K, T, r, sigma, q = 100, 105, 0.5, 0.04, 0.3, 0.02
        u = np.exp(sigma * np.sqrt(T))
        d = 1 / u
        p = (np.exp((r - q) * T) - d) / (u - d)
        expected = np.exp(-r * T) * (
            p * max(S * u - K, 0) + (1 - p) * max(S * d - K, 0)
        )
        self.assertAlmostEqual(crr_call(S, K, T, r, sigma, steps=1, q=q), expected)

    def test_expiry_and_deterministic_limit(self):
        self.assertEqual(crr_call(110, 100, 0, 0.05, 0.2), 10.0)
        self.assertAlmostEqual(
            crr_call(100, 100, 1, 0.05, 0, q=0.02),
            black_scholes_call(100, 100, 1, 0.05, 0, q=0.02),
        )

    def test_invalid_probability_is_not_clipped(self):
        with self.assertRaisesRegex(ValueError, "increase steps"):
            crr_call(100, 100, 1, 1, 0.01, steps=1)

    def test_step_validation(self):
        for steps in (0, -1, 2.5, True):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                crr_call(100, 100, 1, 0.05, 0.2, steps=steps)


class MonteCarloTests(unittest.TestCase):
    def test_seeded_estimate_is_close_and_reproducible(self):
        arguments = (100, 100, 1, 0.05, 0.2)
        first = monte_carlo_call(*arguments, n_paths=100000, seed=2026)
        second = monte_carlo_call(*arguments, n_paths=100000, seed=2026)
        self.assertEqual(first, second)
        self.assertEqual(first.independent_samples, 100000)
        self.assertGreater(first.std_error, 0)
        self.assertLess(
            abs(first.price - black_scholes_call(*arguments)), 4 * first.std_error
        )
        self.assertAlmostEqual(
            first.ci_high - first.price, 1.959963984540054 * first.std_error
        )

    def test_antithetic_standard_error_uses_independent_pairs(self):
        n_paths, seed = 10000, 91
        result = monte_carlo_call(
            100, 100, 1, 0.05, 0.2,
            n_paths=n_paths, seed=seed, antithetic=True,
        )
        z = np.random.default_rng(seed).standard_normal(n_paths // 2)
        positive = np.exp(-0.05) * np.maximum(100 * np.exp(0.03 + 0.2 * z) - 100, 0)
        negative = np.exp(-0.05) * np.maximum(100 * np.exp(0.03 - 0.2 * z) - 100, 0)
        pair_means = 0.5 * (positive + negative)
        self.assertAlmostEqual(result.price, np.mean(pair_means), places=12)
        self.assertAlmostEqual(
            result.std_error, np.std(pair_means, ddof=1) / np.sqrt(n_paths // 2),
            places=12,
        )
        self.assertEqual(result.independent_samples, n_paths // 2)

    def test_antithetic_reduces_error_for_vanilla_call(self):
        plain = monte_carlo_call(100, 100, 1, 0.05, 0.2, n_paths=50000, seed=42)
        paired = monte_carlo_call(
            100, 100, 1, 0.05, 0.2, n_paths=50000, seed=42, antithetic=True
        )
        self.assertLess(paired.std_error, plain.std_error)

    def test_deterministic_case_has_zero_error(self):
        result = monte_carlo_call(110, 100, 1, 0.05, 0, q=0.02, seed=1)
        exact = black_scholes_call(110, 100, 1, 0.05, 0, q=0.02)
        self.assertEqual(result.price, exact)
        self.assertEqual(result.std_error, 0)
        self.assertEqual(result.ci_low, result.ci_high)

    def test_path_count_validation(self):
        for count in (0, 1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                monte_carlo_call(100, 100, 1, 0.05, 0.2, n_paths=count)
        for count in (2, 3, 5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                monte_carlo_call(
                    100, 100, 1, 0.05, 0.2, n_paths=count, antithetic=True
                )


if __name__ == "__main__":
    unittest.main()
