"""Checks for synthetic-domain separation and normalized ML inputs."""

import unittest

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from option_pricing.dataset import (
    DOMAINS,
    encode_features,
    generate_dataset,
    normalized_target,
)
from option_pricing.models import build_models, predict_prices


class DatasetTests(unittest.TestCase):
    def test_latin_hypercube_is_reproducible_and_unique(self):
        frame = generate_dataset(200, seed=11)
        pd.testing.assert_frame_equal(frame, generate_dataset(200, seed=11))
        self.assertFalse(frame.equals(generate_dataset(200, seed=12)))
        self.assertFalse(frame.duplicated().any())
        self.assertTrue(np.isfinite(frame.to_numpy()).all())
        self.assertTrue((frame["bs_price"] >= 0).all())

    def test_only_volatility_domain_changes_for_ood(self):
        train = generate_dataset(100, seed=5, domain="train")
        ood = generate_dataset(100, seed=5, domain="ood")
        pd.testing.assert_frame_equal(
            train[["S", "K", "T", "r", "q"]],
            ood[["S", "K", "T", "r", "q"]],
        )
        self.assertTrue((train["sigma"] < 0.6).all())
        self.assertTrue((ood["sigma"] >= 0.6).all())
        self.assertTrue((ood["sigma"] < 0.9).all())
        self.assertEqual(DOMAINS["ood"]["T"], DOMAINS["train"]["T"])

    def test_inputs_and_target_obey_price_homogeneity(self):
        frame = generate_dataset(20, seed=3)
        scaled = frame.copy()
        scaled[["S", "K", "bs_price"]] *= 7.0
        np.testing.assert_allclose(encode_features(frame), encode_features(scaled))
        np.testing.assert_allclose(normalized_target(frame), normalized_target(scaled))

    def test_invalid_sample_sizes_or_domain_are_rejected(self):
        for value in (0, -1, 2.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                generate_dataset(value)
        with self.assertRaises(ValueError):
            generate_dataset(10, domain="unknown")

    def test_nonzero_dividend_cannot_be_silently_ignored(self):
        frame = generate_dataset(10)
        frame.loc[0, "q"] = 0.01
        with self.assertRaises(ValueError):
            encode_features(frame)


class LearningTests(unittest.TestCase):
    def test_small_boosting_fit_and_currency_reconstruction(self):
        frame = generate_dataset(300, seed=13)
        model = build_models(seed=13)["hist_gradient_boosting"]
        model.set_params(max_iter=10)
        model.fit(encode_features(frame), normalized_target(frame))
        predicted = predict_prices(model, frame.iloc[:8])
        self.assertEqual(predicted.shape, (8,))
        self.assertTrue(np.isfinite(predicted).all())
        scaled = frame.iloc[:8].copy()
        scaled[["S", "K", "bs_price"]] *= 3
        np.testing.assert_allclose(predict_prices(model, scaled), predicted * 3)

    def test_scaler_is_unfitted_until_training(self):
        model = build_models()["mlp"]
        with self.assertRaises(NotFittedError):
            check_is_fitted(model.named_steps["scaler"])
        frame = generate_dataset(50, seed=22)
        features = encode_features(frame)
        scaler = model.named_steps["scaler"]
        scaler.fit(features[:30])
        np.testing.assert_allclose(scaler.mean_, features[:30].mean(axis=0))

    def test_raw_negative_predictions_are_not_clipped(self):
        class NegativeRegressor:
            def predict(self, features):
                return np.full(len(features), -0.1)

        frame = generate_dataset(10)
        prices = predict_prices(NegativeRegressor(), frame)
        np.testing.assert_allclose(prices, -0.1 * frame["K"].to_numpy())


if __name__ == "__main__":
    unittest.main()
