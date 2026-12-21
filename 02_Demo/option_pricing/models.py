"""Fixed baseline learners; all fitted preprocessing stays inside a pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import encode_features, normalized_target


def build_models(seed: int = 42, quick: bool = True) -> dict[str, object]:
    """Create fresh estimators that predict the normalized price C/K.

    Hyperparameters are fixed baseline choices. Each learner uses an internal
    holdout of its training rows for early stopping. An external validation set
    should select the learner; the final test set must remain untouched.
    """
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=250 if quick else 500,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1e-4,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            tol=1e-8,
            random_state=seed,
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 64),
                        activation="tanh",
                        solver="adam",
                        alpha=1e-5,
                        batch_size=256,
                        learning_rate_init=0.003,
                        max_iter=300 if quick else 600,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=20,
                        tol=1e-7,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def predict_prices(model: object, frame: pd.DataFrame) -> np.ndarray:
    """Return raw predictions in currency units, retaining bound violations.

    Clipping would hide negative prices or violations of no-arbitrage bounds.
    Such violations should be reported separately during model evaluation.
    """
    normalized_prices = np.asarray(model.predict(encode_features(frame)), dtype=float)
    if normalized_prices.shape != (len(frame),):
        raise ValueError("The regressor must return one scalar price per row.")
    if not np.isfinite(normalized_prices).all():
        raise ValueError("The regressor returned non-finite predictions.")
    return normalized_prices * frame["K"].to_numpy()
