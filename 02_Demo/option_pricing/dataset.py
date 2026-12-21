"""Synthetic European-call data with an explicit volatility stress domain."""

from __future__ import annotations

import numbers

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .pricing import black_scholes_call


PARAMETER_COLUMNS = ("S", "K", "T", "r", "sigma", "q")
FEATURE_NAMES = ("log_moneyness", "T", "r", "sigma")
DOMAINS = {
    "train": {
        "moneyness": (0.6, 1.4),
        "K": (50.0, 150.0),
        "T": (7.0 / 365.0, 2.0),
        "r": (0.0, 0.08),
        "sigma": (0.08, 0.60),
    },
    "ood": {
        "moneyness": (0.6, 1.4),
        "K": (50.0, 150.0),
        "T": (7.0 / 365.0, 2.0),
        "r": (0.0, 0.08),
        "sigma": (0.60, 0.90),
    },
}


def generate_dataset(
    n_samples: int, seed: int = 42, domain: str = "train"
) -> pd.DataFrame:
    """Sample five parameters by Latin hypercube and label with Black-Scholes.

    ``train`` is the in-distribution parameter domain; it also supplies the
    validation and test splits. ``ood`` changes only the volatility interval.
    This is synthetic pricing data, not observed option-market quotes.
    All times are in years and rates/volatilities are decimal annual values.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral):
        raise ValueError("n_samples must be a positive integer.")
    if n_samples < 1:
        raise ValueError("n_samples must be a positive integer.")
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {tuple(DOMAINS)}.")

    bounds = DOMAINS[domain]
    names = ("moneyness", "K", "T", "r", "sigma")
    lower = np.array([bounds[name][0] for name in names])
    upper = np.array([bounds[name][1] for name in names])
    unit_samples = qmc.LatinHypercube(d=len(names), seed=seed).random(int(n_samples))
    samples = qmc.scale(unit_samples, lower, upper)
    moneyness, strike, maturity, rate, volatility = samples.T
    frame = pd.DataFrame(
        {
            "S": moneyness * strike,
            "K": strike,
            "T": maturity,
            "r": rate,
            "sigma": volatility,
            "q": np.zeros(int(n_samples)),
        }
    )
    frame["bs_price"] = black_scholes_call(
        frame["S"].to_numpy(),
        frame["K"].to_numpy(),
        frame["T"].to_numpy(),
        frame["r"].to_numpy(),
        frame["sigma"].to_numpy(),
        q=0.0,
    )
    return frame


def _validate_parameters(frame: pd.DataFrame) -> None:
    missing = set(PARAMETER_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing parameter columns: {sorted(missing)}")
    parameters = frame.loc[:, PARAMETER_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(parameters).all():
        raise ValueError("Option parameters must all be finite.")
    if (frame["S"] <= 0).any() or (frame["K"] <= 0).any():
        raise ValueError("S and K must be strictly positive.")
    if (frame["T"] < 0).any() or (frame["sigma"] < 0).any():
        raise ValueError("T and sigma must be nonnegative.")
    if (frame["q"] != 0).any():
        raise ValueError("The four-feature learning experiment requires q=0.")


def encode_features(frame: pd.DataFrame) -> np.ndarray:
    """Use price homogeneity to remove the arbitrary currency scale.

    Scaling both S and K by a common factor leaves these four inputs unchanged.
    The learning experiment fixes the dividend yield q at zero.
    """
    _validate_parameters(frame)
    return np.column_stack(
        (
            np.log(frame["S"].to_numpy() / frame["K"].to_numpy()),
            frame["T"].to_numpy(),
            frame["r"].to_numpy(),
            frame["sigma"].to_numpy(),
        )
    ).astype(float, copy=False)


def normalized_target(frame: pd.DataFrame) -> np.ndarray:
    """Return C/K; convert predictions back to currency units using each K."""
    _validate_parameters(frame)
    if "bs_price" not in frame.columns:
        raise ValueError("Missing target column: bs_price")
    prices = frame["bs_price"].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices < 0).any():
        raise ValueError("bs_price must contain finite nonnegative prices.")
    return prices / frame["K"].to_numpy()
