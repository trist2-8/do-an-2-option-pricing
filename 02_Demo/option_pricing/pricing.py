"""European call prices under a constant-parameter lognormal model.

Rates and volatility use annual units. ``q`` is a continuous dividend yield.
The Monte Carlo estimator samples the exact terminal stock distribution; it
therefore has sampling error but no time-discretization error.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class MCResult:
    """A Monte Carlo estimate and its approximate 95% confidence interval.

    For antithetic sampling, ``n_paths`` counts terminal stock values and
    ``independent_samples`` counts independent pair averages. Standard error
    and the confidence interval use those averages, not individual paths.
    """

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    independent_samples: int


def _parameters(S, K, T, r, sigma, q):
    try:
        values = np.broadcast_arrays(
            *[np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q)]
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Parameters must be numeric and broadcastable.") from exc
    if any(not np.all(np.isfinite(x)) for x in values):
        raise ValueError("All option parameters must be finite.")
    spot, strike, maturity, _, volatility, _ = values
    if np.any(spot <= 0) or np.any(strike <= 0):
        raise ValueError("S and K must be strictly positive.")
    if np.any(maturity < 0) or np.any(volatility < 0):
        raise ValueError("T and sigma must be nonnegative.")
    return values


def _scalar_parameters(S, K, T, r, sigma, q):
    values = _parameters(S, K, T, r, sigma, q)
    if any(x.ndim != 0 for x in values):
        raise ValueError("CRR and Monte Carlo expect scalar option parameters.")
    return tuple(float(x) for x in values)


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _discounted_assets(S, K, T, r, q):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        discounted_spot = S * np.exp(-q * T)
        discounted_strike = K * np.exp(-r * T)
    if not (
        np.all(np.isfinite(discounted_spot))
        and np.all(np.isfinite(discounted_strike))
    ):
        raise ValueError("Discounted asset values exceed floating-point range.")
    return discounted_spot, discounted_strike


def _scalar_or_array(value):
    return float(value) if value.ndim == 0 else value


def call_bounds(S, K, T, r, sigma, q=0.0):
    """Return no-arbitrage lower and upper bounds for a European call.

    ``sigma`` is accepted to share the same input signature as the pricers;
    the bounds do not depend on it. Inputs support NumPy broadcasting.
    """
    S, K, T, r, sigma, q = _parameters(S, K, T, r, sigma, q)
    discounted_spot, discounted_strike = _discounted_assets(S, K, T, r, q)
    lower = np.maximum(discounted_spot - discounted_strike, 0.0)
    return _scalar_or_array(lower), _scalar_or_array(discounted_spot)


def black_scholes_call(S, K, T, r, sigma, q=0.0):
    """Evaluate the Black-Scholes-Merton European call formula.

    Handles expiry and zero volatility by their exact limiting formulas.
    Scalar inputs return a Python float; arrays are broadcast together.
    """
    S, K, T, r, sigma, q = _parameters(S, K, T, r, sigma, q)
    discounted_spot, discounted_strike = _discounted_assets(S, K, T, r, q)
    lower = np.maximum(discounted_spot - discounted_strike, 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        total_volatility = sigma * np.sqrt(T)
    if not np.all(np.isfinite(total_volatility)):
        raise ValueError("Total volatility exceeds floating-point range.")
    price = np.array(lower, copy=True)
    active = (T > 0) & (total_volatility > 0)
    if np.any(active):
        vol = total_volatility[active]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            d1 = (
                (np.log(S[active]) - np.log(K[active])
                 + (r[active] - q[active]) * T[active]) / vol
                + 0.5 * vol
            )
        d2 = d1 - vol
        price[active] = (
            discounted_spot[active] * ndtr(d1)
            - discounted_strike[active] * ndtr(d2)
        )
    # Cancellation in extreme tails can put a result a few ulps below a bound.
    price = np.clip(price, lower, discounted_spot)
    return _scalar_or_array(price)


def crr_call(S, K, T, r, sigma, steps=200, q=0.0):
    """Price a European call by backward induction on a CRR tree.

    Uses O(steps**2) work and O(steps) memory. The risk-neutral probability
    must be in [0, 1]; an invalid tree raises an error rather than clipping it.
    Increasing ``steps`` can restore the CRR no-arbitrage condition.
    """
    S, K, T, r, sigma, q = _scalar_parameters(S, K, T, r, sigma, q)
    steps = _positive_integer(steps, "steps")
    if T == 0 or sigma == 0:
        return black_scholes_call(S, K, T, r, sigma, q)
    dt = T / steps
    log_u = sigma * np.sqrt(dt)
    # Multiplication of numerator and denominator by u avoids subtraction
    # of two nearly equal exponentials when the tree step is small.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        probability = np.expm1((r - q) * dt + log_u) / np.expm1(2 * log_u)
        discount = np.exp(-r * dt)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(
            "CRR risk-neutral probability is outside [0, 1]; increase steps "
            "or check r, q and sigma."
        )
    if not np.isfinite(discount):
        raise ValueError("CRR discount factor exceeds floating-point range.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        terminal_spot = np.exp(
            np.log(S) + (2 * np.arange(steps + 1, dtype=float) - steps) * log_u
        )
    if not np.all(np.isfinite(terminal_spot)):
        raise ValueError("CRR terminal stock values exceed floating-point range.")
    values = np.maximum(terminal_spot - K, 0.0)
    for _ in range(steps):
        values = discount * (
            (1.0 - probability) * values[:-1] + probability * values[1:]
        )
    return float(values[0])


def monte_carlo_call(
    S, K, T, r, sigma, n_paths=10000, q=0.0, seed=None, antithetic=False
):
    """Estimate a call price from exact risk-neutral GBM terminal values.

    The normal 95% interval is an asymptotic approximation and may be poor
    when very few sampled paths finish in the money. Antithetic mode requires
    an even path count >= 4 and estimates variance from independent pairs.
    """
    S, K, T, r, sigma, q = _scalar_parameters(S, K, T, r, sigma, q)
    n_paths = _positive_integer(n_paths, "n_paths", minimum=2)
    if not isinstance(antithetic, (bool, np.bool_)):
        raise ValueError("antithetic must be a boolean.")
    if antithetic and (n_paths % 2 or n_paths < 4):
        raise ValueError("Antithetic sampling requires an even n_paths >= 4.")
    independent_samples = n_paths // 2 if antithetic else n_paths
    if T == 0 or sigma == 0:
        price = black_scholes_call(S, K, T, r, sigma, q)
        return MCResult(price, 0.0, price, price, n_paths, independent_samples)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(independent_samples)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        drift = (r - q - 0.5 * sigma**2) * T
        diffusion = sigma * np.sqrt(T)
        discount = np.exp(-r * T)
        payoffs = discount * np.maximum(S * np.exp(drift + diffusion * z) - K, 0.0)
        if antithetic:
            opposite_payoffs = discount * np.maximum(
                S * np.exp(drift - diffusion * z) - K, 0.0
            )
            payoffs = 0.5 * (payoffs + opposite_payoffs)
    if not np.all(np.isfinite(payoffs)):
        raise ValueError("Monte Carlo payoffs exceed floating-point range.")
    price = float(np.mean(payoffs))
    std_error = float(np.std(payoffs, ddof=1) / np.sqrt(independent_samples))
    half_width = 1.959963984540054 * std_error
    return MCResult(
        price, std_error, price - half_width, price + half_width,
        n_paths, independent_samples,
    )
