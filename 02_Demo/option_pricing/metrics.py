"""Error and financial consistency checks; predictions are never clipped."""

import numpy as np

from .pricing import call_bounds


def error_metrics(reference, prediction, strike):
    reference = np.atleast_1d(np.asarray(reference, dtype=float))
    prediction = np.atleast_1d(np.asarray(prediction, dtype=float))
    strike = np.asarray(strike, dtype=float)
    if reference.ndim != 1 or prediction.shape != reference.shape:
        raise ValueError("Reference and prediction must be one-dimensional vectors of equal length.")
    if strike.ndim > 1 or (strike.ndim == 1 and strike.shape != reference.shape):
        raise ValueError("Strike must be a scalar or have the same shape as reference.")
    strike = np.broadcast_to(strike, reference.shape)
    if reference.size == 0 or not all(np.isfinite(a).all() for a in (reference, prediction, strike)):
        raise ValueError("Metrics require nonempty finite arrays.")
    if np.any(strike <= 0):
        raise ValueError("Strike must be positive.")
    error = prediction - reference
    absolute = np.abs(error)
    return {
        "n": int(reference.size),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "max_abs_error": float(absolute.max()),
        "p95_abs_error": float(np.quantile(absolute, .95)),
        "bias": float(error.mean()),
        "normalized_mae": float(np.mean(absolute / strike)),
        "normalized_rmse": float(np.sqrt(np.mean((error / strike)**2))),
    }


def bound_metrics(frame, prediction, tolerance=1e-8):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all() or not len(frame):
        raise ValueError("Bound checks require one finite prediction per nonempty input row.")
    lower, upper = call_bounds(
        frame.S.to_numpy(), frame.K.to_numpy(), frame["T"].to_numpy(),
        frame.r.to_numpy(), frame.sigma.to_numpy(), frame.q.to_numpy(),
    )
    below = prediction < lower - tolerance
    above = prediction > upper + tolerance
    return {
        "lower_bound_violations": int(below.sum()),
        "upper_bound_violations": int(above.sum()),
        "bound_violation_rate": float(np.mean(below | above)),
    }
