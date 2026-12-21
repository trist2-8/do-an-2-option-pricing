"""A single contract for checking formulas by hand."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from option_pricing.pricing import black_scholes_call, crr_call, monte_carlo_call


if __name__ == "__main__":
    # Time is in years; r and sigma are annual decimal values.
    S, K, T, r, sigma = 100., 100., 1., .05, .20
    reference = black_scholes_call(S, K, T, r, sigma)
    print(f"S={S}, K={K}, T={T}, r={r}, sigma={sigma}")
    print(f"Black-Scholes: {reference:.10f}")
    for steps in [50, 200, 1000]:
        price = crr_call(S, K, T, r, sigma, steps=steps)
        print(f"CRR steps={steps:4d}: {price:.10f}; absolute error={abs(price-reference):.6f}")
    for antithetic in [False, True]:
        result = monte_carlo_call(S, K, T, r, sigma, n_paths=100000,
                                  seed=42, antithetic=antithetic)
        print(f"MC antithetic={antithetic}: {result.price:.10f}; SE={result.std_error:.6f}; "
              f"approximate 95% CI=[{result.ci_low:.6f}, {result.ci_high:.6f}]")
