"""Fixed-split synthetic experiment with shared contracts across all methods."""

from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .dataset import DOMAINS, FEATURE_NAMES, generate_dataset
from .models import build_models, encode_features, normalized_target, predict_prices
from .metrics import bound_metrics, error_metrics
from .pricing import black_scholes_call, crr_call, monte_carlo_call
from .reporting import create_figures, write_report


def bs_prices(frame):
    return np.asarray(black_scholes_call(
        frame.S.to_numpy(), frame.K.to_numpy(), frame["T"].to_numpy(),
        frame.r.to_numpy(), frame.sigma.to_numpy(), frame.q.to_numpy(),
    ))


def timed_prediction(function, repeats=3):
    """One warmup, then median complete-batch wall time, including wrapper work."""
    prediction = function()
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        prediction = function()
        timings.append(perf_counter() - start)
    return prediction, float(np.median(timings)), timings


def regional_metrics(frame, prediction, method, dataset):
    moneyness = frame.S.to_numpy() / frame.K.to_numpy()
    groups = {
        "all": np.ones(len(frame), dtype=bool),
        "OTM_S_over_K_lt_0.95": moneyness < .95,
        "ATM_0.95_to_1.05": (moneyness >= .95) & (moneyness <= 1.05),
        "ITM_S_over_K_gt_1.05": moneyness > 1.05,
        "T_le_0.25_years": frame["T"].to_numpy() <= .25,
        "T_gt_1_year": frame["T"].to_numpy() > 1,
    }
    records = []
    for region, mask in groups.items():
        if mask.any():
            records.append({"dataset": dataset, "method": method, "region": region,
                            **error_metrics(frame.bs_price.to_numpy()[mask], prediction[mask], frame.K.to_numpy()[mask])})
    return records


def shape_checks(model, frame, name):
    """Local numerical diagnostics, not proofs of global arbitrage freedom."""
    center = predict_prices(model, frame)
    left, right, high_vol = frame.copy(), frame.copy(), frame.copy()
    h = .01 * frame.S.to_numpy()
    left["S"] = frame.S.to_numpy() - h
    right["S"] = frame.S.to_numpy() + h
    high_vol["sigma"] = frame.sigma.to_numpy() + .001
    p_left, p_right = predict_prices(model, left), predict_prices(model, right)
    slope = (p_right - p_left) / (2 * h)
    convexity = p_right - 2 * center + p_left
    vega_difference = predict_prices(model, high_vol) - center
    return {"method": name, "n": len(frame), "spot_relative_step": .01,
            "volatility_step": .001, "price_tolerance": 1e-7,
            "negative_spot_slope_count": int((slope < -1e-7).sum()),
            "spot_slope_above_one_count": int((slope > 1 + 1e-7).sum()),
            "negative_convexity_count": int((convexity < -1e-7).sum()),
            "negative_vega_count": int((vega_difference < -1e-7).sum())}


def convergence_study(seed, quick):
    contracts = [("ATM", 100., 100., 1., .05, .2),
                 ("OTM_short", 90., 100., .1, .03, .25)]
    crr_rows, mc_rows = [], []
    repetitions = 20 if quick else 100
    for contract_id, S, K, T, r, sigma in contracts:
        reference = float(black_scholes_call(S, K, T, r, sigma))
        for steps in [25, 50, 100, 200, 400, 800, 1600]:
            start = perf_counter()
            price = crr_call(S, K, T, r, sigma, steps=steps)
            crr_rows.append({"contract": contract_id, "steps": steps, "bs_price": reference,
                             "price": price, "absolute_error": abs(price-reference),
                             "seconds": perf_counter()-start})
        for antithetic in [False, True]:
            for n_paths in [1000, 5000, 10000, 50000, 100000]:
                prices, standard_errors, hits = [], [], []
                # Different path counts and replications use independent random streams.
                for replication in range(repetitions):
                    stream = np.random.SeedSequence([seed, n_paths, replication,
                                                    int(antithetic), int(S)])
                    result = monte_carlo_call(S, K, T, r, sigma, n_paths=n_paths,
                                              seed=stream, antithetic=antithetic)
                    prices.append(result.price)
                    standard_errors.append(result.std_error)
                    hits.append(result.ci_low <= reference <= result.ci_high)
                errors = np.asarray(prices) - reference
                mc_rows.append({"contract": contract_id, "antithetic": antithetic,
                                "n_paths": n_paths, "replications": repetitions,
                                "empirical_rmse": float(np.sqrt(np.mean(errors**2))),
                                "mean_std_error": float(np.mean(standard_errors)),
                                "empirical_bias": float(errors.mean()),
                                "ci_coverage": float(np.mean(hits))})
    return pd.DataFrame(crr_rows), pd.DataFrame(mc_rows)


def run_experiment(output: Path, seed=42, quick=True):
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    started = perf_counter()
    n_total, n_ood, n_benchmark = (8000, 1000, 96) if quick else (40000, 4000, 256)
    config = {"seed": seed, "quick": quick, "n_total_in_domain": n_total,
              "split_fractions": [.70, .15, .15], "n_ood": n_ood,
              "n_benchmark": n_benchmark, "crr_steps": [200, 1000],
              "mc_paths": [10000, 50000] if quick else [10000, 100000],
              "timing_repeats": 3, "thread_limit": 1,
              "domains": DOMAINS, "feature_order": list(FEATURE_NAMES),
              "normalized_target": "C/K", "price_bound_tolerance": 1e-8,
              "q": 0., "reference": "Black-Scholes analytical price",
              "sampling_design": "Latin hypercube followed by fixed random split; not independent IID draws",
              "ood_axis": "sigma in [0.60, 0.90]; other input ranges unchanged",
              "selection_rule": "minimum validation RMSE in price units",
              "created_utc": datetime.now(timezone.utc).isoformat()}
    generation_start = perf_counter()
    data = generate_dataset(n_total, seed=seed, domain="train")
    generation_seconds = perf_counter() - generation_start
    order = np.random.default_rng(seed + 1).permutation(n_total)
    n_train, n_validation = int(.70*n_total), int(.15*n_total)
    data["split"] = "test"
    data.loc[order[:n_train], "split"] = "train"
    data.loc[order[n_train:n_train+n_validation], "split"] = "validation"
    data.insert(0, "contract_id", np.arange(n_total))
    train = data.loc[data.split == "train"].copy()
    validation = data.loc[data.split == "validation"].copy()
    test = data.loc[data.split == "test"].copy()
    data.to_csv(output / "dataset_in_domain.csv", index=False)
    print(f"Data: train={len(train)}, validation={len(validation)}, test={len(test)}", flush=True)

    training_records, fitted = [], {}
    X_train, y_train = encode_features(train), normalized_target(train)
    for name, model in build_models(seed=seed, quick=quick).items():
        fit_start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
        fit_seconds = perf_counter() - fit_start
        validation_prediction = predict_prices(model, validation)
        metrics = error_metrics(validation.bs_price.to_numpy(), validation_prediction,
                                validation.K.to_numpy())
        training_records.append({"method": name, "fit_seconds": fit_seconds,
                                 "validation_rmse": metrics["rmse"],
                                 "validation_mae": metrics["mae"],
                                 "warnings": " | ".join(str(w.message) for w in caught)})
        fitted[name] = model
        joblib.dump(model, output / "models" / f"{name}.joblib")
        print(f"Trained {name}: {fit_seconds:.2f}s; validation RMSE={metrics['rmse']:.6f}", flush=True)
    training = pd.DataFrame(training_records)
    selected = str(training.sort_values("validation_rmse").iloc[0].method)
    training.to_csv(output / "training.csv", index=False)
    config["selected_model"] = selected
    print(f"Selected using validation only: {selected}", flush=True)

    # Test and OOD labels are used for reporting after model selection is complete.
    ood = generate_dataset(n_ood, seed=seed + 2, domain="ood")
    ood.to_csv(output / "dataset_ood.csv", index=False)
    evaluation_rows, regional_rows, shape_rows = [], [], []
    for dataset_name, frame in [("in_domain_test", test), ("ood_sigma", ood)]:
        predictions = frame.copy()
        for name, model in fitted.items():
            prediction, seconds, _ = timed_prediction(lambda: predict_prices(model, frame))
            predictions[name] = prediction
            evaluation_rows.append({"dataset": dataset_name, "method": name,
                                    **error_metrics(frame.bs_price.to_numpy(), prediction, frame.K.to_numpy()),
                                    **bound_metrics(frame, prediction),
                                    "batch_seconds": seconds})
            regional_rows.extend(regional_metrics(frame, prediction, name, dataset_name))
            shape_rows.append({"dataset": dataset_name, **shape_checks(model, frame, name)})
        predictions.to_csv(output / f"predictions_{dataset_name}.csv", index=False)
    evaluation = pd.DataFrame(evaluation_rows)
    evaluation.to_csv(output / "evaluation.csv", index=False)
    pd.DataFrame(regional_rows).to_csv(output / "regional_errors.csv", index=False)
    pd.DataFrame(shape_rows).to_csv(output / "shape_checks.csv", index=False)

    selected_indices = np.sort(np.random.default_rng(seed + 3).choice(len(test), n_benchmark, replace=False))
    benchmark = test.iloc[selected_indices].copy()
    reference, strike = benchmark.bs_price.to_numpy(), benchmark.K.to_numpy()
    predictions = benchmark.copy()
    benchmark_rows, raw_timings, ci_rows = [], [], []

    def add_benchmark(name, function):
        prediction, seconds, timings = timed_prediction(function, config["timing_repeats"])
        predictions[name] = prediction
        benchmark_rows.append({"method": name, **error_metrics(reference, prediction, strike),
                               **bound_metrics(benchmark, prediction), "batch_seconds": seconds,
                               "microseconds_per_option": seconds / len(benchmark) * 1e6})
        raw_timings.extend({"method": name, "repeat": i, "batch_seconds": t}
                           for i, t in enumerate(timings))

    add_benchmark("black_scholes", lambda: bs_prices(benchmark))
    for name, model in fitted.items():
        add_benchmark(name, lambda model=model: predict_prices(model, benchmark))
    records = list(benchmark.itertuples(index=False))
    for steps in config["crr_steps"]:
        add_benchmark(f"crr_{steps}", lambda steps=steps: np.asarray([
            crr_call(row.S, row.K, row.T, row.r, row.sigma, steps=steps, q=row.q)
            for row in records]))
    for antithetic in [False, True]:
        for n_paths in config["mc_paths"]:
            name = f"mc_{'antithetic' if antithetic else 'plain'}_{n_paths}"

            def estimate(n_paths=n_paths, antithetic=antithetic):
                return [monte_carlo_call(row.S, row.K, row.T, row.r, row.sigma,
                                        n_paths=n_paths, q=row.q,
                                        seed=seed + 10000 + int(row.contract_id),
                                        antithetic=antithetic) for row in records]

            add_benchmark(name, lambda: np.asarray([r.price for r in estimate()]))
            # Same streams as timed inference; repeated timings do not add accuracy replications.
            estimates = estimate()
            for row, result in zip(records, estimates):
                ci_rows.append({"method": name, "contract_id": int(row.contract_id),
                                "bs_price": row.bs_price, **asdict(result),
                                "ci_covers_bs": result.ci_low <= row.bs_price <= result.ci_high})
    comparison = pd.DataFrame(benchmark_rows)
    comparison.to_csv(output / "comparison.csv", index=False)
    predictions.to_csv(output / "predictions_comparison.csv", index=False)
    pd.DataFrame(raw_timings).to_csv(output / "timings.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(output / "mc_confidence_intervals.csv", index=False)
    print("Completed shared-contract comparison; running convergence checks", flush=True)

    crr_convergence, mc_convergence = convergence_study(seed, quick)
    crr_convergence.to_csv(output / "convergence_crr.csv", index=False)
    mc_convergence.to_csv(output / "convergence_mc.csv", index=False)
    create_figures(output, comparison, predictions, crr_convergence, mc_convergence, selected)
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "joblib", "threadpoolctl"]}
    config.update({"python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor(), "packages": versions,
                   "dataset_generation_seconds": generation_seconds,
                   "total_wall_seconds_before_report": perf_counter()-started})
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "model_parameters.json").write_text(json.dumps(
        {name: model.get_params(deep=True) for name, model in fitted.items()},
        indent=2, default=str), encoding="utf-8")
    (output / "requirements-tested.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in versions.items()) + "\n", encoding="utf-8")
    write_report(output, config, training, evaluation, comparison, mc_convergence)
    print(f"Saved experiment to {output}", flush=True)
