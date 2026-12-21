"""Run the saved pricing models on one contract or a shareable input CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from option_pricing.dataset import encode_features
from option_pricing.models import predict_prices
from option_pricing.pricing import (
    black_scholes_call,
    call_bounds,
    crr_call,
    monte_carlo_call,
)

PARAMETERS = ["S", "K", "T", "r", "sigma", "q"]
MODEL_NAMES = ["hist_gradient_boosting", "mlp"]
BOUND_TOLERANCE = 1e-8


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Demo: Black-Scholes, CRR, Monte Carlo, HGB va MLP (q=0)."
    )
    parser.add_argument("--input", type=Path, help="CSV voi S,K,T,r,sigma; q mac dinh 0")
    parser.add_argument("--output", type=Path, default=Path("demo_output"), help="Thu muc ket qua")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "results/full/models")
    for name, value in [("S", 100.0), ("K", 100.0), ("T", 1.0), ("r", 0.05), ("sigma", 0.20), ("q", 0.0)]:
        parser.add_argument(f"--{name}", type=float, default=value)
    parser.add_argument("--crr-steps", type=int, default=1000)
    parser.add_argument("--mc-paths", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def load_inputs(args):
    if args.crr_steps < 1:
        raise ValueError("--crr-steps phai >= 1.")
    if args.mc_paths < 4 or args.mc_paths % 2:
        raise ValueError("--mc-paths phai la so chan >= 4 de chay MC doi ngau.")
    if args.seed < 0:
        raise ValueError("--seed phai >= 0.")
    if args.input is None:
        frame = pd.DataFrame([{name: getattr(args, name) for name in PARAMETERS}])
    else:
        frame = pd.read_csv(args.input, encoding="utf-8-sig")
        required = set(PARAMETERS) - {"q"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"CSV thieu cot: {', '.join(sorted(missing))}.")
        if "q" not in frame:
            frame["q"] = 0.0
    if frame.empty:
        raise ValueError("CSV phai co it nhat mot hop dong.")
    for name in PARAMETERS:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    # Reuse the exact validation used by the training feature encoder.
    encode_features(frame)
    if "contract_id" not in frame:
        frame.insert(0, "contract_id", [f"contract_{i + 1:03d}" for i in range(len(frame))])
    if frame.contract_id.isna().any() or frame.contract_id.astype(str).duplicated().any():
        raise ValueError("contract_id phai khac rong va khong trung nhau.")
    frame["contract_id"] = frame.contract_id.astype(str)
    if frame.contract_id.str.strip().eq("").any():
        raise ValueError("contract_id phai khac rong.")
    return frame


def load_saved_models(models_dir):
    config_path = models_dir.parent / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Thieu {config_path}; can cau hinh di kem cac mo hinh.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    saved_version = config["packages"]["scikit-learn"]
    if sklearn.__version__ != saved_version:
        raise ValueError(
            f"Mo hinh duoc luu voi scikit-learn {saved_version}, dang chay {sklearn.__version__}. "
            "Cai requirements-tested.txt di kem, hoac huan luyen lai va dung --models-dir."
        )
    if config.get("q") != 0.0 or config.get("feature_order") != ["log_moneyness", "T", "r", "sigma"]:
        raise ValueError("Cau hinh mo hinh khong khop demo bon dac trung, q=0.")
    models = {}
    hashes = {}
    for name in MODEL_NAMES:
        path = models_dir / f"{name}.joblib"
        if not path.is_file():
            raise ValueError(f"Khong tim thay mo hinh {path}.")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        # joblib uses pickle: load only the supplied, trusted local artifacts.
        models[name] = joblib.load(path)
    return models, config, hashes


def outside_domain(row, domain):
    values = {"moneyness": float(row.S / row.K), "K": float(row.K), "T": float(row.T), "r": float(row.r), "sigma": float(row.sigma)}
    return [
        name for name, value in values.items()
        if value < domain[name][0] - 1e-12 or value > domain[name][1] + 1e-12
    ]


def run_demo(frame, models, domain, args):
    rows = []
    for i, contract in frame.iterrows():
        # Series.T is the transpose property, so access maturity explicitly.
        values = [float(contract[name]) for name in PARAMETERS]
        S, K, T, r, sigma, q = values
        model_frame = frame.loc[[i], PARAMETERS]
        outside = outside_domain(
            argparse.Namespace(S=S, K=K, T=T, r=r, sigma=sigma), domain
        )
        common = {
            "contract_id": contract.contract_id,
            **dict(zip(PARAMETERS, values)),
            "domain_status": "out_of_domain" if outside else "in_domain",
            "out_of_domain_parameters": ";".join(outside),
        }
        if outside:
            print(f"CANH BAO {contract.contract_id}: ngoai mien huan luyen ({', '.join(outside)}).", file=sys.stderr)
        lower, upper = call_bounds(*values)
        start = perf_counter()
        reference = black_scholes_call(*values)
        bs_seconds = perf_counter() - start

        def append(method, price, seconds, mc=None):
            rows.append({
                **common,
                "method": method,
                "price": float(price),
                "bs_price": float(reference),
                "absolute_error": abs(float(price) - reference),
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "below_lower_bound": bool(price < lower - BOUND_TOLERANCE),
                "above_upper_bound": bool(price > upper + BOUND_TOLERANCE),
                "mc_std_error": mc.std_error if mc else None,
                "mc_ci_low_approx95": mc.ci_low if mc else None,
                "mc_ci_high_approx95": mc.ci_high if mc else None,
                "mc_n_paths": mc.n_paths if mc else None,
                "mc_independent_samples": mc.independent_samples if mc else None,
                "demo_seconds": seconds,
            })

        append("black_scholes", reference, bs_seconds)
        start = perf_counter()
        crr_price = crr_call(S, K, T, r, sigma, steps=args.crr_steps, q=q)
        append(f"crr_{args.crr_steps}", crr_price, perf_counter() - start)
        # Same per-contract seed makes repeated demo calls reproducible. The two
        # MC variants share part of their random stream; their errors are not independent.
        seed = args.seed + i
        for antithetic in (False, True):
            start = perf_counter()
            mc = monte_carlo_call(S, K, T, r, sigma, n_paths=args.mc_paths, q=q, seed=seed, antithetic=antithetic)
            append(f"mc_{'antithetic' if antithetic else 'plain'}_{args.mc_paths}", mc.price, perf_counter() - start, mc)
        for name, model in models.items():
            start = perf_counter()
            price = float(predict_prices(model, model_frame)[0])
            append(name, price, perf_counter() - start)
    return pd.DataFrame(rows)


def main(argv=None):
    args = parse_args(argv)
    try:
        frame = load_inputs(args)
        models, config, hashes = load_saved_models(args.models_dir.resolve())
        with threadpool_limits(limits=1):
            result = run_demo(frame, models, config["domains"]["train"], args)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output / "input_contracts.csv", index=False, encoding="utf-8-sig")
        result.to_csv(output / "comparison.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
        metadata = {
            "mode": "saved-model prediction demo; no training performed",
            "input": str(args.input.resolve()) if args.input else "single contract CLI arguments",
            "models_dir": str(args.models_dir.resolve()),
            "model_sha256": hashes,
            "model_training_seed": config["seed"],
            "model_selection": config["selected_model"],
            "feature_order": config["feature_order"],
            "normalized_target": config["normalized_target"],
            "training_domain": config["domains"]["train"],
            "q": 0.0,
            "crr_steps": args.crr_steps,
            "mc_paths": args.mc_paths,
            "mc_seed_rule": f"{args.seed} + zero-based input row index",
            "mc_interval": "normal approximate 95%; antithetic SE uses independent pair averages",
            "bound_tolerance": BOUND_TOLERANCE,
            "prediction_clipping": False,
            "timing_note": "single-call demo timings include feature encoding; not the warmed repeated batch benchmark reported in the thesis",
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        }
        (output / "demo_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("DEMO DINH GIA QUYEN CHON MUA CHAU AU (q=0)")
        if len(frame) == 1:
            print(result[["method", "price", "absolute_error", "below_lower_bound", "above_upper_bound"]].to_string(index=False))
            first = result.iloc[0]
            print(f"Can gia: [{first.lower_bound:.8f}, {first.upper_bound:.8f}]")
            for _, row in result[result.mc_std_error.notna()].iterrows():
                print(f"{row.method}: SE={row.mc_std_error:.8f}; CI95 xap xi=[{row.mc_ci_low_approx95:.8f}, {row.mc_ci_high_approx95:.8f}]")
        else:
            summary = result.groupby("method", sort=False).agg(
                n=("price", "size"), mae=("absolute_error", "mean"),
                max_abs_error=("absolute_error", "max"),
                lower_violations=("below_lower_bound", "sum"),
                upper_violations=("above_upper_bound", "sum"),
            )
            print(summary.to_string())
        print("Thoi gian trong CSV chi de theo doi demo; khong dung thay benchmark cua bao cao.")
        print(f"Da ghi {len(result)} dong ket qua tai: {output}")
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"LOI: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
