"""Run from the repository root: python scripts/run_experiment.py --quick."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Match the single-thread protocol and avoid Windows' retired wmic detection.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from threadpoolctl import threadpool_limits
from option_pricing.experiment import run_experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="European call: ML, CRR, and Monte Carlo")
    parser.add_argument("--quick", action="store_true", help="Small reproducible pilot")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run_experiment(args.output.resolve(), seed=args.seed, quick=args.quick)
