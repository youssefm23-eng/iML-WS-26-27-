"""Plan 1: CFI of sqft_living on King County house sales with four samplers.

Usage::

    python scripts/run_cfi.py [--repeats 20] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from iml_fool_methods.experiments import cfi_house


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=20, help="repetitions per sampler (m)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/cfi"))
    args = parser.parse_args()

    summary = cfi_house.run(output_dir=args.output, n_repeats=args.repeats, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
