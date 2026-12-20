"""Plan 3: LOCO of carat on diamonds for a linear model and a random forest.

Usage::

    python scripts/run_loco.py [--folds 10] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from iml_fool_methods.experiments import loco_diamonds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/loco"))
    args = parser.parse_args()

    summary = loco_diamonds.run(output_dir=args.output, n_splits=args.folds, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
