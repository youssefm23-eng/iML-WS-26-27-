"""Plan 2: PFI under accuracy vs. log-loss and PIMP on the credit-card default data.

Usage::

    python scripts/run_pfi_pimp.py [--rounds 100] [--repeats 5] [--seed 0] [--highlight PAY_5] [--contrast PAY_AMT5] [--reuse-null]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from iml_fool_methods.experiments import pfi_credit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=100, help="PIMP refits on shuffled labels (m)")
    parser.add_argument("--repeats", type=int, default=5, help="permutations per feature")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--highlight", default=None, help="feature for the PIMP figure (default: chosen from data)")
    parser.add_argument("--contrast", default=None, help="feature for the second PIMP figure (default: chosen from data)")
    parser.add_argument("--output", type=Path, default=Path("results/pfi_pimp"))
    parser.add_argument("--reuse-null", action="store_true", help="load the saved PIMP null instead of refitting")
    args = parser.parse_args()

    summary = pfi_credit.run(
        output_dir=args.output,
        n_repeats=args.repeats,
        n_rounds=args.rounds,
        seed=args.seed,
        highlight=args.highlight,
        contrast=args.contrast,
        reuse_null=args.reuse_null,
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
