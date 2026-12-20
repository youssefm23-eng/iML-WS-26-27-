"""Run all three experiments with their default settings (PIMP takes the longest, a few minutes).

Usage::

    python scripts/run_all.py
"""

from __future__ import annotations

import time

from iml_fool_methods.experiments import cfi_house, loco_diamonds, pfi_credit


def main() -> None:
    for name, experiment in [("CFI", cfi_house), ("LOCO", loco_diamonds), ("PFI + PIMP", pfi_credit)]:
        start = time.perf_counter()
        print(f"== {name}", flush=True)
        experiment.run()
        print(f"   done in {time.perf_counter() - start:.0f} s", flush=True)
    print("Tables, figures and summary.json files are in results/.")


if __name__ == "__main__":
    main()
