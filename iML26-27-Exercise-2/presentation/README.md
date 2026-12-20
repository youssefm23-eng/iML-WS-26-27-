# Presentation

Put the PDF of the 5-minute presentation here as `presentation.pdf` (hard cut at 7 minutes).

Suggested outline: one slide per method, each with one figure from `results/` and one sentence.

| # | Slide | Figure | Message |
|---|---|---|---|
| 1 | Setup | – | On real data the true data-generating process is unknown, so each experiment uses a feature whose truth we can prove: an exact formula, a physical relation or a clear mechanism. |
| 2 | CFI | `results/cfi/cfi_bars.png` | sqft_living = sqft_above + sqft_basement, so it has no unique information. Tree samplers still give CFI = 0.024 (depth 2) and 0.0059 (depth 4); only the exact sampler gives 0. |
| 3 | PFI | `results/pfi_pimp/pfi_three_numbers.png` | Shuffling PAY_5 moves default probabilities by 1.2 pp, yet its accuracy-PFI is −0.00013. The loss decides what PFI sees. |
| 4 | PIMP | `results/pfi_pimp/pimp_null_PAY_5.png` + `pimp_null_PAY_AMT5.png` | PAY_5: accuracy p = 1, log-loss p = 2 × 10⁻⁹⁵. PAY_AMT5: accuracy p < 10⁻³⁰⁰, log-loss p = 0.65. The loss decides the verdict, in both directions. Failing to reject ≠ irrelevant. |
| 5 | LOCO | `results/loco/loco_bars.png` (+ `carat_vs_volume.png`) | carat ≈ density × x·y·z. Linear model: LOCO = +91 % MSE; random forest: +4.7 %. LOCO measures the learner, not only the feature. |
| 6 | Takeaway | – | Every "importance ≠ 0 ⇒ …" theorem has a hidden assumption (perfect sampler, the right loss, a strong enough learner) that real data and real pipelines break. |

The numbers above come from `python scripts/run_all.py` (seed 0); see the main README for the full
tables.
