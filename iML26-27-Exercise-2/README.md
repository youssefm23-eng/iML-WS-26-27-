# iML 26/27 – Exercise 2: Fooling Feature-Importance Methods

**Team Double_Ys:** Youssef Mohamed Abodeb · Youssif Abdel Kader El Bialy

Bonus task (1 point): on **real** datasets, construct cases where feature-importance methods give
answers that contradict a truth we can prove or strongly argue, once per method, and answer what
happens with the test theory (PIMP).

The detailed plan is in [`plan.md`](plan.md). This README describes what was implemented, the results
and how to reproduce them. [`RESULTS.md`](RESULTS.md) explains every result in more detail, along with
the open to-dos.

| Method | Claim we fool | Dataset (OpenML id) | Known truth |
|---|---|---|---|
| CFI | CFI ≠ 0 ⇒ the feature has unique information about y | King County house sales (42092) | `sqft_living = sqft_above + sqft_basement` on every row |
| PFI | PFI ≠ 0 ⇔ the model relies on x_j | Default of credit card clients (42477) | Shuffling the feature visibly moves the model's probabilities |
| PIMP | A significance test rescues PFI | Default of credit card clients (42477) | Same as PFI |
| LOCO | LOCO ≠ 0 ⇒ the feature has unique information | Diamonds (42225) | carat ≈ density × x·y·z (r = 0.978, ρ = 0.998) |

## Results

All numbers come from `python scripts/run_all.py` with seed 0. Tables, figures and a `summary.json`
per experiment are written to `results/`.

### 1. CFI: an imperfect sampler creates information that is not there

**Setup.** 21,613 house sales. The identity `sqft_living = sqft_above + sqft_basement` holds on all of
them, so no rows were dropped. Target is log(price), split 70/30 (15,129 / 6,484). A random forest
with 200 trees reaches test MSE 0.0301 (R² = 0.89). CFI(sqft_living) is computed on the test set with
m = 20 repetitions per sampler. The tree samplers are fitted on the training set and shuffle
sqft_living within their leaves.

| Sampler | Groups (test) | CFI ± SE | CFI / test MSE | Impossible houses | Mean mismatch |
|---|---:|---:|---:|---:|---:|
| A. Marginal (= PFI) | 1 | 0.0749 ± 0.0004 | 249 % | 99.7 % | 967 sqft |
| B2. Tree subgroups, depth 2 | 4 | 0.0236 ± 0.0002 | 78 % | 99.3 % | 525 sqft |
| B4. Tree subgroups, depth 4 | 15 | 0.0059 ± 0.0001 | 20 % | 98.4 % | 261 sqft |
| C. Exact (above + basement) | – | 0 | 0 % | 0 % | 0 sqft |

"Impossible houses" are resampled rows where living ≠ above + basement. Better samplers shrink CFI,
but only the perfect sampler reaches 0. Even the depth-4 sampler reports an importance worth 20 % of
the model's whole test error for a feature with provably zero unique information. The running mean
is flat long before m = 20 ([`results/cfi/cfi_running_mean.png`](results/cfi/cfi_running_mean.png)).

![CFI bars](results/cfi/cfi_bars.png)

> sqft_living is exactly sqft_above + sqft_basement, so it has no unique information. Yet realistic
> tree-based samplers give it CFI = 0.024 (depth 2) and 0.0059 (depth 4). A better sampler shrinks the
> error but does not remove it: CFI ≠ 0 ⇒ unique information only holds with a perfect sampler.

### 2. PFI: the loss decides what PFI can see

**Setup.** 30,000 customers, 22.1 % defaults, stratified 70/30 split (21,000 / 9,000). A
`HistGradientBoostingClassifier` reaches 82.3 % test accuracy and predicts "default" for only 11.7 %
of the test customers. For every feature, the same 5 permutations give three numbers: the mean
probability change |p − p_shuffled|, PFI with accuracy and PFI with log-loss.

Four features clearly move the model's probabilities (≥ 0.5 percentage points on average) but have
accuracy-PFI ≤ 0: **PAY_5** (1.20 pp), **BILL_AMT4** (1.18 pp), **PAY_4** (0.75 pp) and **BILL_AMT6**
(0.53 pp). For PAY_5, BILL_AMT4 and PAY_4, shuffling even *improves* accuracy slightly while log-loss
gets worse. The model uses them, but accuracy only counts flipped classes.

![PFI three numbers](results/pfi_pimp/pfi_three_numbers.png)

> Shuffling PAY_5 moves the model's default probabilities by 1.2 percentage points on average, so the
> model relies on it, yet its PFI under accuracy is −0.00013. Whether PFI sees reliance depends on the
> loss we choose.

### 3. PIMP: the test inherits the blindness of the loss

**Setup.** 100 rounds: shuffle the training and test labels, refit the model, recompute PFI for all
23 features under both losses. p-values come from a normal distribution fitted to each null
(one-sided), with Bonferroni correction: significant if p < 0.05 / 23 = 0.0022.

| Feature | Prob. change (pp) | PFI acc | p (acc) | PFI log-loss | p (log-loss) |
|---|---:|---:|---:|---:|---:|
| PAY_0 | 7.90 | +0.07342 | < 1e-300 ✓ | +0.07322 | < 1e-300 ✓ |
| LIMIT_BAL | 3.30 | +0.00053 | 8.8e-56 ✓ | +0.00879 | 2.2e-266 ✓ |
| BILL_AMT1 | 2.62 | +0.00229 | < 1e-300 ✓ | +0.00707 | 4.1e-112 ✓ |
| PAY_AMT3 | 2.00 | +0.00102 | 8.7e-232 ✓ | +0.00253 | 7.8e-17 ✓ |
| PAY_AMT2 | 2.00 | +0.00127 | < 1e-300 ✓ | +0.00228 | 1.4e-13 ✓ |
| PAY_AMT1 | 1.96 | +0.00147 | < 1e-300 ✓ | +0.00299 | 3.4e-22 ✓ |
| PAY_2 | 1.84 | +0.00193 | < 1e-300 ✓ | +0.00606 | < 1e-300 ✓ |
| PAY_3 | 1.62 | +0.00151 | < 1e-300 ✓ | +0.00401 | < 1e-300 ✓ |
| BILL_AMT3 | 1.41 | +0.00073 | 8.6e-176 ✓ | +0.00192 | 7.5e-06 ✓ |
| PAY_AMT6 | 1.25 | +0.00102 | 2.8e-217 ✓ | +0.00074 | 0.015 |
| **PAY_5** | 1.20 | −0.00013 | 1 | +0.00209 | 2.1e-95 ✓ |
| PAY_AMT4 | 1.19 | +0.00040 | 1.6e-90 ✓ | +0.00105 | 0.0001 ✓ |
| **BILL_AMT4** | 1.18 | −0.00018 | 1 | +0.00207 | 5.5e-09 ✓ |
| PAY_AMT5 | 1.08 | +0.00082 | < 1e-300 ✓ | −0.00004 | 0.65 |
| BILL_AMT2 | 1.06 | +0.00049 | 4.5e-35 ✓ | +0.00218 | 3.4e-10 ✓ |
| AGE | 0.82 | +0.00067 | 1.1e-19 ✓ | +0.00064 | 0.024 |
| PAY_6 | 0.76 | +0.00076 | < 1e-300 ✓ | +0.00089 | 0.0087 |
| **PAY_4** | 0.75 | −0.00038 | 1 | +0.00127 | 1.1e-32 ✓ |
| EDUCATION | 0.69 | +0.00131 | < 1e-300 ✓ | +0.00142 | 1.6e-17 ✓ |
| BILL_AMT5 | 0.55 | +0.00076 | 2e-253 ✓ | +0.00057 | 0.12 |
| **BILL_AMT6** | 0.53 | 0 | 0.57 | +0.00046 | 0.26 |
| MARRIAGE | 0.52 | +0.00073 | < 1e-300 ✓ | +0.00077 | 7.3e-20 ✓ |
| SEX | 0.23 | +0.00067 | < 1e-300 ✓ | +0.00028 | 0.00037 ✓ |

✓ = significant after Bonferroni; **bold** = used by the model but accuracy-PFI ≤ 0; "< 1e-300" = the
normal tail underflows to 0.

**Findings.**

1. **Failing to reject ≠ irrelevant.** PIMP with accuracy calls PAY_5 not significant (p = 1). PIMP
   with log-loss calls it highly significant (p = 2 × 10⁻⁹⁵). The same holds for BILL_AMT4 and PAY_4.
   PIMP's H₀ is "the feature is independent of y", and a large p-value under accuracy says nothing
   about that, because the measure cannot see the feature.
   ![PIMP PAY_5](results/pfi_pimp/pimp_null_PAY_5.png)
2. **The two tests also disagree the other way.** PAY_AMT5 is significant under accuracy
   (p < 10⁻³⁰⁰) but not under log-loss (p = 0.65, its log-loss-PFI is even slightly negative). Five
   features are significant under accuracy only, three under log-loss only. Which features PIMP
   "finds" depends on the loss.
   ![PIMP PAY_AMT5](results/pfi_pimp/pimp_null_PAY_AMT5.png)
3. **With accuracy, PIMP only reads the sign of PFI.** A model refit on shuffled labels never predicts
   "default" (its probabilities stay below 0.5), so permuting a feature flips nothing: 94 % of all
   accuracy null values are exactly 0 and the median null SD is 2 × 10⁻⁵, less than one flipped test
   row (1/9,000 = 1.1 × 10⁻⁴). The fitted normal is then extremely narrow (left panel above). **All 19
   features with accuracy-PFI > 0 are significant and all 4 with accuracy-PFI ≤ 0 are not.** Even SEX
   gets p < 10⁻³⁰⁰ from 6 net flipped rows out of 9,000 while barely moving the probabilities (0.23 pp).
4. **Empirical p-values cannot reach significance with m = 100.** The smallest possible empirical
   p-value is 1/101 = 0.0099, above the Bonferroni threshold of 0.0022, so no feature is significant
   empirically under either loss. Fitting a normal (or m ≥ 500 rounds) is required, and as finding 3
   shows, the normal fit has its own failure mode.

> PIMP with accuracy calls PAY_5 not significant (p = 1); PIMP with log-loss calls it significant
> (p = 2 × 10⁻⁹⁵). The test answers only what the underlying importance measure can see.

### 4. LOCO: a weak learner blames the feature for its own weakness

**Setup.** 53,940 diamonds, 20 with a zero dimension removed (53,920 left). cut, color and clarity
are one-hot encoded and the other columns are kept raw, so a linear model cannot form x·y·z. LOCO(carat)
= test MSE without carat − test MSE with carat, over 10 cross-validation folds.

**Redundancy.** carat vs. x·y·z: Pearson r = 0.978, Spearman ρ = 0.998
([figure](results/loco/carat_vs_volume.png)). Sanity check: depth matches 100 · 2z / (x + y) with a
median absolute error of 0.027 points, and 99.85 % of the diamonds are within 1 point. The Pearson
correlation is only 0.50 because of a few diamonds with wrong recorded dimensions.

| Learner | RMSE with carat | RMSE without carat | LOCO(carat) ± SE | LOCO / MSE |
|---|---:|---:|---:|---:|
| Linear regression | $1,139 | $1,572 | 1,175,507 ± 20,554 $² | +91 % |
| Random forest | $613 | $627 | 17,659 ± 4,322 $² | +4.7 % |

![LOCO bars](results/loco/loco_bars.png)

The random forest's LOCO is 67 times smaller. It is not exactly 0 (9 of 10 folds are above 0),
which fits the plan's caveat that carat is not *exactly* density × x·y·z (cut shapes vary).

> Carat's information is almost fully in x·y·z, as a random forest shows (removing carat costs only
> 4.7 % MSE). Yet a linear model's LOCO says carat is essential (+91 % MSE). LOCO ≠ 0 means unique
> information only if the learner can extract it from the other features.

### Where the results differ from the plan's predictions

- **PIMP with accuracy is not "never significant".** The plan expected p ≈ 1 for weak features. In
  fact the near-point-mass null turns accuracy-PIMP into a sign test (finding 3), so it errs in
  *both* directions.
- **AGE is not the clean example.** AGE has a small positive accuracy-PFI (+0.00067), so accuracy-PIMP
  calls it significant and log-loss-PIMP does not (p = 0.024 > 0.0022). PAY_5 is the example that
  matches the plan's story, so the PIMP figure and slide use it.
- **Random forest LOCO(carat) is small, not zero** (+4.7 % MSE vs. +91 % for the linear model).

## Reproduce

The repository is an installable Python package. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/run_all.py         # all three experiments, about 2 minutes on a laptop
```

With plain pip (on Windows activate with `.venv\Scripts\activate`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/run_all.py
```

Each experiment can also be run on its own:

```bash
python scripts/run_cfi.py        [--repeats 20] [--seed 0]
python scripts/run_pfi_pimp.py   [--rounds 100] [--repeats 5] [--seed 0] [--highlight PAY_5] [--contrast PAY_AMT5] [--reuse-null]
python scripts/run_loco.py       [--folds 10] [--seed 0]
```

`--reuse-null` loads the saved PIMP null distribution instead of refitting 100 models (useful for
re-plotting). The first run downloads the three datasets from OpenML and caches them in `data/`,
relative to the directory you run from. The tests run offline on synthetic data.

## Repository structure

```
iml_fool_methods/
├── data.py              # OpenML loaders + preprocessing (identity check, column names, zero dims)
├── importance.py        # PFI, CFI with samplers (marginal / tree subgroups / exact), LOCO, PIMP
├── plotting.py          # shared figure style
└── experiments/
    ├── cfi_house.py     # Plan 1: CFI on King County
    ├── pfi_credit.py    # Plan 2: PFI + PIMP on credit default
    └── loco_diamonds.py # Plan 3: LOCO on diamonds
scripts/                 # run_cfi.py, run_pfi_pimp.py, run_loco.py, run_all.py
tests/                   # offline pytest tests (synthetic data, tiny hand-made frames)
results/                 # written by the scripts: CSV tables, PNG figures, summary.json
presentation/            # presentation.pdf goes here (outline in presentation/README.md)
plan.md                  # the experiment plan
```

## AI statement

> **TODO: write your own.** State which AI tools you used, for what, and how you checked their
> output. For example: "I designed the experiments in plan.md. Claude Code (Claude Opus 5.5)
> implemented the code, tests and README from that plan. I reviewed the code, re-ran all experiments
> and checked the numbers against the generated tables." Only keep what is true.
