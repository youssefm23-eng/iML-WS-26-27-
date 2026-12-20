# Results explained (hand-over notes)

**Team Double_Ys:** Youssef Mohamed Abodeb · Youssif Abdel Kader El Bialy.
**Deadline: Sunday 20 December 2026, 23:59.** The submission steps are in [section 9](#9-how-to-submit).

This file explains every result of the Exercise 2 bonus task ("Fool the Methods"). It covers what
was run, what each number and figure means, where the results differ from `plan.md`, and what is
still left to do. `README.md` is the short, submission-facing version. This file is the long one for
whoever continues the work.

All numbers come from one run of `python scripts/run_all.py` with seed 0 (about 2 minutes: CFI 8 s,
LOCO 37 s, PFI+PIMP 58 s). A second fresh run gave the same values.

---

## 0. The idea in one paragraph

Each feature-importance method comes with a theorem of the form "importance ≠ 0 ⇒ something".
These theorems rely on a hidden assumption: a perfect conditional sampler (CFI), the right loss
(PFI), a learner that can use the remaining features (LOCO). On real data we never know the true
data-generating process. So for each method we picked a feature whose truth we **can** prove or
strongly argue: an exact formula, a physical relation or a visible mechanism. Then we showed that
the method's answer contradicts that truth.

| Method | Dataset (OpenML id) | Feature | Known truth | What the method says |
|---|---|---|---|---|
| CFI | King County house sales (42092) | sqft_living | Exactly sqft_above + sqft_basement → no unique information | CFI > 0 with every realistic sampler |
| PFI | Credit-card default (42477) | PAY_5 (+3 others) | The model uses it: shuffling moves probabilities by 1.2 pp | Accuracy-PFI ≤ 0 |
| PIMP | Credit-card default (42477) | PAY_5, PAY_AMT5 | As above | PAY_5: accuracy-PIMP "not significant", log-loss-PIMP significant. PAY_AMT5: the reverse. |
| LOCO | Diamonds (42225) | carat | carat ≈ density × x·y·z (Spearman ρ = 0.998) | Linear model: carat is essential (+91 % MSE) |

---

## 1. CFI on King County houses

**Code:** `iml_fool_methods/experiments/cfi_house.py` · **Output:** `results/cfi/`

### Setup
- 21,613 house sales. The identity `sqft_living = sqft_above + sqft_basement` holds on **every**
  row (0 violations), so nothing was dropped.
- Target: log(price). id, date and price were removed. Random 70/30 split: 15,129 train / 6,484 test.
- Model: random forest with 200 trees. Test MSE = 0.0301 on the log scale, R² = 0.891.
- CFI(sqft_living) = test MSE after replacing sqft_living with a sampled value − test MSE before.
  20 repetitions per sampler. Reported as mean ± standard error.

### The four samplers
| Sampler | How it replaces sqft_living |
|---|---|
| A. Marginal (= PFI) | Shuffle the whole column |
| B2. Tree subgroups, depth 2 | A depth-2 regression tree predicts sqft_living from the other features (fitted on train). Shuffle only within its leaves. 4 groups in the test set. |
| B4. Tree subgroups, depth 4 | Same with depth 4. 15 groups in the test set. |
| C. Exact | sqft_above + sqft_basement (the perfect conditional sampler) |

### Results (`cfi_sqft_living.csv`)
| Sampler | CFI ± SE | CFI as % of test MSE | Impossible houses | Mean mismatch |
|---|---:|---:|---:|---:|
| A | 0.0749 ± 0.0004 | 249 % | 99.7 % | 967 sqft |
| B2 | 0.0236 ± 0.0002 | 78 % | 99.3 % | 525 sqft |
| B4 | 0.0059 ± 0.00006 | 20 % | 98.4 % | 261 sqft |
| C | 0 | 0 % | 0 % | 0 sqft |

### How to read it
- **"CFI as % of test MSE"** puts the number in context. Under B4, sqft_living looks as if removing its
  "unique information" adds 20 % to the model's whole error. Its true unique information is zero.
- **"Impossible houses"** = share of resampled test rows where living ≠ above + basement after
  sampling. It barely drops (99.7 % → 98.4 %) because sqft_living is continuous: two houses in the
  same leaf almost never have exactly the same size. What does drop is **how wrong** the fake houses
  are: the mean mismatch falls from 967 to 261 sqft. That is why CFI shrinks but never reaches 0.
- **C shows 0 in the bar chart.** The CSV stores ~5e-18, which is floating-point noise: the model
  sees exactly the same rows. The plot labels |mean| < 1e-12 as 0.
- **Conclusion:** a better sampler shrinks the error but does not remove it. "CFI ≠ 0 ⇒ unique
  information" only holds with a perfect sampler, and on real data we usually don't have one.

### Figures
- `cfi_bars.png`: CFI per sampler with SE error bars, ordered worst → best sampler. This is the slide figure.
- `cfi_running_mean.png`: one small panel per sampler showing the running mean of CFI over
  repetitions 1…20. The curves flatten long before 20, so m = 20 is enough (plan step 5).

### Other files
- `cfi_repetitions.csv`: the 20 raw CFI values per sampler (one row per repetition).
- `summary.json`: everything above in machine-readable form.

---

## 2. PFI on credit-card default

**Code:** `iml_fool_methods/experiments/pfi_credit.py` · **Output:** `results/pfi_pimp/`

### Setup
- 30,000 customers, 23 features, 22.1 % default. OpenML stores the columns as x1…x23. They are
  renamed to the UCI names (LIMIT_BAL, SEX, …, PAY_0, PAY_2…PAY_6, BILL_AMT1…6, PAY_AMT1…6).
- Stratified 70/30 split: 21,000 train / 9,000 test. All importance values are measured on the
  test set.
- Model: `HistGradientBoostingClassifier` (default settings). Test accuracy 82.3 %, log-loss 0.431.
  It predicts "default" for only 11.7 % of test customers, so most probabilities are below 0.5.
  This is what makes the trick work.
- For each feature, the same 5 permutations give three numbers:
  1. **Probability change** = mean |p − p_shuffled|: how much the model's output moves. This is our
     ground truth for "the model uses the feature".
  2. **PFI with accuracy** (0-1 loss, threshold 0.5): change in error rate.
  3. **PFI with log-loss**: change in log-loss.

### Result
Four features clearly move the probabilities (≥ 0.5 percentage points on average), but their
accuracy-PFI is ≤ 0:

| Feature | Prob. change | Accuracy-PFI | Log-loss-PFI |
|---|---:|---:|---:|
| PAY_5 | 1.20 pp | −0.00013 | +0.00209 |
| BILL_AMT4 | 1.18 pp | −0.00018 | +0.00207 |
| PAY_4 | 0.75 pp | −0.00038 | +0.00127 |
| BILL_AMT6 | 0.53 pp | 0 | +0.00046 |

### How to read it
- An accuracy-PFI of −0.00013 means that, averaged over 5 shuffles, about **1 more test customer
  out of 9,000** is classified correctly after shuffling. For PAY_5, BILL_AMT4 and PAY_4, shuffling
  slightly *improves* accuracy while log-loss gets worse. The model uses them, but accuracy only
  counts flipped classes, and almost no class flips.
- BILL_AMT6 is stored as 1.1e-17 in the CSV. That is floating-point 0 (no net flips at all). The
  code treats |value| ≤ 1e-12 as 0 (`FLOAT_TOL`).
- The "fooled" rule in the code is prob_change ≥ 0.005 **and** accuracy-PFI ≤ 0 (column
  `fools_pfi_accuracy`).
- **Conclusion:** PFI ≠ 0 ⇒ reliance, but the converse fails. Whether PFI sees reliance depends on
  the loss.

### Figure
`pfi_three_numbers.png` has three panels side by side, one per number, with all 23 features sorted
by probability change. The 4 fooled features are orange.

---

## 3. PIMP (the "test theory" part)

**Same code and output folder as PFI.**

### Setup
- PIMP (Altmann et al. 2010). For 100 rounds: shuffle the training **and** test labels, refit the
  model, and compute PFI of all 23 features under both losses. This gives each feature a null
  distribution of 100 values.
- p-value = one-sided tail of a **normal distribution fitted to the null**, as on the lecture slide.
- Bonferroni: significant if p < 0.05 / 23 = 0.0022.
- Empirical p-values ((#null ≥ observed + 1) / 101) are also stored for comparison.

### The full table (`pfi_pimp_table.csv`, ✓ = significant after Bonferroni)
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

"< 1e-300" means the normal tail underflowed to 0. The CSV stores these as `0.0`.

Summary of the verdicts:

| | Significant with log-loss | Not significant with log-loss |
|---|---:|---:|
| **Significant with accuracy** | 14 | 5 (PAY_AMT6, PAY_AMT5, AGE, PAY_6, BILL_AMT5) |
| **Not significant with accuracy** | 3 (PAY_5, BILL_AMT4, PAY_4) | 1 (BILL_AMT6) |

### Finding 1: failing to reject ≠ irrelevant (the plan's main point, confirmed)
PAY_5 gets p = 1 with accuracy and p = 2 × 10⁻⁹⁵ with log-loss. The same holds for BILL_AMT4 and
PAY_4. PIMP's H₀ is "the feature is independent of y". A large p-value under accuracy says nothing
about H₀, because the measure itself cannot see the feature. The test inherits the blindness of the
loss. Figure: `pimp_null_PAY_5.png` shows the two null distributions (accuracy left, log-loss right)
with the observed value as a line.

### Finding 2: the tests also disagree the other way (PAY_AMT5, used on slide 5)
- PAY_AMT5 is significant under accuracy (p < 10⁻³⁰⁰) but **not** under log-loss (p = 0.65). Its
  log-loss-PFI is even slightly negative (−0.00004).
- The code picks it automatically: of the 5 features that are significant only under accuracy, it
  has the largest log-loss p-value, i.e. the strongest disagreement. Use `--contrast <feature>` to
  plot another one.
- Together with PAY_5 this gives the slide's message: the losses disagree in **both** directions, so
  which features PIMP "finds" depends on the loss.
- **Be careful when presenting:** the model does use PAY_AMT5 (shuffling moves p by 1.1 pp). So
  neither verdict is clearly the "wrong" one. The point is the disagreement, not that one test is
  right.
- Figure: `pimp_null_PAY_AMT5.png`. Its left panel also shows the near-point-mass accuracy null
  from finding 3.

### Finding 3: with accuracy, PIMP only reads the sign of PFI (new, not in the plan)
- A model refit on shuffled labels has nothing to learn. It never predicts "default": its highest
  predicted probability on the test set is about 0.44. So shuffling a feature flips no class, and
  the accuracy null is almost a point mass at 0. **94 % of all accuracy null values are exactly 0**.
  The median null SD is 2 × 10⁻⁵, smaller than a single flipped test row (1 / 9,000 = 1.1 × 10⁻⁴).
- The fitted normal is therefore extremely narrow. Any positive observed PFI lands many SDs into the
  tail and gets a tiny p-value. Any PFI ≤ 0 gets p ≈ 1.
- Result: **all 19 features with accuracy-PFI > 0 are significant, and all 4 with accuracy-PFI ≤ 0
  are not.** The test reduces to a sign test.
- Extreme case: **SEX**. Its accuracy-PFI is +0.00067, i.e. 6 net flipped rows out of 9,000, and it
  barely moves the probabilities (0.23 pp, the smallest of all 23). Yet it gets p < 10⁻³⁰⁰. (SEX
  had its own figure in an earlier version; slide 5 now uses PAY_AMT5 instead. Run with
  `--contrast SEX` to get the SEX figure back.)
- So accuracy-PIMP errs in **both** directions: it misses used features (PAY_5) and calls a barely
  used one (SEX) overwhelmingly significant.

### Finding 4: empirical p-values cannot reach significance with 100 rounds (the plan's pitfall, confirmed)
The smallest possible empirical p-value is 1/101 = 0.0099, above the Bonferroni threshold of 0.0022.
So **no** feature is empirically significant under either loss. You need the normal fit or
m ≥ 500 rounds, and finding 3 shows the normal fit has its own failure mode.

### Other PIMP files
- `pimp_null_prob_change.csv`, `pimp_null_pfi_accuracy.csv`, `pimp_null_pfi_log_loss.csv`: the raw
  null distributions (100 rounds × 23 features). `--reuse-null` loads these instead of refitting
  100 models, which is handy if you only want to change a plot.
- `summary.json`: the headline numbers (share of exact zeros in the null, number significant, the
  fooled features, the PAY_5 row as `highlight_row` and the PAY_AMT5 row as `contrast_row`).

---

## 4. LOCO on diamonds

**Code:** `iml_fool_methods/experiments/loco_diamonds.py` · **Output:** `results/loco/`

### Setup
- 53,940 diamonds. 20 rows with x, y or z = 0 (impossible) were removed, leaving 53,920.
- Target: price in $. cut, color and clarity are one-hot encoded. carat, depth, table, x, y, z are
  kept raw, so a linear model **cannot** form the product x·y·z.
- LOCO(carat) = test MSE of a model trained without carat − test MSE of a model trained with carat.
  Computed with 10-fold cross-validation and reported as mean ± SE over the folds.
- Two learners: linear regression and a random forest (100 trees).

### Redundancy check (why carat has almost no unique information)
| Check | Value |
|---|---|
| carat vs. x·y·z, Pearson r | 0.978 |
| carat vs. x·y·z, Spearman ρ | 0.998 |
| carat vs. x, Pearson r | 0.978 |
| depth vs. 100 · 2z / (x + y): median absolute error | 0.027 points |
| depth within 1 point of the formula | 99.85 % of diamonds |
| depth vs. formula, Pearson r | 0.50 (pulled down by a few diamonds with wrongly recorded dimensions) |

Figure: `carat_vs_volume.png` (scatter of carat against x·y·z).

### Results (`loco_carat.csv`)
| Learner | RMSE with carat | RMSE without carat | LOCO(carat) ± SE | LOCO / MSE | Folds with LOCO > 0 |
|---|---:|---:|---:|---:|---:|
| Linear regression | $1,139 | $1,572 | 1,175,507 ± 20,554 $² | +91 % | 10 / 10 |
| Random forest | $613 | $627 | 17,659 ± 4,322 $² | +4.7 % | 9 / 10 |

### How to read it
- LOCO is in squared dollars, so "LOCO / MSE" is the easier number: how much worse the model gets
  without carat, relative to its own error with carat.
- The linear model says carat is essential (+91 %). The random forest, which can rebuild "size" from
  x, y, z with splits, loses only 4.7 %. Same feature, same data, LOCO about 67 times smaller.
- The forest's LOCO is **not exactly 0**: 9 of 10 folds are above 0. That matches the plan's caveat
  that carat is not *exactly* density × x·y·z (cut shapes vary). So carat has a little unique
  information, but nowhere near what the linear model claims.
- **Conclusion:** LOCO ≠ 0 means unique information only if the learner can extract the remaining
  information from the other features. LOCO measures the learner as well as the feature.

### Figures and files
- `loco_bars.png`: LOCO(carat) for both learners with SE error bars. This is the slide figure.
- `loco_folds.csv`: per-fold MSE with carat, MSE without carat and LOCO (20 rows = 2 learners × 10 folds).
- `summary.json`: everything above.

---

## 5. Where the results differ from `plan.md`

| Plan said | What happened | What we did |
|---|---|---|
| Accuracy-PIMP: weak features get p ≈ 1 (never significant) | Only features with accuracy-PFI ≤ 0 get p ≈ 1. Every feature with accuracy-PFI > 0 is significant, even SEX. | Reported as finding 3. Slide 5 shows the reverse disagreement with PAY_AMT5 (finding 2). |
| Use AGE as the PFI/PIMP example | AGE has accuracy-PFI > 0, so it is significant under accuracy (p = 1.1e-19) and **not** under log-loss (p = 0.024): the opposite of the story | Used PAY_5 instead, which matches the plan's story exactly |
| Random forest LOCO(carat) ≈ 0 | +4.7 % MSE: small, not zero | Reported honestly. Still 67× smaller than the linear model's. |

Everything else (CFI ordering A > B2 > B4 > C = 0, running mean flat before m = 20, empirical
p-values useless with m = 100, linear LOCO clearly > 0) came out as predicted.

---

## 6. Caveats to keep in mind (in case someone asks in the presentation)

- **One seed.** All results use seed 0. The SEs cover the repetitions, permutations or folds, but not
  a different train/test split or model seed. A fresh run reproduces the numbers exactly.
- **p-values like 1e-300 are not meaningful as numbers.** They come from a normal fit to a nearly
  degenerate null. The point is the *verdict*, and that the verdict is a sign test.
- **CFI is on the log-price scale**, because the target is log(price).
- **"Probability change" is our stand-in for "the model relies on x_j".** It is a direct measure of
  reliance, but it is our choice, not a lecture definition.
- **Model hyperparameters are defaults** (random forest 200 trees for CFI, 100 for LOCO; gradient
  boosting with sklearn defaults). Nothing was tuned, which is fine: the claims are about the
  methods, not the models.

---

## 7. How to work with the code

```bash
# setup (uv)
uv sync --extra dev
uv run pytest                      # 11 offline tests on synthetic data, ~1 s
uv run python scripts/run_all.py   # all three experiments, ~2 min

# or with pip
python -m venv .venv
.venv\Scripts\activate             # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/run_all.py
```

Single experiments and useful options:

```bash
python scripts/run_cfi.py      --repeats 20 --seed 0
python scripts/run_pfi_pimp.py --rounds 100 --repeats 5 --seed 0 --highlight PAY_5 --contrast PAY_AMT5
python scripts/run_pfi_pimp.py --reuse-null   # re-plot without refitting the 100 null models
python scripts/run_loco.py     --folds 10 --seed 0
```

- The first run downloads the datasets from OpenML into `data/` (relative to where you run the
  command). `data/` is in `.gitignore`. `results/` is committed on purpose, because the README shows
  its figures.
- **Where things live:**
  - `iml_fool_methods/importance.py`: the methods (PFI with three numbers, PIMP null and p-values, CFI samplers, LOCO).
  - `iml_fool_methods/data.py`: loading and cleaning (house identity check, credit column renaming, diamonds zero-dimension filter).
  - `iml_fool_methods/experiments/*.py`: one file per plan, each with a `run()` function that writes the tables, figures and `summary.json`.
  - `iml_fool_methods/plotting.py`: shared colours and figure style.
- **If you change something,** re-run `scripts/run_all.py` and update the numbers in `README.md`,
  `presentation/README.md` and this file. They are typed in by hand, not generated.

---

## 8. What is still left to do

1. **Presentation** (5 minutes, hard cut at 7). Make `presentation/presentation.pdf`. The suggested
   6-slide outline with figures and one message per slide is in `presentation/README.md`.
2. **AI statement** at the end of `README.md` is a TODO. Write it truthfully: which tools were
   used, for what, and how the output was checked.
3. **Confirm with Lukas** (open point in `plan.md`) that "test theory" means PIMP / significance
   testing, and that one example per method is enough.
4. **Optional:** rename the root folder. It is still called `iML26-27-Exercise-1-main` from the
   template.
5. **Optional improvements**, if time allows:
   - Run PIMP with m = 500 rounds so empirical p-values can reach the Bonferroni threshold. That is
     about 5× the PIMP runtime (~5 min).
   - Repeat the experiments with a few seeds to show the results are stable across splits.

---

## 9. How to submit

**Deadline: Sunday 20 December 2026, 23:59.** Do the steps in this order.

### Step 1: finish the files in the folder
- [ ] Presentation exported to **`presentation/presentation.pdf`**. Build it with
      `presentation/COPILOT_INSTRUCTIONS.md`, then replace the 7 gray placeholders with the PNGs
      from `results/`. The form already has "PDF of presentation in the Repository" ticked, so the
      PDF **must** be in the repo before you submit.
- [ ] AI statement at the end of `README.md` written (it is still a TODO).

### Step 2: push to GitHub
1. On github.com create a new **empty** repository (no README, no .gitignore; private is fine).
2. In this folder run:

   ```bash
   git init
   git add .
   git status            # check: no data/, .venv/ or __pycache__/ in the list
   git commit -m "Exercise 2: fool the feature-importance methods"
   git branch -M main
   git remote add origin https://github.com/<user>/<repo>.git
   git push -u origin main
   ```

3. Open the repo in the browser and check that `presentation/presentation.pdf` and the figures in
   the README show up.

### Step 3: invite Lukas
- Repo → **Settings → Collaborators → Add people → `LukasFehring`**.
- This is required **even if the repo is public**.

### Step 4: fill in the submission form
| Field | Answer |
|---|---|
| 1. Team name | `Double_Ys` |
| 2. Team members | Lastname, Firstname, Ergebnis PIN for both members (the PINs go **only** in the form, never in the repo) |
| 3. GitHub link | the repo URL from step 2 |
| 4. Checklist | Tick only what is true at the moment you submit (see below) |

Checklist boxes:
- [ ] Code submitted and pushed on GitHub (after step 2)
- [ ] Lukas invited to the repository (after step 3)
- [ ] Realised that one now has to invite Lukas always, and a public repository is not enough
- [x] PDF of presentation in the repository (already ticked, so make sure it is true)
- [x] Going for exactly 1 point (already ticked: this is the 1-point "Fool the methods" task)
- [ ] Going for exactly 2 points: leave **unticked**
- [ ] Took part in the feedback cryptpad (only if you did)

### Step 5: the presentation itself
- 5 minutes; Lukas stops you at 7.
- Talk to Lukas right after presenting. He gives short feedback and tells you whether you passed.
