# IML Exercise 2: Fool the Methods (Plan)

## The task (1 bonus point)

From slide 9 of Exercise Session 2:

1. Select 2–3 datasets that are interesting to understand (e.g. from OpenML or Kaggle), preferably new ones.
2. Construct cases that show the limitations of the different feature-importance methods, e.g. that the converse of a theorem does not hold on **real** datasets.
   - Go through all feature-importance slides and look for theorems worth fooling. Do it **once for each method**.
   - Answer: *what happens in the case of the test theory?* (hypothesis testing, i.e. PIMP)

**How this plan covers it:**

| Method | Claim we fool | Dataset |
|---|---|---|
| CFI | CFI ≠ 0 ⇒ the feature has unique information about y (needs a perfect conditional sampler) | King County House Sales |
| PFI | PFI ≠ 0 ⇒ the model relies on x_j; the converse fails | Default of Credit Card Clients |
| PIMP (test theory) | Does a significance test rescue us? Failing to reject ≠ irrelevant | Default of Credit Card Clients |
| LOCO | LOCO ≠ 0 ⇒ unique information (needs a learner that can extract all remaining information) | Diamonds |

General idea: on real data we never know the true data-generating process, so each experiment uses a feature whose truth **we can prove or strongly argue** (an exact formula, a physical relation or a clear mechanism). Then we show that the method's output disagrees with that truth.

---

## Plan 1: Fool CFI (claim C2)

**Claim on the slide:** CFI_j ≠ 0 ⇒ x_j contains unique information about y (x_j is not independent of y given x₋ⱼ).
**Hidden assumption:** the conditional sampler P(x_j | x₋ⱼ) is perfect. On real data it never is.
**Goal:** show a feature with provably **zero** unique information that still gets CFI > 0 because the sampler is imperfect.

### Step 1: Dataset with a known truth
- **King County House Sales** (Kaggle "House Sales in King County, USA"; also on [OpenML as "kings_county"](https://openml.org/search?id=44989&sort=runs&status=active&type=data)): 21,613 **real, measured** house sales in the Seattle area (May 2014 – May 2015). Target = price.
- Every row should satisfy **sqft_living = sqft_above + sqft_basement** (total living area = area above ground + basement area). Given sqft_above and sqft_basement, sqft_living tells us nothing new, so its true CFI is **0**. Any CFI above 0 means the method was fooled.
- sqft_living is one of the strongest price drivers, so the model relies on it heavily and the effect should be clearly visible.
- Use the original Kaggle file. Benchmark versions on OpenML may transform or drop columns.

### Step 2: Prepare the data
1. Convert sqft_basement to numbers (some copies store it as text) and check the identity on every row. Report how many rows fail. If only a few fail, drop them; if many fail, choose another dataset.
2. Drop id and date. Use log(price) as the target so a few very expensive houses do not dominate the error.
3. Split 70/30 at random: about 15,000 training rows and 6,500 test rows.

### Step 3: Train the model
- Train a random forest on all features using the training set.

### Step 4: Compute CFI for sqft_living with four samplers
Samplers A, B2 and B4 all shuffle sqft_living **within groups** of test houses; they differ only in how fine the groups are. Sampler C is the perfect control.

| Sampler | How it picks a new sqft_living value | Groups (test set ≈ 6,500 houses) | Quality |
|---|---|---|---|
| A. Marginal permutation (= PFI) | Shuffle the whole column | 1 group | Worst |
| B2. Tree subgroups, depth 2 | A depth-2 tree predicts sqft_living from the other features; shuffle only within its leaves (the subgroup idea from the CFI slide) | 4 groups, ~1,600 houses each | Imperfect: sizes within a group still differ a lot |
| B4. Tree subgroups, depth 4 | Same, with a depth-4 tree | up to 16 groups, ~400 houses each | Better, but still imperfect: sizes within a group still differ |
| C. Exact | Compute sqft_above + sqft_basement | — | Perfect |

- Deeper trees give smaller, more similar groups, so the replacement values are closer to the truth and CFI should shrink. Because sqft_living is continuous, no two houses in a group have exactly the same size, so shuffling always creates some mismatch. Only the exact sampler gives 0.
- B4 is the stronger argument: it is a fair, realistic sampler. If even B4 gives CFI clearly above 0, a decent sampler is enough to fool CFI.

### Step 5: Number of repetitions
- The test set is large, so **m = 20 repetitions** per sampler is enough.
- Check that m is enough: plot the running mean of CFI against m. It should flatten out well before 20.
- Report the mean ± standard error (SE = sd / √m).
- Sampler C gives exactly 0 every time, so its m does not matter.

### Step 6: Show that CFI was fooled
1. **Bar chart:** CFI of sqft_living under A, B2, B4 and C, with SE error bars, ordered from worst to best sampler. Expected: A highest, B2 lower, B4 lower still but clearly above 0, C exactly 0.
2. **Impossible houses:** for each sampler, report the share of resampled houses where living ≠ above + basement, and the average size of the mismatch in sqft. Expected: large for A, smaller for B2, smaller still for B4, zero for C. This shows the non-zero CFI comes from fake houses, not from real information.

### Slide message
> "sqft_living is exactly sqft_above + sqft_basement, so it has no unique information. Yet realistic tree-based samplers give it CFI = [B2's value] (depth 2) and [B4's value] (depth 4). A better sampler shrinks the error but does not remove it. CFI ≠ 0 ⇒ unique information only holds with a perfect sampler, which we never have on real data."

---

## Plan 2: Fool PFI (claim P1) and test theory (PIMP)

### Dataset
- **Default of Credit Card Clients (Taiwan)**: [UCI #350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) / [OpenML #42477](https://api.openml.org/d/42477), the full 30,000-row upload. Avoid trimmed versions such as [OpenML #45036](https://api.openml.org/d/45036), which has only 13,272 rows.
- Real data: 30,000 credit-card customers, 23 features. Target: does the customer default next month? Yeh & Lien (2009), *Expert Systems with Applications*.
- **Why it fits:** only about 22% of customers default, so most predicted probabilities sit below 0.5. There are clearly weak features (SEX, MARRIAGE, EDUCATION, AGE, the BILL_AMT columns) next to one strong one (PAY_0, last month's payment status). Weak features move the probabilities without flipping the predicted class.

### Part 1: Fool PFI

**Claim on the slide:** PFI_j ≠ 0 ⇒ the model relies on x_j. The converse does not hold.
**Goal:** show features the model clearly uses whose PFI is ≈ 0.

**Idea:** PFI = error after shuffling − error before shuffling, and "error" depends on the loss we choose.
- **Accuracy-based error** only counts a prediction as wrong when the class flips (threshold p > 0.5).
- **Log-loss** looks at the probability itself, so any change in probability changes the error.
- Example: a customer who defaults; shuffling moves p from 0.30 to 0.20. Accuracy: "no default" before and after, so the change is 0. Log-loss: −log(0.30) = 1.20 → −log(0.20) = 1.61, so the error rises by 0.41.

**Steps:**
1. Load OpenML #42477 and check the column names and the default rate (about 22%).
2. Split 70/30, stratified by the target. Training set: about 21,000 rows (used only to fit models). Test set: about 9,000 rows (all measurements happen here, because PFI on training data partly measures memorisation).
3. Train a gradient-boosting classifier. It outputs probabilities, is strong on tabular data and trains in seconds, which matters for the PIMP refits.
4. For every feature, compute three numbers on the test set, with 5 permutations each:

| Number | What it shows |
|---|---|
| Probability change: mean \|p − p_shuffled\| | Does the model use the feature? |
| PFI with accuracy | The error PFI sees with accuracy |
| PFI with log-loss | The error PFI sees with probabilities |

5. **Result:** the features with probability change clearly > 0 but accuracy-PFI ≈ 0.

**Slide message:**
> "Shuffling AGE moves the model's default probabilities by [X], so the model relies on it, yet its PFI under accuracy is ≈ 0. Whether PFI sees reliance depends on the loss we choose."

### Part 2: Test theory (PIMP)

**Question:** does a significance test rescue us?

**Steps:**
1. Run PIMP **twice**: once with accuracy-PFI and once with log-loss-PFI.
2. For m = 100 rounds: shuffle y (training and test labels), refit the model on the training set with shuffled labels, and record the PFI of every feature on the test set. This gives each feature's null distribution.
3. Get a p-value per feature by fitting a normal distribution to its null values, as on the PIMP slide. If all null values are identical (e.g. all 0), the fit breaks down. Report this as a finding.
4. Correct for multiple testing with Bonferroni: 23 features, so a feature is significant only if p < 0.05 / 23 ≈ 0.002.

**Expected (to be confirmed by the run):**
- **Accuracy:** a model trained on shuffled y predicts "no default" for everyone, so every null value is ≈ 0. The weak features also have accuracy-PFI ≈ 0, so they get p ≈ 1 ("not significant").
- **Log-loss:** the same features can come out significant.

**Lesson:** the test inherits the blindness of the loss. PIMP's H₀ is "the feature is independent of y". A large p-value under accuracy does not show that, because the measure itself cannot see the feature. **Failing to reject ≠ irrelevant.**

**Pitfall to mention:** with m = 100, the smallest possible *empirical* p-value is 1/101 ≈ 0.01. That is above the Bonferroni threshold of 0.002, so nothing could ever be significant. That is why we fit a normal distribution (or would need m ≥ 500 for empirical p-values).

**Slide message:**
> "PIMP with accuracy calls AGE not significant (p ≈ [X]); PIMP with log-loss calls it significant (p ≈ [Y]). The test answers only what the underlying importance measure can see."

### Final results table (both parts)

| Feature | Prob. change | PFI acc | p (acc) | PFI log-loss | p (log-loss) |
|---|---|---|---|---|---|

Sorted by probability change.

---

## Plan 3: Fool LOCO

**Claim on the slide:** LOCO_j ≠ 0 ⇒ x_j contains unique information about y; correlated features can replace each other.
**Hidden assumption:** after dropping x_j, the learner can extract all remaining information from the other features.
**Goal:** show a feature whose information is still in the other columns, but only in a **non-linear** form. A weak learner then blames the feature for its own weakness.

### Step 1: Dataset
- **Diamonds**: [OpenML](https://www.openml.org/data/get_csv/21792853/dataset) / [Kaggle](https://www.kaggle.com/datasets/shivam2503/diamonds). 53,940 diamonds, target = price. Features: carat, cut, color, clarity, depth, table and the dimensions x, y, z (mm).
- **Why it fits:**
  - Carat is the diamond's weight. Physically, weight = density × volume and volume ≈ x · y · z. So carat's information is almost fully in x, y, z, but as a **product**, not a sum.
  - Carat is the main driver of price, so dropping it should matter.
  - Carat correlates about 0.98 with x and 0.95 with y and z ([Illinois worksheet](https://discovery.cs.illinois.edu/static/worksheets/m6/m6-02c_Coefficient%20Coefficient%20in%20Python.pdf), [analysis](https://pjournal.github.io/mef04-BilgenYilmaz/BDA_503_Assignment3.html)).
- **Bonus sanity check:** depth is defined as 100 · z / mean(x, y) ([ggplot2 docs](https://ggplot2.tidyverse.org/reference/diamonds.html), [TensorFlow catalog](https://www.tensorflow.org/datasets/catalog/diamonds)), an exact formula of x, y, z. This shows the dataset contains derived, redundant columns. Depth barely affects price, so carat stays the main experiment.
- **Caveat:** carat is not *exactly* x·y·z times a constant (diamond shapes vary). The evidence that carat has (almost) no unique information is the random forest's LOCO ≈ 0, not an exact formula.

### Step 2: Clean the data
- Remove rows where x, y or z is 0 (impossible dimensions).

### Step 3: Show the redundancy
1. Scatter-plot carat against x·y·z and report the correlation.
2. Optionally check that depth ≈ 100 · 2z / (x + y).

### Step 4: Run LOCO for carat
- Use 10-fold cross-validation. In each fold:
  1. Train the full model (all features) and the reduced model (without carat) on the training folds.
  2. Measure the test error of both on the held-out fold. LOCO = error without carat − error with carat.
- Do this for two learners:
  - **Linear model:** cannot multiply x·y·z → expected LOCO(carat) **> 0**.
  - **Random forest:** can rebuild "size" from x, y, z with splits → expected LOCO(carat) **≈ 0**.
- One-hot encode cut, color and clarity.

### Step 5: Show that LOCO was fooled
- **Bar chart:** LOCO(carat) for the linear model vs. the random forest, with error bars over the 10 folds.
- Same feature, same data, two opposite answers. The linear model's LOCO > 0 reflects the learner's weakness, not unique information in carat.

### Slide message
> "Carat's information is almost fully in x·y·z, as a random forest shows (LOCO ≈ 0). Yet a linear model's LOCO says carat is essential. LOCO ≠ 0 means unique information only if the learner can extract it from the other features."

---

## Open points
- All "expected" results are predictions; run each experiment before putting numbers on slides.
- Confirm with Lukas that "test theory" means PIMP / significance testing and that one example per method is enough.
- Presentation: 5 minutes (cut at 7): 1 slide setup, 1 slide per method (CFI, PFI, PIMP, LOCO), 1 takeaway slide.
