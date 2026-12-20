"""Feature-importance methods: PFI, CFI (with pluggable samplers), LOCO and PIMP.

The implementations are deliberately small and explicit, so every number on the slides can be traced
back to a few lines of code. All importances are *loss differences*: loss after removing the
feature's information minus loss before, so higher means "more important".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

Loss = Callable[[np.ndarray, np.ndarray], float]


# --------------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------------


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def error_rate(y_true: np.ndarray, p_positive: np.ndarray, threshold: float = 0.5) -> float:
    """1 - accuracy of the hard predictions ``p > threshold``. Only sees *flipped* classes."""
    return float(np.mean((np.asarray(p_positive) > threshold).astype(int) != np.asarray(y_true)))


def log_loss(y_true: np.ndarray, p_positive: np.ndarray, eps: float = 1e-15) -> float:
    """Binary cross-entropy. Sees every change of the predicted probability."""
    y = np.asarray(y_true)
    p = np.clip(np.asarray(p_positive), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --------------------------------------------------------------------------------------------
# PFI for classifiers: one permutation, three numbers
# --------------------------------------------------------------------------------------------


def permutation_importance_classifier(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_repeats: int = 5,
    seed: int = 0,
    features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Permutation feature importance of a binary probabilistic classifier, under two losses.

    For every feature and permutation, the same shuffled data gives

    * ``prob_change``: mean |p - p_shuffled| over rows, i.e. how much the model *uses* the feature,
    * ``pfi_accuracy``: error rate after shuffling minus before (PFI with 0-1 loss),
    * ``pfi_log_loss``: log-loss after shuffling minus before (PFI with log-loss).

    :return: One row per feature with the mean over permutations of each number (and ``*_sd``).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p_ref = model.predict_proba(X)[:, 1]
    err_ref, ll_ref = error_rate(y, p_ref), log_loss(y, p_ref)

    X_perm = X.copy()
    rows = []
    for feature in features if features is not None else X.columns:
        original = X_perm[feature].to_numpy().copy()
        change, d_err, d_ll = [], [], []
        for _ in range(n_repeats):
            X_perm[feature] = rng.permutation(original)
            p = model.predict_proba(X_perm)[:, 1]
            change.append(np.mean(np.abs(p - p_ref)))
            d_err.append(error_rate(y, p) - err_ref)
            d_ll.append(log_loss(y, p) - ll_ref)
        X_perm[feature] = original
        rows.append(
            {
                "feature": feature,
                "prob_change": np.mean(change),
                "pfi_accuracy": np.mean(d_err),
                "pfi_log_loss": np.mean(d_ll),
                "prob_change_sd": np.std(change, ddof=1) if n_repeats > 1 else 0.0,
                "pfi_accuracy_sd": np.std(d_err, ddof=1) if n_repeats > 1 else 0.0,
                "pfi_log_loss_sd": np.std(d_ll, ddof=1) if n_repeats > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("feature")


# --------------------------------------------------------------------------------------------
# PIMP: null distribution by refitting on shuffled labels
# --------------------------------------------------------------------------------------------


def pimp_null_distribution(
    make_model: Callable[[int], BaseEstimator],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    n_rounds: int = 100,
    n_repeats: int = 5,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Null distribution of PFI under H0 "y is independent of every feature" (Altmann et al., 2010).

    Each round shuffles the training and the test labels, refits ``make_model(round_seed)`` on the
    shuffled training labels and computes :func:`permutation_importance_classifier` on the test set.

    :return: For each of ``prob_change``, ``pfi_accuracy`` and ``pfi_log_loss`` a frame with one row
        per round and one column per feature.
    """
    rng = np.random.default_rng(seed)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    keys = ["prob_change", "pfi_accuracy", "pfi_log_loss"]
    null: dict[str, list[pd.Series]] = {key: [] for key in keys}
    for round_ in range(n_rounds):
        model = make_model(int(rng.integers(2**31))).fit(X_train, rng.permutation(y_train))
        result = permutation_importance_classifier(
            model, X_test, rng.permutation(y_test), n_repeats=n_repeats, seed=int(rng.integers(2**31))
        )
        for key in keys:
            null[key].append(result[key])
        if progress is not None:
            progress(round_ + 1, n_rounds)
    return {key: pd.DataFrame(values).reset_index(drop=True) for key, values in null.items()}


def pimp_p_values(observed: pd.Series, null: pd.DataFrame, tol: float = 1e-12) -> pd.DataFrame:
    """One-sided PIMP p-values P(null >= observed) per feature.

    * ``p_normal``: from a normal distribution fitted to the null values, as on the PIMP slide. It is
      ``NaN`` when the null values are (numerically) all identical: the fit then breaks down.
    * ``p_empirical``: ``(#{null >= observed} + 1) / (m + 1)``. Its smallest possible value is 1/(m+1).
    """
    observed = observed[null.columns]
    m = len(null)
    mean, sd = null.mean(), null.std(ddof=1)
    degenerate = sd <= tol
    p_normal = pd.Series(norm.sf((observed - mean) / sd.where(~degenerate)), index=null.columns)
    p_empirical = ((null >= observed - tol).sum() + 1) / (m + 1)
    return pd.DataFrame(
        {
            "observed": observed,
            "null_mean": mean,
            "null_sd": sd,
            "degenerate_null": degenerate,
            "p_normal": p_normal.where(~degenerate),
            "p_empirical": p_empirical,
        }
    )


# --------------------------------------------------------------------------------------------
# CFI with pluggable conditional samplers
# --------------------------------------------------------------------------------------------


def permute_within_groups(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle ``values`` independently inside every group of ``groups``."""
    values = np.asarray(values)
    out = values.copy()
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        out[idx] = values[rng.permutation(idx)]
    return out


class ConditionalSampler(ABC):
    """Draws replacement values for one feature given the other features, x_j ~ P(x_j | x_-j)."""

    #: Short label used in tables and plots.
    label: str

    def __init__(self, feature: str) -> None:
        self.feature = feature

    def fit(self, X: pd.DataFrame) -> ConditionalSampler:
        """Learn the conditional distribution from (training) data. No-op by default."""
        return self

    @abstractmethod
    def sample(self, X: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        """Return one replacement value of :attr:`feature` for every row of ``X``."""


class MarginalSampler(ConditionalSampler):
    """Ignores x_-j and shuffles the whole column. CFI with this sampler is PFI."""

    def __init__(self, feature: str, label: str = "A. Marginal (= PFI)") -> None:
        super().__init__(feature)
        self.label = label

    def sample(self, X: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(X[self.feature].to_numpy())


class TreeSubgroupSampler(ConditionalSampler):
    """Subgroup sampler: a regression tree predicts x_j from x_-j, values are shuffled within its leaves.

    Deeper trees give smaller, more homogeneous groups and hence better (but never perfect)
    conditional samples for a continuous feature.
    """

    def __init__(self, feature: str, max_depth: int, random_state: int = 0, label: str | None = None) -> None:
        super().__init__(feature)
        self.max_depth = max_depth
        self.tree = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
        self.label = label or f"B{max_depth}. Tree subgroups (depth {max_depth})"

    def fit(self, X: pd.DataFrame) -> TreeSubgroupSampler:
        self.tree.fit(X.drop(columns=self.feature), X[self.feature])
        return self

    def groups(self, X: pd.DataFrame) -> np.ndarray:
        """Leaf id of every row, i.e. the subgroup it is shuffled in."""
        return self.tree.apply(X.drop(columns=self.feature))

    def sample(self, X: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        return permute_within_groups(X[self.feature].to_numpy(), self.groups(X), rng)


class FormulaSampler(ConditionalSampler):
    """Perfect sampler for a feature that is a deterministic function of the others."""

    def __init__(self, feature: str, formula: Callable[[pd.DataFrame], np.ndarray], label: str = "C. Exact") -> None:
        super().__init__(feature)
        self.formula = formula
        self.label = label

    def sample(self, X: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        return np.asarray(self.formula(X), dtype=float)


@dataclass
class CFIResult:
    """Per-repetition CFI values and the replacement values that produced them."""

    sampler: str
    scores: np.ndarray  # shape (n_repeats,)
    samples: np.ndarray  # shape (n_repeats, n_rows)

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def se(self) -> float:
        return float(np.std(self.scores, ddof=1) / np.sqrt(len(self.scores))) if len(self.scores) > 1 else 0.0


def conditional_feature_importance(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    sampler: ConditionalSampler,
    loss: Loss = mean_squared_error,
    n_repeats: int = 20,
    seed: int = 0,
) -> CFIResult:
    """CFI_j = loss with x_j replaced by sampler draws - original loss, once per repetition.

    ``sampler`` must already be fitted (on training data).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    reference = loss(y, model.predict(X))
    X_new = X.copy()
    scores, samples = [], []
    for _ in range(n_repeats):
        replacement = sampler.sample(X, rng)
        X_new[sampler.feature] = replacement
        scores.append(loss(y, model.predict(X_new)) - reference)
        samples.append(replacement)
    return CFIResult(sampler=sampler.label, scores=np.array(scores), samples=np.vstack(samples))


# --------------------------------------------------------------------------------------------
# LOCO
# --------------------------------------------------------------------------------------------


def loco_cross_validated(
    make_model: Callable[[], BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    feature: str | Sequence[str],
    n_splits: int = 10,
    seed: int = 0,
    loss: Loss = mean_squared_error,
) -> pd.DataFrame:
    """Leave-one-covariate-out importance with K-fold cross-validation.

    In every fold a full model (all features) and a reduced model (without ``feature``) are trained on
    the training folds; LOCO = loss of the reduced model - loss of the full model on the held-out fold.

    :param feature: One column or several columns that are dropped together (e.g. one-hot dummies).
    :return: One row per fold with ``loss_full``, ``loss_reduced`` and ``loco``.
    """
    drop = [feature] if isinstance(feature, str) else list(feature)
    rows = []
    for fold, (train, test) in enumerate(KFold(n_splits, shuffle=True, random_state=seed).split(X)):
        X_train, X_test, y_train, y_test = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]
        full = make_model().fit(X_train, y_train)
        reduced = make_model().fit(X_train.drop(columns=drop), y_train)
        loss_full = loss(y_test, full.predict(X_test))
        loss_reduced = loss(y_test, reduced.predict(X_test.drop(columns=drop)))
        rows.append({"fold": fold, "loss_full": loss_full, "loss_reduced": loss_reduced, "loco": loss_reduced - loss_full})
    return pd.DataFrame(rows)
