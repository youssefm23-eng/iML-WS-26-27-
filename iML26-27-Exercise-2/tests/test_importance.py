"""Offline tests of the importance methods on small synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from iml_fool_methods.importance import (
    FormulaSampler,
    MarginalSampler,
    TreeSubgroupSampler,
    conditional_feature_importance,
    error_rate,
    log_loss,
    loco_cross_validated,
    permutation_importance_classifier,
    permute_within_groups,
    pimp_p_values,
)


@pytest.fixture
def regression_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    X["total"] = X["a"] + X["b"]
    y = pd.Series(2 * X["total"] + rng.normal(scale=0.1, size=400))
    return X, y


@pytest.fixture
def classification_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=["strong", "weak", "noise"])
    logits = 3 * X["strong"] + 0.3 * X["weak"]
    y = pd.Series((rng.random(500) < 1 / (1 + np.exp(-logits))).astype(int))
    return X, y


def test_losses():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.2, 0.7, 0.4, 0.4])
    assert error_rate(y, p) == 0.25
    expected = -np.mean(np.log([0.8, 0.7, 0.4, 0.6]))
    assert log_loss(y, p) == pytest.approx(expected)


def test_permute_within_groups_keeps_values_inside_groups():
    rng = np.random.default_rng(0)
    values = np.arange(12.0)
    groups = np.repeat([0, 1, 2], 4)
    out = permute_within_groups(values, groups, rng)
    for g in range(3):
        assert sorted(out[groups == g]) == sorted(values[groups == g])


def test_exact_sampler_gives_zero_cfi_and_marginal_does_not(regression_data):
    X, y = regression_data
    model = LinearRegression().fit(X, y)
    exact = FormulaSampler("total", lambda d: d["a"] + d["b"])
    assert conditional_feature_importance(model, X, y, exact, n_repeats=3).scores == pytest.approx(0)
    marginal = conditional_feature_importance(model, X, y, MarginalSampler("total"), n_repeats=3)
    assert marginal.mean > 0


def test_tree_sampler_is_between_marginal_and_exact(regression_data):
    X, y = regression_data
    model = LinearRegression().fit(X, y)
    marginal = conditional_feature_importance(model, X, y, MarginalSampler("total"), n_repeats=10)
    tree = TreeSubgroupSampler("total", max_depth=4).fit(X)
    assert len(np.unique(tree.groups(X))) > 1
    subgroup = conditional_feature_importance(model, X, y, tree, n_repeats=10)
    assert 0 < subgroup.mean < marginal.mean


def test_pfi_unused_feature_has_zero_everything(classification_data):
    X, y = classification_data
    model = LogisticRegression().fit(X[["strong", "weak"]].assign(noise=0.0), y)
    model.coef_[0, 2] = 0.0  # make sure the model ignores "noise"
    result = permutation_importance_classifier(model, X, y, n_repeats=3)
    assert result.loc["noise", ["prob_change", "pfi_accuracy", "pfi_log_loss"]].to_numpy() == pytest.approx(0)
    assert result.loc["strong", "pfi_log_loss"] > result.loc["weak", "pfi_log_loss"] > 0


def test_pimp_p_values_normal_and_degenerate():
    null = pd.DataFrame({"f": np.random.default_rng(0).normal(size=200), "zero": np.zeros(200)})
    observed = pd.Series({"f": 10.0, "zero": 0.0})
    p = pimp_p_values(observed, null)
    assert p.loc["f", "p_normal"] < 1e-10
    assert p.loc["f", "p_empirical"] == pytest.approx(1 / 201)
    assert p.loc["zero", "degenerate_null"]
    assert np.isnan(p.loc["zero", "p_normal"])
    assert p.loc["zero", "p_empirical"] == 1.0


def test_loco_zero_for_redundant_feature_and_positive_for_unique(regression_data):
    X, y = regression_data
    redundant = loco_cross_validated(LinearRegression, X, y, "total", n_splits=5)
    unique = loco_cross_validated(LinearRegression, X[["a", "b"]], y, "a", n_splits=5)
    assert redundant["loco"].abs().max() < 1e-3
    assert (unique["loco"] > 0).all()
