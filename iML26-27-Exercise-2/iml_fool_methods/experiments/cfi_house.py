"""Plan 1: fool CFI with an imperfect conditional sampler (King County house sales).

``sqft_living = sqft_above + sqft_basement`` holds on every row, so given the other features
sqft_living carries no unique information about the price: its true CFI is 0. We compute its CFI with
four samplers that differ only in quality and show that every realistic one reports CFI > 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from iml_fool_methods import plotting
from iml_fool_methods.data import Dataset, load_house_sales
from iml_fool_methods.importance import (
    CFIResult,
    FormulaSampler,
    MarginalSampler,
    TreeSubgroupSampler,
    conditional_feature_importance,
    mean_squared_error,
)

FEATURE = "sqft_living"


def exact_living_area(X: pd.DataFrame) -> np.ndarray:
    return (X["sqft_above"] + X["sqft_basement"]).to_numpy()


def run(
    output_dir: Path = Path("results/cfi"),
    dataset: Dataset | None = None,
    n_repeats: int = 20,
    n_estimators: int = 200,
    seed: int = 0,
) -> dict:
    """Run the CFI experiment, write tables and figures to ``output_dir`` and return a summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = dataset if dataset is not None else load_house_sales()
    X_train, X_test, y_train, y_test = train_test_split(data.X, data.y, test_size=0.3, random_state=seed)

    model = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=seed).fit(X_train, y_train)
    test_mse = mean_squared_error(y_test, model.predict(X_test))
    test_r2 = 1 - test_mse / float(np.var(y_test))

    samplers = [
        MarginalSampler(FEATURE),
        TreeSubgroupSampler(FEATURE, max_depth=2, random_state=seed),
        TreeSubgroupSampler(FEATURE, max_depth=4, random_state=seed),
        FormulaSampler(FEATURE, exact_living_area),
    ]
    truth = exact_living_area(X_test)
    rows, results = [], []
    for sampler in samplers:
        sampler.fit(X_train)
        result = conditional_feature_importance(
            model, X_test, y_test, sampler, mean_squared_error, n_repeats=n_repeats, seed=seed
        )
        results.append(result)
        mismatch = np.abs(result.samples - truth)  # per repetition and house, in sqft
        if isinstance(sampler, TreeSubgroupSampler):
            n_groups = len(np.unique(sampler.groups(X_test)))
        else:
            n_groups = 1 if isinstance(sampler, MarginalSampler) else None  # the exact sampler needs no groups
        rows.append(
            {
                "sampler": sampler.label,
                "n_groups_test": n_groups,
                "cfi_mean": result.mean,
                "cfi_se": result.se,
                "cfi_relative_to_test_mse": result.mean / test_mse,
                "share_impossible_houses": float(np.mean(mismatch > 0)),
                "mean_abs_mismatch_sqft": float(np.mean(mismatch)),
                "median_abs_mismatch_sqft_if_impossible": float(np.median(mismatch[mismatch > 0]))
                if np.any(mismatch > 0)
                else 0.0,
            }
        )
    table = pd.DataFrame(rows)
    table["n_groups_test"] = table["n_groups_test"].astype("Int64")
    table.to_csv(output_dir / "cfi_sqft_living.csv", index=False)
    pd.DataFrame({r.sampler: r.scores for r in results}).to_csv(output_dir / "cfi_repetitions.csv", index_label="rep")

    _plot_cfi_bars(table, output_dir / "cfi_bars.png")
    _plot_running_mean(results[:3], output_dir / "cfi_running_mean.png")

    summary = {
        "dataset_info": data.info,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_mse_log_price": test_mse,
        "test_r2": test_r2,
        "n_repeats": n_repeats,
        "samplers": json.loads(table.to_json(orient="records")),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _bar_label(row: pd.Series) -> str:
    code, name = row["sampler"].split(". ", 1)
    name = name.split(" (")[0]
    if pd.isna(row["n_groups_test"]):
        detail = "above + basement"
    else:
        detail = f"{row['n_groups_test']} group{'s' if row['n_groups_test'] != 1 else ''}"
    return f"{code}. {name}\n({detail})"


def _plot_cfi_bars(table: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(8.5, 4.2))
    labels = [_bar_label(row) for _, row in table.iterrows()]
    positions = np.arange(len(table))
    ax.bar(positions, table["cfi_mean"], width=0.6, color=plotting.BLUE, yerr=table["cfi_se"], capsize=4,
           error_kw={"ecolor": plotting.TEXT, "elinewidth": 1})
    top = float((table["cfi_mean"] + table["cfi_se"]).max())
    for pos, mean, se in zip(positions, table["cfi_mean"], table["cfi_se"]):
        text = "0" if abs(mean) < 1e-12 else f"{mean:.4f}"  # exact sampler: only float noise
        ax.text(pos, mean + se + 0.02 * top, text, ha="center", va="bottom", color=plotting.TEXT, fontsize=9)
    ax.set_xticks(positions, labels, fontsize=9)
    ax.set_ylabel("CFI(sqft_living)\nΔ test MSE of log(price)")
    ax.set_ylim(0, top * 1.15)
    ax.set_title("sqft_living has no unique information, yet realistic samplers give CFI > 0", loc="left")
    ax.grid(axis="x", visible=False)
    plotting.save(fig, path)


def _plot_running_mean(results: list[CFIResult], path: Path) -> None:
    """Small multiples, one sampler per panel with its own y-axis, so each convergence is visible."""
    plotting.apply_style()
    fig, axes = plotting.plt.subplots(1, len(results), figsize=(10, 3.4), sharex=True)
    for ax, result in zip(axes, results):
        m = np.arange(1, len(result.scores) + 1)
        running = np.cumsum(result.scores) / m
        ax.plot(m, running, color=plotting.BLUE, marker="o", markersize=4)
        ax.axhline(result.mean, color=plotting.TEXT_SECONDARY, linewidth=0.8, linestyle="--")
        span = max(float(np.ptp(running)), 1e-3 * result.mean)
        ax.set_ylim(result.mean - 2.5 * span, result.mean + 2.5 * span)
        ax.set_title(result.sampler, fontsize=10, loc="left")
        ax.set_xlabel("repetitions m")
        ax.set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylabel("running mean of CFI(sqft_living)")
    fig.suptitle("The running mean is flat well before m = 20 (dashed: final mean)", x=0.02, ha="left",
                 fontweight="bold", color=plotting.TEXT)
    fig.tight_layout()
    plotting.save(fig, path)
