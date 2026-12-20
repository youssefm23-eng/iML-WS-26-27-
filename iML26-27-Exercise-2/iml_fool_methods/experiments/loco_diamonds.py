"""Plan 3: fool LOCO with a weak learner (diamonds).

Carat is a diamond's weight, and weight = density x volume with volume ~ x * y * z. So carat's
information is (almost) fully in x, y and z, but as a *product*. A random forest can rebuild it from
splits (LOCO ~ 0); a linear model cannot multiply, so its LOCO blames carat for the learner's weakness.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from iml_fool_methods import plotting
from iml_fool_methods.data import Dataset, load_diamonds
from iml_fool_methods.importance import loco_cross_validated

FEATURE = "carat"


def redundancy_checks(X: pd.DataFrame) -> dict:
    """How much of carat is in x*y*z, and does depth = 100 * 2z / (x + y) hold?"""
    volume = X["x"] * X["y"] * X["z"]
    depth_formula = 100 * 2 * X["z"] / (X["x"] + X["y"])
    depth_error = (X["depth"] - depth_formula).abs()
    return {
        "pearson_carat_volume": float(np.corrcoef(X["carat"], volume)[0, 1]),
        "spearman_carat_volume": float(X["carat"].corr(volume, method="spearman")),
        "pearson_carat_x": float(np.corrcoef(X["carat"], X["x"])[0, 1]),
        "pearson_depth_formula": float(np.corrcoef(X["depth"], depth_formula)[0, 1]),
        "median_abs_depth_error": float(depth_error.median()),
        "share_depth_within_1_point": float(np.mean(depth_error <= 1)),
    }


def run(
    output_dir: Path = Path("results/loco"),
    dataset: Dataset | None = None,
    n_splits: int = 10,
    n_estimators: int = 100,
    seed: int = 0,
) -> dict:
    """Run LOCO(carat) for a linear model and a random forest, write tables and figures, return a summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data = dataset if dataset is not None else load_diamonds()
    checks = redundancy_checks(data.X)

    learners = {
        "Linear regression": LinearRegression,
        "Random forest": lambda: RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=seed),
    }
    folds, rows = [], []
    for name, make_model in learners.items():
        result = loco_cross_validated(make_model, data.X, data.y, FEATURE, n_splits=n_splits, seed=seed)
        result.insert(0, "learner", name)
        folds.append(result)
        rows.append(
            {
                "learner": name,
                "rmse_full": float(np.sqrt(result["loss_full"].mean())),
                "rmse_without_carat": float(np.sqrt(result["loss_reduced"].mean())),
                "loco_mean": float(result["loco"].mean()),
                "loco_se": float(result["loco"].std(ddof=1) / np.sqrt(len(result))),
                "loco_relative_to_full_mse": float(result["loco"].mean() / result["loss_full"].mean()),
                "folds_with_loco_above_0": int((result["loco"] > 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    pd.concat(folds).to_csv(output_dir / "loco_folds.csv", index=False)
    table.to_csv(output_dir / "loco_carat.csv", index=False)

    _plot_loco(table, output_dir / "loco_bars.png")
    _plot_redundancy(data.X, checks, output_dir / "carat_vs_volume.png")

    summary = {"dataset_info": data.info, "n_splits": n_splits, "redundancy": checks, "learners": rows}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _plot_loco(table: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(6, 4))
    positions = np.arange(len(table))
    ax.bar(positions, table["loco_mean"], width=0.55, color=[plotting.BLUE, plotting.ORANGE], yerr=table["loco_se"],
           capsize=4, error_kw={"ecolor": plotting.TEXT, "elinewidth": 1})
    top = float((table["loco_mean"] + table["loco_se"]).max())
    for pos, row in zip(positions, table.itertuples()):
        text = f"{row.loco_mean:,.0f} $²\n(+{100 * row.loco_relative_to_full_mse:.1f}% MSE)"
        ax.text(pos, max(row.loco_mean, 0) + row.loco_se + 0.03 * top, text, ha="center", va="bottom",
                color=plotting.TEXT, fontsize=9)
    ax.axhline(0, color=plotting.TEXT_SECONDARY, linewidth=0.8)
    ax.set_xticks(positions, table["learner"])
    ax.set_ylabel("LOCO(carat)\nMSE without carat − MSE with carat ($²)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(min(0, float(table["loco_mean"].min()) * 1.3), top * 1.3)
    ax.set_title("Same feature, same data, opposite answers", loc="left")
    ax.grid(axis="x", visible=False)
    plotting.save(fig, path)


def _plot_redundancy(X: pd.DataFrame, checks: dict, path: Path) -> None:
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(6, 4.5))
    volume = X["x"] * X["y"] * X["z"]
    ax.scatter(volume, X["carat"], s=3, alpha=0.25, color=plotting.BLUE, linewidths=0, rasterized=True)
    ax.set_xlim(0, np.quantile(volume, 0.9995))
    ax.set_ylim(0, np.quantile(X["carat"], 0.9995))
    ax.set_xlabel("x · y · z (mm³)")
    ax.set_ylabel("carat")
    ax.set_title(f"Carat ≈ density × volume (Pearson r = {checks['pearson_carat_volume']:.3f}, "
                 f"Spearman ρ = {checks['spearman_carat_volume']:.3f})", loc="left", fontsize=10)
    plotting.save(fig, path)
