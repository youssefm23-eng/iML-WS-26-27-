"""Plan 2: fool PFI through the loss, then ask whether PIMP rescues us (credit-card default).

Part 1: features the model clearly uses (its predicted probabilities move when they are shuffled) can
have PFI ~ 0 under accuracy, because accuracy only counts flipped classes.
Part 2: PIMP built on accuracy-PFI inherits that blindness: failing to reject is not irrelevance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from iml_fool_methods import plotting
from iml_fool_methods.data import Dataset, load_credit_default
from iml_fool_methods.importance import (
    error_rate,
    log_loss,
    permutation_importance_classifier,
    pimp_null_distribution,
    pimp_p_values,
)

ALPHA = 0.05
FLOAT_TOL = 1e-12  # PFI values within this of 0 are 0 up to floating-point noise


def make_model(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(random_state=seed)


def run(
    output_dir: Path = Path("results/pfi_pimp"),
    dataset: Dataset | None = None,
    n_repeats: int = 5,
    n_rounds: int = 100,
    seed: int = 0,
    highlight: str | None = None,
    contrast: str | None = None,
    min_prob_change: float = 0.005,
    accuracy_tolerance: float = 0.0,
    reuse_null: bool = False,
    verbose: bool = True,
) -> dict:
    """Run PFI (accuracy vs. log-loss) and PIMP, write tables and figures and return a summary.

    A feature counts as *fooling PFI* when shuffling it moves the predicted probabilities by at least
    ``min_prob_change`` (0.5 percentage points) on average while its accuracy-PFI is at most
    ``accuracy_tolerance`` (default 0: shuffling does not increase the error rate at all).
    ``highlight`` picks the feature of the main PIMP figure; by default the fooling feature with the
    largest probability change. ``contrast`` picks the second PIMP figure; by default the feature that
    is significant under accuracy but not under log-loss with the largest log-loss p-value.
    ``reuse_null`` loads the PIMP null distribution saved by an earlier run with the same number of
    rounds instead of refitting.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    data = dataset if dataset is not None else load_credit_default()
    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.3, stratify=data.y, random_state=seed
    )
    model = make_model(seed).fit(X_train, y_train)
    p_test = model.predict_proba(X_test)[:, 1]

    # Part 1: PFI under two losses, plus how much the model actually uses each feature.
    pfi = permutation_importance_classifier(model, X_test, y_test, n_repeats=n_repeats, seed=seed)
    pfi["fools_pfi_accuracy"] = (pfi["prob_change"] >= min_prob_change) & (
        pfi["pfi_accuracy"] <= accuracy_tolerance + FLOAT_TOL
    )

    # Part 2: PIMP with both losses, from the same refits.
    def progress(done: int, total: int) -> None:
        if verbose and (done % 10 == 0 or done == total):
            print(f"  PIMP round {done}/{total}", flush=True)

    null_files = {key: output_dir / f"pimp_null_{key}.csv" for key in ["prob_change", "pfi_accuracy", "pfi_log_loss"]}
    if reuse_null and all(path.exists() for path in null_files.values()):
        null = {key: pd.read_csv(path, index_col="round") for key, path in null_files.items()}
        if len(null["pfi_accuracy"]) != n_rounds:
            raise ValueError(f"saved null has {len(null['pfi_accuracy'])} rounds, expected {n_rounds}")
    else:
        null = pimp_null_distribution(
            make_model, X_train, y_train, X_test, y_test, n_rounds=n_rounds, n_repeats=n_repeats, seed=seed,
            progress=progress,
        )
        for key, frame in null.items():
            frame.to_csv(null_files[key], index_label="round")
    threshold = ALPHA / len(data.X.columns)  # Bonferroni
    p_acc = pimp_p_values(pfi["pfi_accuracy"], null["pfi_accuracy"])
    p_ll = pimp_p_values(pfi["pfi_log_loss"], null["pfi_log_loss"])

    table = pd.DataFrame(
        {
            "prob_change": pfi["prob_change"],
            "pfi_accuracy": pfi["pfi_accuracy"],
            "p_accuracy": p_acc["p_normal"],
            "p_accuracy_empirical": p_acc["p_empirical"],
            "null_degenerate_accuracy": p_acc["degenerate_null"],
            "pfi_log_loss": pfi["pfi_log_loss"],
            "p_log_loss": p_ll["p_normal"],
            "p_log_loss_empirical": p_ll["p_empirical"],
            "null_degenerate_log_loss": p_ll["degenerate_null"],
            "fools_pfi_accuracy": pfi["fools_pfi_accuracy"],
        }
    )
    table["significant_accuracy"] = table["p_accuracy"] < threshold  # NaN (degenerate) -> False
    table["significant_log_loss"] = table["p_log_loss"] < threshold
    table = table.sort_values("prob_change", ascending=False)
    table.to_csv(output_dir / "pfi_pimp_table.csv", index_label="feature")

    fooled = table.index[table["fools_pfi_accuracy"]].tolist()
    if highlight is None:
        highlight = fooled[0] if fooled else table["pfi_accuracy"].abs().idxmin()
    # The reverse disagreement: significant under accuracy, not under log-loss. By default the one
    # with the largest log-loss p-value, i.e. where the two tests disagree most.
    if contrast is None:
        reverse = table["significant_accuracy"] & ~table["significant_log_loss"]
        contrast = table.loc[reverse, "p_log_loss"].idxmax() if reverse.any() else None

    for stale in output_dir.glob("pimp_null_*.png"):
        stale.unlink()
    _plot_pfi(table, output_dir / "pfi_three_numbers.png")
    _plot_pimp(highlight, table, null, threshold, output_dir / f"pimp_null_{highlight}.png")
    if contrast is not None:
        _plot_pimp(contrast, table, null, threshold, output_dir / f"pimp_null_{contrast}.png",
                   headline="The tests also disagree the other way")

    def row(feature: str) -> dict:
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in table.loc[feature].items()}

    summary = {
        "dataset_info": data.info,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_accuracy": 1 - error_rate(y_test, p_test),
        "test_log_loss": log_loss(y_test, p_test),
        "share_test_predicted_default": float(np.mean(p_test > 0.5)),
        "n_repeats": n_repeats,
        "n_rounds": n_rounds,
        "bonferroni_threshold": threshold,
        "smallest_empirical_p": 1 / (n_rounds + 1),
        "null_accuracy_share_exactly_zero": float((null["pfi_accuracy"].abs() < FLOAT_TOL).to_numpy().mean()),
        "null_accuracy_median_sd": float(null["pfi_accuracy"].std(ddof=1).median()),
        "n_significant_accuracy": int(table["significant_accuracy"].sum()),
        "n_accuracy_pfi_above_0": int((table["pfi_accuracy"] > FLOAT_TOL).sum()),
        "accuracy_pimp_equals_sign_of_pfi": bool(
            (table["significant_accuracy"] == (table["pfi_accuracy"] > FLOAT_TOL)).all()
        ),
        "n_significant_log_loss": int(table["significant_log_loss"].sum()),
        "n_significant_empirical_any": int(
            ((table["p_accuracy_empirical"] < threshold) | (table["p_log_loss_empirical"] < threshold)).sum()
        ),
        "features_fooling_pfi_accuracy": fooled,
        "highlight": highlight,
        "highlight_row": row(highlight),
        "contrast": contrast,
        "contrast_row": row(contrast) if contrast is not None else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _plot_pfi(table: pd.DataFrame, path: Path) -> None:
    plotting.apply_style()
    columns = [
        ("prob_change", "Probability change\nmean |p − p_shuffled|"),
        ("pfi_accuracy", "PFI with accuracy\nΔ error rate"),
        ("pfi_log_loss", "PFI with log-loss\nΔ log-loss"),
    ]
    fig, axes = plotting.plt.subplots(1, 3, figsize=(11, 6.5), sharey=True)
    positions = np.arange(len(table))[::-1]
    colors = [plotting.ORANGE if fooled else plotting.BLUE for fooled in table["fools_pfi_accuracy"]]
    for ax, (column, title) in zip(axes, columns):
        ax.barh(positions, table[column], height=0.7, color=colors)
        ax.axvline(0, color=plotting.TEXT_SECONDARY, linewidth=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, table.index, fontsize=8)
    handles = [plotting.plt.Rectangle((0, 0), 1, 1, color=c) for c in (plotting.ORANGE, plotting.BLUE)]
    fig.legend(handles, ["used by the model, but accuracy-PFI ≤ 0", "other features"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Same permutations, three numbers: accuracy hides features the model uses", x=0.02, ha="left",
                 fontweight="bold", color=plotting.TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plotting.save(fig, path)


def _plot_pimp(
    feature: str,
    table: pd.DataFrame,
    null: dict[str, pd.DataFrame],
    threshold: float,
    path: Path,
    headline: str = "The test only sees what the loss sees",
) -> None:
    plotting.apply_style()
    fig, axes = plotting.plt.subplots(1, 2, figsize=(10, 4.2))
    panels = [("pfi_accuracy", "p_accuracy", "PIMP with accuracy"), ("pfi_log_loss", "p_log_loss", "PIMP with log-loss")]
    for ax, (column, p_column, title) in zip(axes, panels):
        values = null[column][feature].to_numpy()
        observed = float(table.loc[feature, column])
        if np.ptp(values) == 0:
            ax.bar([values[0]], [len(values)], width=max(abs(observed), 1e-4) * 0.2, color=plotting.BLUE)
        else:
            ax.hist(values, bins=20, color=plotting.BLUE, edgecolor="white", linewidth=1)
        ax.axvline(observed, color=plotting.ORANGE, linewidth=2)
        ax.annotate("observed", (observed, ax.get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points",
                    color=plotting.TEXT, fontsize=9)
        p = table.loc[feature, p_column]
        if pd.isna(p):
            verdict = "normal fit undefined: all null values equal"
        else:
            shown = f"p = {p:.2g}" if p > 0 else "p < 1e-300 (underflow)"
            verdict = f"normal-fit {shown} → {'significant' if p < threshold else 'not significant'}"
        empirical = table.loc[feature, f"{p_column}_empirical"]
        ax.set_title(f"{title}\n{verdict}\nempirical p = {empirical:.2g}", fontsize=10, loc="left")
        ax.set_xlabel(f"PFI({feature}) under H0 (shuffled y), {len(values)} refits")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("count")
    change = table.loc[feature, "prob_change"]
    fig.suptitle(f"{headline}: {feature} (shuffling moves p by {100 * change:.1f} pp on average)", x=0.02,
                 ha="left", fontweight="bold", color=plotting.TEXT)
    fig.tight_layout()
    plotting.save(fig, path)
