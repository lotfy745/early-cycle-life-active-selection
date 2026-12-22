from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "Li_Bt_2"

METRICS_FILE = (
    RESULTS_DIR
    / "tables"
    / "active_learning_baseline_metrics.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "tables"
    / "active_learning_baseline_summary.csv"
)

PREDICTIONS_FILE = (
    RESULTS_DIR
    / "predictions"
    / "active_learning_baseline_predictions.csv"
)

TABLE_OUT = RESULTS_DIR / "tables" / "publication"
FIGURE_OUT = RESULTS_DIR / "figures" / "publication"

TABLE_OUT.mkdir(parents=True, exist_ok=True)
FIGURE_OUT.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "random",
    "uncertainty",
    "diversity",
    "hybrid",
]

BATCH_ORDER = [
    "batch1",
    "batch2",
    "batch3",
]

NOMINAL_BUDGETS = np.asarray(
    [0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00],
    dtype=float,
)


def assign_nominal_budget(value: float) -> float:
    index = np.argmin(np.abs(NOMINAL_BUDGETS - value))
    return float(NOMINAL_BUDGETS[index])


def save_figure(fig: plt.Figure, filename: str) -> None:
    for suffix in [".pdf", ".png", ".svg"]:
        path = FIGURE_OUT / f"{filename}{suffix}"
        fig.savefig(
            path,
            bbox_inches="tight",
            dpi=400,
        )
    plt.close(fig)


def holm_adjust(p_values: list[float]) -> np.ndarray:
    p_values_array = np.asarray(p_values, dtype=float)
    n_tests = len(p_values_array)

    order = np.argsort(p_values_array)
    adjusted = np.empty(n_tests, dtype=float)

    running_maximum = 0.0

    for rank, original_index in enumerate(order):
        multiplier = n_tests - rank
        corrected = multiplier * p_values_array[original_index]
        corrected = min(corrected, 1.0)

        running_maximum = max(
            running_maximum,
            corrected,
        )

        adjusted[original_index] = running_maximum

    return adjusted


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for path in [
        METRICS_FILE,
        SUMMARY_FILE,
        PREDICTIONS_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required result file not found: {path}"
            )

    metrics = pd.read_csv(METRICS_FILE)
    summary = pd.read_csv(SUMMARY_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    metrics["nominal_budget"] = (
        metrics["selected_fraction"]
        .apply(assign_nominal_budget)
    )

    summary["nominal_budget"] = (
        summary["selected_fraction"]
        .apply(assign_nominal_budget)
    )

    predictions["nominal_budget"] = (
        predictions["selected_fraction"]
        .apply(assign_nominal_budget)
    )

    return metrics, summary, predictions


def create_full_data_table(summary: pd.DataFrame) -> pd.DataFrame:
    full = summary[
        np.isclose(summary["nominal_budget"], 1.0)
    ].copy()

    # At 100%, all methods are equivalent. Keep one row per test batch.
    full = (
        full.sort_values(["test_batch", "method"])
        .drop_duplicates(subset=["test_batch"])
    )

    columns = [
        "test_batch",
        "n_selected",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "r2_std",
        "mape_mean",
        "mape_std",
    ]

    output = full[columns].copy()

    output.to_csv(
        TABLE_OUT / "table_full_data_performance.csv",
        index=False,
    )

    return output


def create_budget_summary_table(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "test_batch",
        "method",
        "nominal_budget",
        "n_selected",
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "r2_std",
        "mape_mean",
        "mape_std",
    ]

    output = (
        summary[columns]
        .sort_values(
            [
                "test_batch",
                "nominal_budget",
                "method",
            ]
        )
        .reset_index(drop=True)
    )

    output.to_csv(
        TABLE_OUT
        / "table_active_learning_performance_by_budget.csv",
        index=False,
    )

    return output


def create_improvement_table(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    random_table = (
        summary[summary["method"] == "random"][
            [
                "test_batch",
                "nominal_budget",
                "mae_mean",
                "rmse_mean",
            ]
        ]
        .rename(
            columns={
                "mae_mean": "random_mae",
                "rmse_mean": "random_rmse",
            }
        )
    )

    compared = summary.merge(
        random_table,
        on=["test_batch", "nominal_budget"],
        how="left",
    )

    compared["mae_improvement_percent"] = (
        100.0
        * (
            compared["random_mae"]
            - compared["mae_mean"]
        )
        / compared["random_mae"]
    )

    compared["rmse_improvement_percent"] = (
        100.0
        * (
            compared["random_rmse"]
            - compared["rmse_mean"]
        )
        / compared["random_rmse"]
    )

    output = compared[
        [
            "test_batch",
            "method",
            "nominal_budget",
            "n_selected",
            "mae_mean",
            "random_mae",
            "mae_improvement_percent",
            "rmse_mean",
            "random_rmse",
            "rmse_improvement_percent",
        ]
    ].sort_values(
        [
            "test_batch",
            "nominal_budget",
            "method",
        ]
    )

    output.to_csv(
        TABLE_OUT
        / "table_improvement_over_random.csv",
        index=False,
    )

    return output


def create_best_method_table(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    active_budgets = summary[
        summary["nominal_budget"] < 1.0
    ].copy()

    best_indices = (
        active_budgets.groupby(
            ["test_batch", "nominal_budget"]
        )["mae_mean"]
        .idxmin()
    )

    best = active_budgets.loc[
        best_indices,
        [
            "test_batch",
            "nominal_budget",
            "method",
            "n_selected",
            "mae_mean",
            "mae_std",
            "rmse_mean",
            "r2_mean",
        ],
    ].sort_values(
        ["test_batch", "nominal_budget"]
    )

    best.to_csv(
        TABLE_OUT
        / "table_best_method_by_batch_and_budget.csv",
        index=False,
    )

    return best


def create_macro_average_table(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    macro = (
        metrics.groupby(
            ["method", "nominal_budget"],
            as_index=False,
        )
        .agg(
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            mape_mean=("mape", "mean"),
            mape_std=("mape", "std"),
        )
        .sort_values(["nominal_budget", "method"])
    )

    macro.to_csv(
        TABLE_OUT
        / "table_macro_average_across_batches.csv",
        index=False,
    )

    return macro


def perform_paired_tests(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for test_batch in BATCH_ORDER:
        for budget in NOMINAL_BUDGETS:
            random_values = (
                metrics[
                    (metrics["test_batch"] == test_batch)
                    & (metrics["method"] == "random")
                    & np.isclose(
                        metrics["nominal_budget"],
                        budget,
                    )
                ][
                    ["repeat", "mae"]
                ]
                .rename(columns={"mae": "mae_random"})
            )

            for method in [
                "uncertainty",
                "diversity",
                "hybrid",
            ]:
                method_values = (
                    metrics[
                        (metrics["test_batch"] == test_batch)
                        & (metrics["method"] == method)
                        & np.isclose(
                            metrics["nominal_budget"],
                            budget,
                        )
                    ][
                        ["repeat", "mae"]
                    ]
                    .rename(columns={"mae": "mae_method"})
                )

                paired = random_values.merge(
                    method_values,
                    on="repeat",
                    how="inner",
                )

                differences = (
                    paired["mae_random"]
                    - paired["mae_method"]
                )

                if (
                    len(paired) < 2
                    or np.allclose(differences, 0.0)
                ):
                    statistic = 0.0
                    p_value = 1.0
                else:
                    try:
                        statistic, p_value = wilcoxon(
                            paired["mae_random"],
                            paired["mae_method"],
                            alternative="greater",
                            zero_method="wilcox",
                        )
                    except ValueError:
                        statistic = np.nan
                        p_value = 1.0

                rows.append(
                    {
                        "test_batch": test_batch,
                        "nominal_budget": budget,
                        "method": method,
                        "n_pairs": len(paired),
                        "random_mae_mean": (
                            paired["mae_random"].mean()
                        ),
                        "method_mae_mean": (
                            paired["mae_method"].mean()
                        ),
                        "mean_mae_gain": differences.mean(),
                        "median_mae_gain": differences.median(),
                        "wilcoxon_statistic": statistic,
                        "p_value": p_value,
                    }
                )

    tests = pd.DataFrame(rows)

    tests["p_holm"] = holm_adjust(
        tests["p_value"].tolist()
    )

    tests["significant_0_05"] = (
        tests["p_holm"] < 0.05
    )

    tests.to_csv(
        TABLE_OUT
        / "table_paired_wilcoxon_vs_random.csv",
        index=False,
    )

    return tests


def plot_metric_learning_curves(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
        sharex=True,
    )

    for axis, test_batch in zip(
        axes,
        BATCH_ORDER,
    ):
        batch_data = summary[
            summary["test_batch"] == test_batch
        ]

        for method in METHOD_ORDER:
            method_data = (
                batch_data[
                    batch_data["method"] == method
                ]
                .sort_values("nominal_budget")
            )

            x_values = (
                100.0
                * method_data["nominal_budget"].to_numpy()
            )

            y_values = (
                method_data[mean_column].to_numpy()
            )

            y_std = (
                method_data[std_column].to_numpy()
            )

            axis.plot(
                x_values,
                y_values,
                marker="o",
                linewidth=1.8,
                label=method.capitalize(),
            )

            axis.fill_between(
                x_values,
                y_values - y_std,
                y_values + y_std,
                alpha=0.12,
            )

        axis.set_title(
            test_batch.replace("batch", "Batch ")
        )

        axis.set_xlabel(
            "Selected training cells (%)"
        )

        axis.grid(
            alpha=0.25,
            linestyle="--",
        )

    axes[0].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )

    fig.tight_layout()

    save_figure(fig, filename)


def plot_macro_learning_curve(
    macro: pd.DataFrame,
) -> None:
    fig, axis = plt.subplots(
        figsize=(7.5, 5.2)
    )

    for method in METHOD_ORDER:
        method_data = (
            macro[macro["method"] == method]
            .sort_values("nominal_budget")
        )

        x_values = (
            100.0
            * method_data["nominal_budget"].to_numpy()
        )

        y_values = method_data["mae_mean"].to_numpy()
        y_std = method_data["mae_std"].to_numpy()

        axis.plot(
            x_values,
            y_values,
            marker="o",
            linewidth=2.0,
            label=method.capitalize(),
        )

        axis.fill_between(
            x_values,
            y_values - y_std,
            y_values + y_std,
            alpha=0.12,
        )

    axis.set_xlabel("Selected training cells (%)")
    axis.set_ylabel("Macro-average MAE (cycles)")
    axis.grid(alpha=0.25, linestyle="--")
    axis.legend(frameon=False)
    fig.tight_layout()

    save_figure(
        fig,
        "figure_macro_average_mae_learning_curve",
    )


def plot_improvement_heatmap(
    improvement: pd.DataFrame,
) -> None:
    data = improvement[
        (
            improvement["method"] == "hybrid"
        )
        & (
            improvement["nominal_budget"] < 1.0
        )
    ].copy()

    pivot = data.pivot(
        index="test_batch",
        columns="nominal_budget",
        values="mae_improvement_percent",
    )

    pivot = pivot.reindex(
        index=BATCH_ORDER,
        columns=[
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
            0.75,
        ],
    )

    fig, axis = plt.subplots(
        figsize=(9, 4.2)
    )

    image = axis.imshow(
        pivot.to_numpy(),
        aspect="auto",
    )

    axis.set_xticks(
        np.arange(len(pivot.columns))
    )

    axis.set_xticklabels(
        [
            f"{int(value * 100)}%"
            for value in pivot.columns
        ]
    )

    axis.set_yticks(
        np.arange(len(pivot.index))
    )

    axis.set_yticklabels(
        [
            label.replace("batch", "Batch ")
            for label in pivot.index
        ]
    )

    axis.set_xlabel("Selected training-cell budget")
    axis.set_ylabel("Held-out batch")

    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]

            if np.isfinite(value):
                axis.text(
                    column,
                    row,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                )

    colorbar = fig.colorbar(
        image,
        ax=axis,
    )

    colorbar.set_label(
        "MAE improvement over random selection (%)"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "figure_hybrid_mae_improvement_heatmap",
    )


def plot_full_data_observed_vs_predicted(
    predictions: pd.DataFrame,
) -> None:
    full = predictions[
        (
            predictions["method"] == "hybrid"
        )
        & np.isclose(
            predictions["nominal_budget"],
            1.0,
        )
    ].copy()

    averaged = (
        full.groupby(
            [
                "cell_id",
                "test_batch",
                "cycle_life_true",
            ],
            as_index=False,
        )
        .agg(
            cycle_life_predicted=(
                "cycle_life_predicted",
                "mean",
            )
        )
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.7),
    )

    global_min = min(
        averaged["cycle_life_true"].min(),
        averaged["cycle_life_predicted"].min(),
    )

    global_max = max(
        averaged["cycle_life_true"].max(),
        averaged["cycle_life_predicted"].max(),
    )

    for axis, test_batch in zip(
        axes,
        BATCH_ORDER,
    ):
        batch_data = averaged[
            averaged["test_batch"] == test_batch
        ]

        axis.scatter(
            batch_data["cycle_life_true"],
            batch_data["cycle_life_predicted"],
            s=34,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.35,
        )

        axis.plot(
            [global_min, global_max],
            [global_min, global_max],
            linestyle="--",
            linewidth=1.2,
        )

        axis.set_title(
            test_batch.replace("batch", "Batch ")
        )

        axis.set_xlabel(
            "Observed cycle life"
        )

        axis.grid(
            alpha=0.25,
            linestyle="--",
        )

    axes[0].set_ylabel(
        "Predicted cycle life"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "figure_full_data_observed_vs_predicted",
    )


def evaluate_uncertainty(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    predictions = predictions.copy()

    predictions["absolute_error"] = np.abs(
        predictions["cycle_life_true"]
        - predictions["cycle_life_predicted"]
    )

    for test_batch in BATCH_ORDER:
        for method in METHOD_ORDER:
            for budget in NOMINAL_BUDGETS:
                subset = predictions[
                    (predictions["test_batch"] == test_batch)
                    & (predictions["method"] == method)
                    & np.isclose(
                        predictions["nominal_budget"],
                        budget,
                    )
                ]

                if len(subset) < 3:
                    correlation = np.nan
                    p_value = np.nan
                else:
                    correlation, p_value = spearmanr(
                        subset["prediction_uncertainty"],
                        subset["absolute_error"],
                        nan_policy="omit",
                    )

                rows.append(
                    {
                        "test_batch": test_batch,
                        "method": method,
                        "nominal_budget": budget,
                        "n_predictions": len(subset),
                        "spearman_uncertainty_error": correlation,
                        "p_value": p_value,
                    }
                )

    output = pd.DataFrame(rows)

    output.to_csv(
        TABLE_OUT
        / "table_uncertainty_error_correlation.csv",
        index=False,
    )

    return output


def plot_uncertainty_vs_error(
    predictions: pd.DataFrame,
) -> None:
    subset = predictions[
        (
            predictions["method"] == "hybrid"
        )
        & np.isclose(
            predictions["nominal_budget"],
            0.40,
        )
    ].copy()

    subset["absolute_error"] = np.abs(
        subset["cycle_life_true"]
        - subset["cycle_life_predicted"]
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.7),
    )

    for axis, test_batch in zip(
        axes,
        BATCH_ORDER,
    ):
        batch_data = subset[
            subset["test_batch"] == test_batch
        ]

        axis.scatter(
            batch_data["prediction_uncertainty"],
            batch_data["absolute_error"],
            s=24,
            alpha=0.55,
            edgecolors="none",
        )

        axis.set_title(
            test_batch.replace("batch", "Batch ")
        )

        axis.set_xlabel(
            "Prediction uncertainty"
        )

        axis.grid(
            alpha=0.25,
            linestyle="--",
        )

    axes[0].set_ylabel(
        "Absolute prediction error (cycles)"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "figure_uncertainty_vs_absolute_error",
    )


def create_latex_tables(
    full_data: pd.DataFrame,
    best_methods: pd.DataFrame,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        full_latex = full_data.to_latex(
            index=False,
            float_format="%.3f",
            caption=(
                "Full-data leave-one-batch-out performance "
                "of the feature-based Extra Trees model."
            ),
            label="tab:full_data_lobo_performance",
        )

        best_latex = best_methods.to_latex(
            index=False,
            float_format="%.3f",
            caption=(
                "Best active cell-selection method for each "
                "held-out batch and training-cell budget."
            ),
            label="tab:best_active_method",
        )

    (
        TABLE_OUT
        / "table_full_data_performance.tex"
    ).write_text(
        full_latex,
        encoding="utf-8",
    )

    (
        TABLE_OUT
        / "table_best_method_by_budget.tex"
    ).write_text(
        best_latex,
        encoding="utf-8",
    )


def main() -> None:
    print("=" * 88)
    print("ACTIVE-LEARNING RESULTS ANALYSIS")
    print("=" * 88)

    metrics, summary, predictions = prepare_data()

    print(f"Metric rows: {len(metrics)}")
    print(f"Summary rows: {len(summary)}")
    print(f"Prediction rows: {len(predictions)}")

    full_data = create_full_data_table(summary)

    create_budget_summary_table(summary)

    improvement = create_improvement_table(summary)

    best_methods = create_best_method_table(summary)

    macro = create_macro_average_table(metrics)

    tests = perform_paired_tests(metrics)

    uncertainty = evaluate_uncertainty(predictions)

    plot_metric_learning_curves(
        summary,
        metric="mae",
        ylabel="MAE (cycles)",
        filename="figure_mae_learning_curves_by_batch",
    )

    plot_metric_learning_curves(
        summary,
        metric="rmse",
        ylabel="RMSE (cycles)",
        filename="figure_rmse_learning_curves_by_batch",
    )

    plot_metric_learning_curves(
        summary,
        metric="r2",
        ylabel=r"$R^2$",
        filename="figure_r2_learning_curves_by_batch",
    )

    plot_macro_learning_curve(macro)

    plot_improvement_heatmap(improvement)

    plot_full_data_observed_vs_predicted(
        predictions
    )

    plot_uncertainty_vs_error(
        predictions
    )

    create_latex_tables(
        full_data,
        best_methods,
    )

    print("\nPublication tables:")
    for path in sorted(TABLE_OUT.glob("*")):
        print(f"  {path}")

    print("\nPublication figures:")
    for path in sorted(FIGURE_OUT.glob("*")):
        print(f"  {path}")

    print("\nSignificant paired comparisons after Holm correction:")
    significant = tests[
        tests["significant_0_05"]
    ]

    if significant.empty:
        print("  None")
    else:
        print(
            significant[
                [
                    "test_batch",
                    "nominal_budget",
                    "method",
                    "mean_mae_gain",
                    "p_holm",
                ]
            ].to_string(index=False)
        )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
