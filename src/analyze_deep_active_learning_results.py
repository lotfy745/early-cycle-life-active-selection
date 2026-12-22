from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_active_learning"
    / "tables"
    / "deep_active_learning_metrics.csv"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_active_learning"
    / "analysis"
)

TABLE_DIR = OUTPUT_ROOT / "tables"
FIGURE_DIR = OUTPUT_ROOT / "figures"
LOG_DIR = OUTPUT_ROOT / "logs"

for directory in (TABLE_DIR, FIGURE_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

BASELINE_METHOD = "random"
ACTIVE_METHODS = [
    "uncertainty",
    "latent_diversity",
    "latent_hybrid",
]
METHOD_ORDER = [
    "random",
    "uncertainty",
    "latent_diversity",
    "latent_hybrid",
]
METHOD_LABELS = {
    "random": "Random",
    "uncertainty": "Uncertainty",
    "latent_diversity": "Latent diversity",
    "latent_hybrid": "Latent hybrid",
}
BATCH_ORDER = ["batch1", "batch2", "batch3"]
BATCH_LABELS = {
    "batch1": "Batch 1",
    "batch2": "Batch 2",
    "batch3": "Batch 3",
}
ALPHA = 0.05


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    n_tests = len(p_values)
    if n_tests == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(p_values)
    ordered = p_values[order]
    adjusted_ordered = np.empty(n_tests, dtype=float)
    running_maximum = 0.0

    for rank, p_value in enumerate(ordered, start=1):
        adjusted = min(1.0, (n_tests - rank + 1) * p_value)
        running_maximum = max(running_maximum, adjusted)
        adjusted_ordered[rank - 1] = running_maximum

    adjusted = np.empty(n_tests, dtype=float)
    adjusted[order] = adjusted_ordered
    return adjusted


def safe_wilcoxon(
    baseline: np.ndarray,
    candidate: np.ndarray,
) -> tuple[float, float]:
    differences = baseline - candidate
    if np.allclose(differences, 0.0):
        return 0.0, 1.0

    try:
        result = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            mode="auto",
        )
        return float(result.statistic), float(result.pvalue)
    except ValueError:
        return np.nan, np.nan


def load_metrics() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    dataframe = pd.read_csv(INPUT_FILE)
    required_columns = {
        "test_batch",
        "method",
        "repeat",
        "nominal_budget",
        "selected_fraction",
        "n_selected",
        "mae",
        "rmse",
        "r2",
        "mape",
    }
    missing = required_columns - set(dataframe.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    duplicate_mask = dataframe.duplicated(
        subset=[
            "test_batch",
            "method",
            "repeat",
            "nominal_budget",
        ],
        keep=False,
    )
    if duplicate_mask.any():
        raise ValueError("Duplicate experimental rows were detected.")

    return dataframe


def build_performance_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    summary = (
        dataframe.groupby(
            [
                "test_batch",
                "method",
                "nominal_budget",
                "selected_fraction",
                "n_selected",
            ],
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
            n_repeats=("repeat", "nunique"),
        )
    )
    summary["method_label"] = summary["method"].map(METHOD_LABELS)
    summary["batch_label"] = summary["test_batch"].map(BATCH_LABELS)
    return summary


def build_best_method_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for (test_batch, nominal_budget), group in summary.groupby(
        ["test_batch", "nominal_budget"], sort=False
    ):
        ordered = group.sort_values(["mae_mean", "rmse_mean"])
        best = ordered.iloc[0]
        random_row = group.loc[group["method"].eq(BASELINE_METHOD)]
        random_mae = (
            float(random_row.iloc[0]["mae_mean"])
            if not random_row.empty
            else np.nan
        )
        best_mae = float(best["mae_mean"])
        gain_percent = (
            100.0 * (random_mae - best_mae) / random_mae
            if np.isfinite(random_mae) and random_mae != 0.0
            else np.nan
        )

        rows.append(
            {
                "test_batch": test_batch,
                "batch_label": BATCH_LABELS[test_batch],
                "nominal_budget": nominal_budget,
                "n_selected": int(best["n_selected"]),
                "best_method": best["method"],
                "best_method_label": METHOD_LABELS[best["method"]],
                "best_mae_mean": best_mae,
                "best_mae_std": float(best["mae_std"]),
                "best_rmse_mean": float(best["rmse_mean"]),
                "best_r2_mean": float(best["r2_mean"]),
                "random_mae_mean": random_mae,
                "gain_vs_random_percent": gain_percent,
            }
        )

    return pd.DataFrame(rows)


def build_paired_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for test_batch in BATCH_ORDER:
        batch_data = dataframe.loc[dataframe["test_batch"].eq(test_batch)]
        budgets = sorted(batch_data["nominal_budget"].unique())

        for nominal_budget in budgets:
            budget_data = batch_data.loc[
                batch_data["nominal_budget"].eq(nominal_budget)
            ]
            baseline = (
                budget_data.loc[
                    budget_data["method"].eq(BASELINE_METHOD),
                    ["repeat", "mae"],
                ]
                .rename(columns={"mae": "baseline_mae"})
            )

            for method in ACTIVE_METHODS:
                candidate = (
                    budget_data.loc[
                        budget_data["method"].eq(method),
                        ["repeat", "mae"],
                    ]
                    .rename(columns={"mae": "candidate_mae"})
                )
                paired = baseline.merge(
                    candidate,
                    on="repeat",
                    how="inner",
                    validate="one_to_one",
                )
                if paired.empty:
                    continue

                baseline_values = paired["baseline_mae"].to_numpy(float)
                candidate_values = paired["candidate_mae"].to_numpy(float)
                differences = baseline_values - candidate_values
                statistic, p_value = safe_wilcoxon(
                    baseline_values,
                    candidate_values,
                )

                baseline_mean = float(np.mean(baseline_values))
                candidate_mean = float(np.mean(candidate_values))
                mean_gain = float(np.mean(differences))
                gain_percent = (
                    100.0 * mean_gain / baseline_mean
                    if baseline_mean != 0.0
                    else np.nan
                )

                rows.append(
                    {
                        "test_batch": test_batch,
                        "batch_label": BATCH_LABELS[test_batch],
                        "nominal_budget": nominal_budget,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "n_pairs": len(paired),
                        "random_mae_mean": baseline_mean,
                        "method_mae_mean": candidate_mean,
                        "mae_gain_cycles": mean_gain,
                        "mae_gain_percent": gain_percent,
                        "median_paired_gain": float(np.median(differences)),
                        "wins": int(np.sum(differences > 0)),
                        "ties": int(np.sum(np.isclose(differences, 0.0))),
                        "losses": int(np.sum(differences < 0)),
                        "wilcoxon_statistic": statistic,
                        "p_value": p_value,
                    }
                )

    statistics = pd.DataFrame(rows)
    if statistics.empty:
        return statistics

    statistics["p_holm_global"] = holm_adjust(
        statistics["p_value"].fillna(1.0).to_numpy()
    )
    statistics["significant_global"] = (
        statistics["p_holm_global"] < ALPHA
    )
    statistics["p_holm_within_batch"] = np.nan

    for _, index in statistics.groupby("test_batch").groups.items():
        statistics.loc[index, "p_holm_within_batch"] = holm_adjust(
            statistics.loc[index, "p_value"].fillna(1.0).to_numpy()
        )

    statistics["significant_within_batch"] = (
        statistics["p_holm_within_batch"] < ALPHA
    )
    statistics["direction"] = np.where(
        statistics["mae_gain_cycles"] > 0,
        "improvement",
        np.where(
            statistics["mae_gain_cycles"] < 0,
            "degradation",
            "no change",
        ),
    )
    return statistics


def format_mean_std(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.2f} $\\pm$ {std_value:.2f}"


def write_best_method_latex(best_table: pd.DataFrame) -> None:
    selected = best_table.loc[
        best_table["nominal_budget"].between(0.20, 0.75)
    ].copy()
    selected["Budget"] = (
        (100.0 * selected["nominal_budget"]).round().astype(int).astype(str)
        + r"\%"
    )
    selected["Best method"] = selected["best_method_label"]
    selected["MAE (cycles)"] = selected.apply(
        lambda row: format_mean_std(
            row["best_mae_mean"],
            row["best_mae_std"],
        ),
        axis=1,
    )
    selected["Gain vs. random"] = selected[
        "gain_vs_random_percent"
    ].map(lambda value: f"{value:.2f}\\%")

    latex_table = selected[
        [
            "batch_label",
            "Budget",
            "n_selected",
            "Best method",
            "MAE (cycles)",
            "Gain vs. random",
        ]
    ].rename(
        columns={
            "batch_label": "Held-out batch",
            "n_selected": "Selected cells",
        }
    ).to_latex(
        index=False,
        escape=False,
        column_format="lrrlcc",
        caption=(
            "Best deep active cell-selection strategy at each "
            "intermediate labeling budget."
        ),
        label="tab:deep_active_best_methods",
    )

    (TABLE_DIR / "best_method_by_batch_and_budget.tex").write_text(
        latex_table,
        encoding="utf-8",
    )


def write_significant_comparisons_latex(
    statistics: pd.DataFrame,
) -> None:
    significant = statistics.loc[
        statistics["significant_global"]
        & statistics["mae_gain_cycles"].gt(0)
    ].copy()

    if significant.empty:
        latex_content = "% No globally significant improvements detected.\n"
    else:
        significant["Budget"] = (
            (100.0 * significant["nominal_budget"])
            .round()
            .astype(int)
            .astype(str)
            + r"\%"
        )
        significant["MAE gain"] = significant["mae_gain_cycles"].map(
            lambda value: f"{value:.2f}"
        )
        significant["Gain"] = significant["mae_gain_percent"].map(
            lambda value: f"{value:.2f}\\%"
        )
        significant["$p_{\\mathrm{Holm}}$"] = significant[
            "p_holm_global"
        ].map(
            lambda value: (
                f"{value:.4f}" if value >= 0.0001 else "$<0.0001$"
            )
        )
        latex_content = significant[
            [
                "batch_label",
                "Budget",
                "method_label",
                "MAE gain",
                "Gain",
                "$p_{\\mathrm{Holm}}$",
            ]
        ].rename(
            columns={
                "batch_label": "Held-out batch",
                "method_label": "Selection method",
            }
        ).to_latex(
            index=False,
            escape=False,
            column_format="lllrcc",
            caption=(
                "Globally Holm-corrected paired improvements over "
                "random selection."
            ),
            label="tab:deep_active_significant",
        )

    (TABLE_DIR / "significant_improvements_vs_random.tex").write_text(
        latex_content,
        encoding="utf-8",
    )


def plot_performance_vs_budget(summary: pd.DataFrame) -> None:
    for test_batch in BATCH_ORDER:
        batch_data = summary.loc[summary["test_batch"].eq(test_batch)]
        figure, axis = plt.subplots(figsize=(8.0, 5.5))

        for method in METHOD_ORDER:
            method_data = batch_data.loc[
                batch_data["method"].eq(method)
            ].sort_values("nominal_budget")
            axis.errorbar(
                100.0 * method_data["nominal_budget"],
                method_data["mae_mean"],
                yerr=method_data["mae_std"],
                marker="o",
                linewidth=1.8,
                capsize=3,
                label=METHOD_LABELS[method],
            )

        axis.set_xlabel("Labeling budget (%)")
        axis.set_ylabel("MAE (cycles)")
        axis.set_title(f"{BATCH_LABELS[test_batch]} deep active selection")
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)
        figure.tight_layout()

        pdf_path = FIGURE_DIR / f"performance_vs_budget_{test_batch}.pdf"
        figure.savefig(pdf_path, dpi=400, bbox_inches="tight")
        figure.savefig(pdf_path.with_suffix(".png"), dpi=400, bbox_inches="tight")
        plt.close(figure)


def plot_gain_heatmap(statistics: pd.DataFrame) -> None:
    gain_table = statistics.pivot_table(
        index=["test_batch", "method"],
        columns="nominal_budget",
        values="mae_gain_percent",
        aggfunc="mean",
    ).reindex(
        pd.MultiIndex.from_product(
            [BATCH_ORDER, ACTIVE_METHODS],
            names=["test_batch", "method"],
        )
    )

    matrix = gain_table.to_numpy(float)
    figure, axis = plt.subplots(figsize=(10.5, 7.0))
    image = axis.imshow(matrix, aspect="auto")

    budget_labels = [
        f"{int(round(100 * value))}%" for value in gain_table.columns
    ]
    row_labels = [
        f"{BATCH_LABELS[batch]} — {METHOD_LABELS[method]}"
        for batch, method in gain_table.index
    ]

    axis.set_xticks(np.arange(len(budget_labels)))
    axis.set_xticklabels(budget_labels)
    axis.set_yticks(np.arange(len(row_labels)))
    axis.set_yticklabels(row_labels)
    axis.set_xlabel("Labeling budget")
    axis.set_title("MAE gain relative to random selection (%)")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            if np.isfinite(value):
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                )

    figure.colorbar(image, ax=axis, label="MAE gain (%)")
    figure.tight_layout()

    pdf_path = FIGURE_DIR / "gain_vs_random_heatmap.pdf"
    figure.savefig(pdf_path, dpi=400, bbox_inches="tight")
    figure.savefig(pdf_path.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(figure)


def plot_best_gain_by_budget(best_table: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9.0, 5.8))
    x_positions = np.arange(len(BATCH_ORDER))
    selected_budgets = [0.20, 0.30, 0.40, 0.50, 0.75]
    width = 0.15

    for budget_index, budget in enumerate(selected_budgets):
        budget_data = best_table.loc[
            best_table["nominal_budget"].eq(budget)
        ].set_index("test_batch").reindex(BATCH_ORDER)
        offset = (
            budget_index - (len(selected_budgets) - 1) / 2
        ) * width
        axis.bar(
            x_positions + offset,
            budget_data["gain_vs_random_percent"],
            width=width,
            label=f"{int(round(100 * budget))}%",
        )

    axis.axhline(0.0, linewidth=1.0)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([BATCH_LABELS[b] for b in BATCH_ORDER])
    axis.set_ylabel("Best MAE gain over random (%)")
    axis.set_xlabel("Held-out batch")
    axis.legend(title="Budget", frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()

    pdf_path = FIGURE_DIR / "best_gain_by_budget.pdf"
    figure.savefig(pdf_path, dpi=400, bbox_inches="tight")
    figure.savefig(pdf_path.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(figure)


def build_report(
    best_table: pd.DataFrame,
    statistics: pd.DataFrame,
) -> str:
    lines = [
        "DEEP ACTIVE LEARNING RESULTS ANALYSIS",
        "=" * 60,
        "",
    ]

    for test_batch in BATCH_ORDER:
        lines.extend([BATCH_LABELS[test_batch], "-" * 60])
        batch_best = best_table.loc[
            best_table["test_batch"].eq(test_batch)
            & best_table["nominal_budget"].between(0.20, 0.75)
        ].sort_values("gain_vs_random_percent", ascending=False)

        for _, row in batch_best.head(3).iterrows():
            lines.append(
                f"Budget {100 * row['nominal_budget']:.0f}%: "
                f"{row['best_method_label']} | "
                f"MAE={row['best_mae_mean']:.2f} | "
                f"gain={row['gain_vs_random_percent']:.2f}%"
            )
        lines.append("")

    significant = statistics.loc[
        statistics["significant_global"]
        & statistics["mae_gain_cycles"].gt(0)
    ].sort_values(["test_batch", "nominal_budget", "p_holm_global"])

    lines.extend(["Globally Holm-significant improvements", "-" * 60])
    if significant.empty:
        lines.append("None detected at alpha=0.05.")
    else:
        for _, row in significant.iterrows():
            lines.append(
                f"{row['batch_label']} | "
                f"budget={100 * row['nominal_budget']:.0f}% | "
                f"{row['method_label']} | "
                f"gain={row['mae_gain_percent']:.2f}% | "
                f"p_Holm={row['p_holm_global']:.6f}"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    dataframe = load_metrics()
    summary = build_performance_summary(dataframe)
    best_table = build_best_method_table(summary)
    statistics = build_paired_statistics(dataframe)

    summary_path = TABLE_DIR / "deep_active_performance_summary.csv"
    best_path = TABLE_DIR / "best_method_by_batch_and_budget.csv"
    statistics_path = TABLE_DIR / "paired_statistics_vs_random.csv"
    significant_path = TABLE_DIR / "significant_improvements_vs_random.csv"

    summary.to_csv(summary_path, index=False)
    best_table.to_csv(best_path, index=False)
    statistics.to_csv(statistics_path, index=False)

    significant = statistics.loc[
        statistics["significant_global"]
        & statistics["mae_gain_cycles"].gt(0)
    ].copy()
    significant.to_csv(significant_path, index=False)

    write_best_method_latex(best_table)
    write_significant_comparisons_latex(statistics)
    plot_performance_vs_budget(summary)
    plot_gain_heatmap(statistics)
    plot_best_gain_by_budget(best_table)

    report_path = LOG_DIR / "deep_active_learning_analysis.txt"
    report_path.write_text(
        build_report(best_table, statistics),
        encoding="utf-8",
    )

    print("=" * 80)
    print("DEEP ACTIVE LEARNING ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Summary: {summary_path}")
    print(f"Best methods: {best_path}")
    print(f"Statistics: {statistics_path}")
    print(f"Significant results: {significant_path}")
    print(f"Report: {report_path}")
    print(f"Figures: {FIGURE_DIR}")

    print("\nBest intermediate-budget results:")
    print(
        best_table.loc[
            best_table["nominal_budget"].between(0.20, 0.75)
        ].sort_values(
            ["test_batch", "nominal_budget"]
        )[
            [
                "test_batch",
                "nominal_budget",
                "best_method",
                "best_mae_mean",
                "gain_vs_random_percent",
            ]
        ].to_string(index=False)
    )

    print("\nGlobally Holm-significant improvements over random:")
    if significant.empty:
        print("None.")
    else:
        print(
            significant[
                [
                    "test_batch",
                    "nominal_budget",
                    "method",
                    "mae_gain_cycles",
                    "mae_gain_percent",
                    "p_holm_global",
                ]
            ].sort_values(
                ["test_batch", "nominal_budget"]
            ).to_string(index=False)
        )


if __name__ == "__main__":
    main()
