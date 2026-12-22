from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_METRICS = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "tables"
    / "active_learning_baseline_metrics.csv"
)

DEEP_METRICS = (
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
    / "integrated_comparison"
)

TABLE_DIR = OUTPUT_ROOT / "tables"
FIGURE_DIR = OUTPUT_ROOT / "figures"
LOG_DIR = OUTPUT_ROOT / "logs"

for directory in [TABLE_DIR, FIGURE_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# Configuration
# ============================================================

BATCH_ORDER = ["batch1", "batch2", "batch3"]

BATCH_LABELS = {
    "batch1": "Batch 1",
    "batch2": "Batch 2",
    "batch3": "Batch 3",
}

TARGET_BUDGETS = [0.20, 0.30, 0.40, 0.50, 0.75]

FEATURE_METHODS = [
    "random",
    "uncertainty",
    "diversity",
    "hybrid",
]

DEEP_METHODS = [
    "random",
    "uncertainty",
    "latent_diversity",
    "latent_hybrid",
]

ALPHA = 0.05


# ============================================================
# Statistical utilities
# ============================================================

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
        multiplier = n_tests - rank + 1
        adjusted = min(1.0, multiplier * p_value)
        running_maximum = max(running_maximum, adjusted)
        adjusted_ordered[rank - 1] = running_maximum

    adjusted = np.empty(n_tests, dtype=float)
    adjusted[order] = adjusted_ordered

    return adjusted


def safe_wilcoxon(
    feature_values: np.ndarray,
    deep_values: np.ndarray,
) -> tuple[float, float]:
    differences = feature_values - deep_values

    if np.allclose(differences, 0.0):
        return 0.0, 1.0

    result = wilcoxon(
        differences,
        alternative="two-sided",
        zero_method="wilcox",
        correction=False,
        mode="auto",
    )

    return float(result.statistic), float(result.pvalue)


# ============================================================
# Data loading and harmonization
# ============================================================

def load_feature_metrics() -> pd.DataFrame:
    if not FEATURE_METRICS.exists():
        raise FileNotFoundError(
            f"Feature-based metrics file not found: {FEATURE_METRICS}"
        )

    dataframe = pd.read_csv(FEATURE_METRICS)

    required = {
        "test_batch",
        "method",
        "repeat",
        "n_train_pool",
        "n_selected",
        "selected_fraction",
        "mae",
        "rmse",
        "r2",
        "mape",
    }

    missing = required - set(dataframe.columns)

    if missing:
        raise KeyError(
            f"Feature-based metrics are missing columns: {sorted(missing)}"
        )

    dataframe = dataframe.loc[
        dataframe["test_batch"].isin(BATCH_ORDER)
        & dataframe["method"].isin(FEATURE_METHODS)
    ].copy()

    dataframe["framework"] = "feature_based"
    dataframe["actual_fraction"] = dataframe["selected_fraction"].astype(float)

    return dataframe


def load_deep_metrics() -> pd.DataFrame:
    if not DEEP_METRICS.exists():
        raise FileNotFoundError(
            f"Deep latent metrics file not found: {DEEP_METRICS}"
        )

    dataframe = pd.read_csv(DEEP_METRICS)

    required = {
        "test_batch",
        "method",
        "repeat",
        "nominal_budget",
        "selected_fraction",
        "n_selected",
        "n_pool",
        "mae",
        "rmse",
        "r2",
        "mape",
    }

    missing = required - set(dataframe.columns)

    if missing:
        raise KeyError(
            f"Deep latent metrics are missing columns: {sorted(missing)}"
        )

    dataframe = dataframe.loc[
        dataframe["test_batch"].isin(BATCH_ORDER)
        & dataframe["method"].isin(DEEP_METHODS)
    ].copy()

    dataframe["framework"] = "deep_latent"
    dataframe["actual_fraction"] = dataframe["selected_fraction"].astype(float)

    return dataframe


def assign_target_budget(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    output_rows: list[pd.DataFrame] = []

    for test_batch in BATCH_ORDER:
        batch_data = dataframe.loc[
            dataframe["test_batch"].eq(test_batch)
        ].copy()

        available_fractions = np.sort(
            batch_data["actual_fraction"].unique()
        )

        for target_budget in TARGET_BUDGETS:
            closest_fraction = float(
                available_fractions[
                    np.argmin(
                        np.abs(
                            available_fractions
                            - target_budget
                        )
                    )
                ]
            )

            selected = batch_data.loc[
                batch_data["actual_fraction"].eq(
                    closest_fraction
                )
            ].copy()

            selected["target_budget"] = target_budget
            selected["budget_distance"] = abs(
                closest_fraction - target_budget
            )

            output_rows.append(selected)

    matched = pd.concat(
        output_rows,
        ignore_index=True,
    )

    return matched


def validate_unique(
    dataframe: pd.DataFrame,
    label: str,
) -> None:
    key_columns = [
        "test_batch",
        "target_budget",
        "method",
        "repeat",
    ]

    duplicate_mask = dataframe.duplicated(
        subset=key_columns,
        keep=False,
    )

    if duplicate_mask.any():
        duplicates = dataframe.loc[
            duplicate_mask,
            key_columns,
        ].head(20)

        raise ValueError(
            f"Duplicate rows detected in {label} data:\n{duplicates}"
        )


# ============================================================
# Best method within each framework
# ============================================================

def build_method_summary(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    summary = (
        dataframe.groupby(
            [
                "framework",
                "test_batch",
                "target_budget",
                "actual_fraction",
                "n_selected",
                "method",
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

    return summary


def select_best_method(
    summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    group_columns = [
        "framework",
        "test_batch",
        "target_budget",
    ]

    for keys, group in summary.groupby(
        group_columns,
        sort=False,
    ):
        framework, test_batch, target_budget = keys

        best = (
            group.sort_values(
                ["mae_mean", "rmse_mean"],
                ascending=True,
            )
            .iloc[0]
        )

        rows.append(
            {
                "framework": framework,
                "test_batch": test_batch,
                "target_budget": float(target_budget),
                "actual_fraction": float(
                    best["actual_fraction"]
                ),
                "n_selected": int(best["n_selected"]),
                "best_method": str(best["method"]),
                "mae_mean": float(best["mae_mean"]),
                "mae_std": float(best["mae_std"]),
                "rmse_mean": float(best["rmse_mean"]),
                "rmse_std": float(best["rmse_std"]),
                "r2_mean": float(best["r2_mean"]),
                "r2_std": float(best["r2_std"]),
                "mape_mean": float(best["mape_mean"]),
                "mape_std": float(best["mape_std"]),
                "n_repeats": int(best["n_repeats"]),
            }
        )

    return pd.DataFrame(rows)


def extract_best_repeat_rows(
    dataframe: pd.DataFrame,
    best_methods: pd.DataFrame,
    framework: str,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    selected_best = best_methods.loc[
        best_methods["framework"].eq(framework)
    ]

    for _, best in selected_best.iterrows():
        subset = dataframe.loc[
            dataframe["test_batch"].eq(
                best["test_batch"]
            )
            & dataframe["target_budget"].eq(
                best["target_budget"]
            )
            & dataframe["method"].eq(
                best["best_method"]
            )
        ].copy()

        subset["best_method"] = best["best_method"]

        rows.append(
            subset[
                [
                    "test_batch",
                    "target_budget",
                    "repeat",
                    "actual_fraction",
                    "n_selected",
                    "best_method",
                    "mae",
                    "rmse",
                    "r2",
                    "mape",
                ]
            ]
        )

    return pd.concat(rows, ignore_index=True)


# ============================================================
# Framework-level comparison
# ============================================================

def build_framework_comparison(
    best_methods: pd.DataFrame,
) -> pd.DataFrame:
    feature = (
        best_methods.loc[
            best_methods["framework"].eq(
                "feature_based"
            )
        ]
        .drop(columns="framework")
        .rename(
            columns={
                "actual_fraction": "feature_fraction",
                "n_selected": "feature_n_selected",
                "best_method": "feature_best_method",
                "mae_mean": "feature_mae_mean",
                "mae_std": "feature_mae_std",
                "rmse_mean": "feature_rmse_mean",
                "rmse_std": "feature_rmse_std",
                "r2_mean": "feature_r2_mean",
                "r2_std": "feature_r2_std",
                "mape_mean": "feature_mape_mean",
                "mape_std": "feature_mape_std",
                "n_repeats": "feature_n_repeats",
            }
        )
    )

    deep = (
        best_methods.loc[
            best_methods["framework"].eq(
                "deep_latent"
            )
        ]
        .drop(columns="framework")
        .rename(
            columns={
                "actual_fraction": "deep_fraction",
                "n_selected": "deep_n_selected",
                "best_method": "deep_best_method",
                "mae_mean": "deep_mae_mean",
                "mae_std": "deep_mae_std",
                "rmse_mean": "deep_rmse_mean",
                "rmse_std": "deep_rmse_std",
                "r2_mean": "deep_r2_mean",
                "r2_std": "deep_r2_std",
                "mape_mean": "deep_mape_mean",
                "mape_std": "deep_mape_std",
                "n_repeats": "deep_n_repeats",
            }
        )
    )

    comparison = feature.merge(
        deep,
        on=["test_batch", "target_budget"],
        how="inner",
        validate="one_to_one",
    )

    comparison["deep_gain_cycles"] = (
        comparison["feature_mae_mean"]
        - comparison["deep_mae_mean"]
    )

    comparison["deep_gain_percent"] = (
        100.0
        * comparison["deep_gain_cycles"]
        / comparison["feature_mae_mean"]
    )

    comparison["best_framework"] = np.where(
        comparison["deep_mae_mean"]
        < comparison["feature_mae_mean"],
        "deep_latent",
        np.where(
            comparison["deep_mae_mean"]
            > comparison["feature_mae_mean"],
            "feature_based",
            "tie",
        ),
    )

    return comparison


def build_paired_statistics(
    feature_rows: pd.DataFrame,
    deep_rows: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for test_batch in BATCH_ORDER:
        for target_budget in TARGET_BUDGETS:
            feature_subset = feature_rows.loc[
                feature_rows["test_batch"].eq(test_batch)
                & feature_rows["target_budget"].eq(
                    target_budget
                )
            ]

            deep_subset = deep_rows.loc[
                deep_rows["test_batch"].eq(test_batch)
                & deep_rows["target_budget"].eq(
                    target_budget
                )
            ]

            paired = (
                feature_subset[
                    [
                        "repeat",
                        "mae",
                        "best_method",
                        "actual_fraction",
                        "n_selected",
                    ]
                ]
                .rename(
                    columns={
                        "mae": "feature_mae",
                        "best_method": "feature_best_method",
                        "actual_fraction": "feature_fraction",
                        "n_selected": "feature_n_selected",
                    }
                )
                .merge(
                    deep_subset[
                        [
                            "repeat",
                            "mae",
                            "best_method",
                            "actual_fraction",
                            "n_selected",
                        ]
                    ].rename(
                        columns={
                            "mae": "deep_mae",
                            "best_method": "deep_best_method",
                            "actual_fraction": "deep_fraction",
                            "n_selected": "deep_n_selected",
                        }
                    ),
                    on="repeat",
                    how="inner",
                    validate="one_to_one",
                )
            )

            if paired.empty:
                continue

            feature_values = paired[
                "feature_mae"
            ].to_numpy(dtype=float)

            deep_values = paired[
                "deep_mae"
            ].to_numpy(dtype=float)

            statistic, p_value = safe_wilcoxon(
                feature_values,
                deep_values,
            )

            differences = feature_values - deep_values

            feature_mean = float(
                np.mean(feature_values)
            )

            deep_mean = float(
                np.mean(deep_values)
            )

            gain_cycles = float(
                np.mean(differences)
            )

            gain_percent = (
                100.0 * gain_cycles / feature_mean
                if feature_mean != 0.0
                else np.nan
            )

            rows.append(
                {
                    "test_batch": test_batch,
                    "target_budget": target_budget,
                    "feature_fraction": float(
                        paired["feature_fraction"].iloc[0]
                    ),
                    "deep_fraction": float(
                        paired["deep_fraction"].iloc[0]
                    ),
                    "feature_n_selected": int(
                        paired["feature_n_selected"].iloc[0]
                    ),
                    "deep_n_selected": int(
                        paired["deep_n_selected"].iloc[0]
                    ),
                    "feature_best_method": str(
                        paired["feature_best_method"].iloc[0]
                    ),
                    "deep_best_method": str(
                        paired["deep_best_method"].iloc[0]
                    ),
                    "n_pairs": len(paired),
                    "feature_mae_mean": feature_mean,
                    "deep_mae_mean": deep_mean,
                    "deep_gain_cycles": gain_cycles,
                    "deep_gain_percent": gain_percent,
                    "wins_deep": int(
                        np.sum(differences > 0)
                    ),
                    "ties": int(
                        np.sum(
                            np.isclose(
                                differences,
                                0.0,
                            )
                        )
                    ),
                    "losses_deep": int(
                        np.sum(differences < 0)
                    ),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                }
            )

    statistics = pd.DataFrame(rows)

    statistics["p_holm_global"] = holm_adjust(
        statistics["p_value"]
        .fillna(1.0)
        .to_numpy()
    )

    statistics["significant_global"] = (
        statistics["p_holm_global"] < ALPHA
    )

    statistics["direction"] = np.where(
        statistics["deep_gain_cycles"] > 0,
        "deep_better",
        np.where(
            statistics["deep_gain_cycles"] < 0,
            "feature_better",
            "tie",
        ),
    )

    return statistics


# ============================================================
# LaTeX table
# ============================================================

def write_latex_table(
    comparison: pd.DataFrame,
    statistics: pd.DataFrame,
) -> None:
    merged = comparison.merge(
        statistics[
            [
                "test_batch",
                "target_budget",
                "p_holm_global",
                "significant_global",
            ]
        ],
        on=["test_batch", "target_budget"],
        how="left",
        validate="one_to_one",
    )

    merged["Held-out batch"] = merged[
        "test_batch"
    ].map(BATCH_LABELS)

    merged["Budget"] = (
        100.0
        * merged["target_budget"]
    ).round().astype(int).astype(str) + r"\%"

    merged["Feature-based"] = merged.apply(
        lambda row: (
            f"{row['feature_best_method']} "
            f"({row['feature_mae_mean']:.2f} "
            f"$\\pm$ {row['feature_mae_std']:.2f})"
        ),
        axis=1,
    )

    merged["Deep latent"] = merged.apply(
        lambda row: (
            f"{row['deep_best_method']} "
            f"({row['deep_mae_mean']:.2f} "
            f"$\\pm$ {row['deep_mae_std']:.2f})"
        ),
        axis=1,
    )

    merged["Deep gain"] = merged[
        "deep_gain_percent"
    ].map(
        lambda value: f"{value:.2f}\\%"
    )

    merged["$p_{\\mathrm{Holm}}$"] = merged[
        "p_holm_global"
    ].map(
        lambda value: (
            f"{value:.4f}"
            if value >= 0.0001
            else "$<0.0001$"
        )
    )

    latex = (
        merged[
            [
                "Held-out batch",
                "Budget",
                "Feature-based",
                "Deep latent",
                "Deep gain",
                "$p_{\\mathrm{Holm}}$",
            ]
        ]
        .to_latex(
            index=False,
            escape=False,
            column_format="llcccc",
            caption=(
                "Comparison between the best feature-based and "
                "best CNN latent-space active-selection strategies "
                "at approximately matched labeling budgets. "
                "MAE values are reported as mean "
                "$\\pm$ standard deviation over 20 repeats."
            ),
            label="tab:feature_vs_deep_active",
        )
    )

    (
        TABLE_DIR
        / "integrated_comparison.tex"
    ).write_text(
        latex,
        encoding="utf-8",
    )


# ============================================================
# Figures
# ============================================================

def plot_feature_vs_deep(
    comparison: pd.DataFrame,
) -> None:
    for test_batch in BATCH_ORDER:
        batch = (
            comparison.loc[
                comparison["test_batch"].eq(
                    test_batch
                )
            ]
            .sort_values("target_budget")
        )

        figure, axis = plt.subplots(
            figsize=(8.0, 5.5)
        )

        x = 100.0 * batch["target_budget"]

        axis.errorbar(
            x,
            batch["feature_mae_mean"],
            yerr=batch["feature_mae_std"],
            marker="o",
            linewidth=1.8,
            capsize=3,
            label="Best feature-based",
        )

        axis.errorbar(
            x,
            batch["deep_mae_mean"],
            yerr=batch["deep_mae_std"],
            marker="s",
            linewidth=1.8,
            capsize=3,
            label="Best deep latent",
        )

        axis.set_xlabel("Labeling budget (%)")
        axis.set_ylabel("MAE (cycles)")
        axis.set_title(
            f"{BATCH_LABELS[test_batch]}: "
            "feature vs deep active selection"
        )

        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)

        figure.tight_layout()

        pdf_path = (
            FIGURE_DIR
            / f"feature_vs_deep_mae_{test_batch}.pdf"
        )

        figure.savefig(
            pdf_path,
            dpi=400,
            bbox_inches="tight",
        )

        figure.savefig(
            pdf_path.with_suffix(".png"),
            dpi=400,
            bbox_inches="tight",
        )

        plt.close(figure)


def plot_relative_gain_heatmap(
    comparison: pd.DataFrame,
) -> None:
    pivot = (
        comparison.pivot(
            index="test_batch",
            columns="target_budget",
            values="deep_gain_percent",
        )
        .reindex(BATCH_ORDER)
    )

    matrix = pivot.to_numpy(dtype=float)

    figure, axis = plt.subplots(
        figsize=(8.5, 4.8)
    )

    image = axis.imshow(
        matrix,
        aspect="auto",
    )

    axis.set_xticks(
        np.arange(len(pivot.columns))
    )

    axis.set_xticklabels(
        [
            f"{int(round(100 * value))}%"
            for value in pivot.columns
        ]
    )

    axis.set_yticks(
        np.arange(len(BATCH_ORDER))
    )

    axis.set_yticklabels(
        [
            BATCH_LABELS[batch]
            for batch in BATCH_ORDER
        ]
    )

    axis.set_xlabel("Approximate labeling budget")
    axis.set_title(
        "Deep latent MAE gain relative to "
        "feature-based selection (%)"
    )

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[
                row_index,
                column_index,
            ]

            axis.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
            )

    figure.colorbar(
        image,
        ax=axis,
        label="Deep gain (%)",
    )

    figure.tight_layout()

    pdf_path = (
        FIGURE_DIR
        / "relative_gain_heatmap.pdf"
    )

    figure.savefig(
        pdf_path,
        dpi=400,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight",
    )

    plt.close(figure)


def plot_best_framework_by_budget(
    comparison: pd.DataFrame,
) -> None:
    figure, axis = plt.subplots(
        figsize=(9.0, 5.8)
    )

    x_positions = np.arange(
        len(BATCH_ORDER)
    )

    width = 0.15

    for budget_index, budget in enumerate(
        TARGET_BUDGETS
    ):
        budget_data = (
            comparison.loc[
                comparison[
                    "target_budget"
                ].eq(budget)
            ]
            .set_index("test_batch")
            .reindex(BATCH_ORDER)
        )

        offset = (
            budget_index
            - (
                len(TARGET_BUDGETS)
                - 1
            )
            / 2
        ) * width

        axis.bar(
            x_positions + offset,
            budget_data["deep_gain_percent"],
            width=width,
            label=f"{int(round(100 * budget))}%",
        )

    axis.axhline(0.0, linewidth=1.0)

    axis.set_xticks(x_positions)

    axis.set_xticklabels(
        [
            BATCH_LABELS[batch]
            for batch in BATCH_ORDER
        ]
    )

    axis.set_ylabel(
        "Deep latent gain over feature-based (%)"
    )

    axis.set_xlabel("Held-out batch")

    axis.legend(
        title="Budget",
        frameon=False,
        ncol=3,
    )

    axis.grid(
        axis="y",
        alpha=0.25,
    )

    figure.tight_layout()

    pdf_path = (
        FIGURE_DIR
        / "best_framework_by_budget.pdf"
    )

    figure.savefig(
        pdf_path,
        dpi=400,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight",
    )

    plt.close(figure)


# ============================================================
# Report
# ============================================================

def build_report(
    comparison: pd.DataFrame,
    statistics: pd.DataFrame,
) -> str:
    lines: list[str] = []

    lines.append(
        "INTEGRATED FEATURE VS DEEP ACTIVE-LEARNING COMPARISON"
    )

    lines.append("=" * 72)
    lines.append("")

    for test_batch in BATCH_ORDER:
        lines.append(BATCH_LABELS[test_batch])
        lines.append("-" * 72)

        batch = (
            comparison.loc[
                comparison["test_batch"].eq(
                    test_batch
                )
            ]
            .sort_values("target_budget")
        )

        for _, row in batch.iterrows():
            lines.append(
                f"Budget {100 * row['target_budget']:.0f}% | "
                f"feature={row['feature_best_method']} "
                f"({row['feature_mae_mean']:.2f}) | "
                f"deep={row['deep_best_method']} "
                f"({row['deep_mae_mean']:.2f}) | "
                f"deep gain={row['deep_gain_percent']:.2f}%"
            )

        lines.append("")

    significant = statistics.loc[
        statistics["significant_global"]
    ]

    lines.append(
        "Globally Holm-significant framework differences"
    )

    lines.append("-" * 72)

    if significant.empty:
        lines.append(
            "None detected at alpha=0.05."
        )
    else:
        for _, row in significant.iterrows():
            lines.append(
                f"{BATCH_LABELS[row['test_batch']]} | "
                f"budget={100 * row['target_budget']:.0f}% | "
                f"direction={row['direction']} | "
                f"gain={row['deep_gain_percent']:.2f}% | "
                f"p_Holm={row['p_holm_global']:.6f}"
            )

    lines.append("")

    return "\n".join(lines)


# ============================================================
# Main
# ============================================================

def main() -> None:
    feature_raw = load_feature_metrics()
    deep_raw = load_deep_metrics()

    feature = assign_target_budget(
        feature_raw
    )

    deep = assign_target_budget(
        deep_raw
    )

    validate_unique(
        feature,
        "feature-based",
    )

    validate_unique(
        deep,
        "deep latent",
    )

    combined = pd.concat(
        [feature, deep],
        ignore_index=True,
    )

    method_summary = build_method_summary(
        combined
    )

    best_methods = select_best_method(
        method_summary
    )

    comparison = build_framework_comparison(
        best_methods
    )

    feature_repeat = extract_best_repeat_rows(
        feature,
        best_methods,
        "feature_based",
    )

    deep_repeat = extract_best_repeat_rows(
        deep,
        best_methods,
        "deep_latent",
    )

    statistics = build_paired_statistics(
        feature_repeat,
        deep_repeat,
    )

    method_summary.to_csv(
        TABLE_DIR / "framework_method_summary.csv",
        index=False,
    )

    best_methods.to_csv(
        TABLE_DIR
        / "best_method_within_each_framework.csv",
        index=False,
    )

    comparison.to_csv(
        TABLE_DIR
        / "feature_vs_deep_active_summary.csv",
        index=False,
    )

    statistics.to_csv(
        TABLE_DIR / "paired_statistics.csv",
        index=False,
    )

    comparison[
        [
            "test_batch",
            "target_budget",
            "feature_fraction",
            "deep_fraction",
            "feature_n_selected",
            "deep_n_selected",
            "feature_best_method",
            "deep_best_method",
            "feature_mae_mean",
            "deep_mae_mean",
            "deep_gain_percent",
            "best_framework",
        ]
    ].to_csv(
        TABLE_DIR
        / "best_framework_by_budget.csv",
        index=False,
    )

    write_latex_table(
        comparison,
        statistics,
    )

    plot_feature_vs_deep(comparison)
    plot_relative_gain_heatmap(comparison)
    plot_best_framework_by_budget(comparison)

    report = build_report(
        comparison,
        statistics,
    )

    report_path = (
        LOG_DIR
        / "integrated_comparison.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print("=" * 84)
    print(
        "INTEGRATED ACTIVE-LEARNING COMPARISON COMPLETE"
    )
    print("=" * 84)

    print(f"Feature metrics: {FEATURE_METRICS}")
    print(f"Deep metrics: {DEEP_METRICS}")
    print(
        "Summary:",
        TABLE_DIR
        / "feature_vs_deep_active_summary.csv",
    )
    print(
        "Statistics:",
        TABLE_DIR
        / "paired_statistics.csv",
    )
    print(
        "LaTeX table:",
        TABLE_DIR
        / "integrated_comparison.tex",
    )
    print(f"Figures: {FIGURE_DIR}")

    print("\nIntegrated comparison:")

    print(
        comparison[
            [
                "test_batch",
                "target_budget",
                "feature_fraction",
                "deep_fraction",
                "feature_best_method",
                "deep_best_method",
                "feature_mae_mean",
                "deep_mae_mean",
                "deep_gain_percent",
                "best_framework",
            ]
        ]
        .sort_values(
            ["test_batch", "target_budget"]
        )
        .to_string(index=False)
    )

    significant = statistics.loc[
        statistics["significant_global"]
    ]

    print(
        "\nGlobally Holm-significant "
        "framework comparisons:"
    )

    if significant.empty:
        print("None.")
    else:
        print(
            significant[
                [
                    "test_batch",
                    "target_budget",
                    "feature_best_method",
                    "deep_best_method",
                    "deep_gain_percent",
                    "p_holm_global",
                    "direction",
                ]
            ]
            .sort_values(
                ["test_batch", "target_budget"]
            )
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
