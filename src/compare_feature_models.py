from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

EXTRA_TREES_FILE = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "tables"
    / "publication"
    / "table_full_data_performance.csv"
)

MLP_FILE = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_learning"
    / "tables"
    / "mlp_baseline_summary.csv"
)

OUTPUT_TABLE_DIR = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_learning"
    / "tables"
    / "publication"
)

OUTPUT_FIGURE_DIR = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_learning"
    / "figures"
    / "publication"
)

OUTPUT_TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def save_figure(
    figure: plt.Figure,
    name: str,
) -> None:
    for extension in ["pdf", "png", "svg"]:
        figure.savefig(
            OUTPUT_FIGURE_DIR
            / f"{name}.{extension}",
            dpi=400,
            bbox_inches="tight",
        )

    plt.close(figure)


def main() -> None:
    extra_trees = pd.read_csv(
        EXTRA_TREES_FILE
    )

    mlp = pd.read_csv(
        MLP_FILE
    )

    extra_trees = extra_trees.rename(
        columns={
            "mae_mean": "extra_trees_mae",
            "mae_std": "extra_trees_mae_std",
            "rmse_mean": "extra_trees_rmse",
            "rmse_std": "extra_trees_rmse_std",
            "r2_mean": "extra_trees_r2",
            "r2_std": "extra_trees_r2_std",
        }
    )

    mlp = mlp.rename(
        columns={
            "mae_mean": "mlp_mae",
            "mae_std": "mlp_mae_std",
            "rmse_mean": "mlp_rmse",
            "rmse_std": "mlp_rmse_std",
            "r2_mean": "mlp_r2",
            "r2_std": "mlp_r2_std",
        }
    )

    comparison = extra_trees[
        [
            "test_batch",
            "extra_trees_mae",
            "extra_trees_mae_std",
            "extra_trees_rmse",
            "extra_trees_rmse_std",
            "extra_trees_r2",
            "extra_trees_r2_std",
        ]
    ].merge(
        mlp[
            [
                "test_batch",
                "mlp_mae",
                "mlp_mae_std",
                "mlp_rmse",
                "mlp_rmse_std",
                "mlp_r2",
                "mlp_r2_std",
            ]
        ],
        on="test_batch",
        how="inner",
    )

    comparison["mlp_mae_change_percent"] = (
        100.0
        * (
            comparison["extra_trees_mae"]
            - comparison["mlp_mae"]
        )
        / comparison["extra_trees_mae"]
    )

    comparison["mlp_rmse_change_percent"] = (
        100.0
        * (
            comparison["extra_trees_rmse"]
            - comparison["mlp_rmse"]
        )
        / comparison["extra_trees_rmse"]
    )

    comparison["best_model_mae"] = np.where(
        comparison["mlp_mae"]
        < comparison["extra_trees_mae"],
        "MLP",
        "Extra Trees",
    )

    comparison.to_csv(
        OUTPUT_TABLE_DIR
        / "table_extra_trees_vs_mlp.csv",
        index=False,
    )

    latex_table = comparison[
        [
            "test_batch",
            "extra_trees_mae",
            "extra_trees_rmse",
            "extra_trees_r2",
            "mlp_mae",
            "mlp_rmse",
            "mlp_r2",
            "mlp_mae_change_percent",
            "best_model_mae",
        ]
    ].to_latex(
        index=False,
        float_format="%.3f",
        caption=(
            "Cross-batch comparison between the "
            "feature-based Extra Trees and MLP models."
        ),
        label="tab:extra_trees_vs_mlp",
    )

    (
        OUTPUT_TABLE_DIR
        / "table_extra_trees_vs_mlp.tex"
    ).write_text(
        latex_table,
        encoding="utf-8",
    )

    batches = comparison[
        "test_batch"
    ].tolist()

    x = np.arange(len(batches))
    width = 0.36

    figure, axis = plt.subplots(
        figsize=(8.0, 5.2)
    )

    axis.bar(
        x - width / 2,
        comparison["extra_trees_mae"],
        width,
        yerr=comparison[
            "extra_trees_mae_std"
        ],
        capsize=4,
        label="Extra Trees",
    )

    axis.bar(
        x + width / 2,
        comparison["mlp_mae"],
        width,
        yerr=comparison["mlp_mae_std"],
        capsize=4,
        label="MLP",
    )

    axis.set_xticks(x)

    axis.set_xticklabels(
        [
            batch.replace(
                "batch",
                "Batch ",
            )
            for batch in batches
        ]
    )

    axis.set_ylabel("MAE (cycles)")
    axis.set_xlabel("Held-out batch")
    axis.legend(frameon=False)

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    figure.tight_layout()

    save_figure(
        figure,
        "figure_extra_trees_vs_mlp_mae",
    )

    print("=" * 88)
    print("FEATURE-MODEL COMPARISON")
    print("=" * 88)

    print(
        comparison[
            [
                "test_batch",
                "extra_trees_mae",
                "mlp_mae",
                "mlp_mae_change_percent",
                "best_model_mae",
            ]
        ].to_string(index=False)
    )

    print("\nOutputs created:")
    print(
        OUTPUT_TABLE_DIR
        / "table_extra_trees_vs_mlp.csv"
    )
    print(
        OUTPUT_TABLE_DIR
        / "table_extra_trees_vs_mlp.tex"
    )
    print(
        OUTPUT_FIGURE_DIR
        / "figure_extra_trees_vs_mlp_mae.pdf"
    )


if __name__ == "__main__":
    main()
