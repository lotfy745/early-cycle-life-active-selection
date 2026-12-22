from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "data"
    / "processed"
    / "stanford_active_learning_features.csv"
)

RESULTS_DIR = ROOT / "results/Li_Bt_2"
TABLE_DIR = RESULTS_DIR / "tables"
PREDICTION_DIR = RESULTS_DIR / "predictions"
LOG_DIR = RESULTS_DIR / "logs"

for directory in [TABLE_DIR, PREDICTION_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


ID_COLS = [
    "cell_id",
    "source_batch",
    "charge_policy",
    "continuation_cell",
    "is_continued_from_batch2",
]

TARGET = "cycle_life"

DROP_FEATURES = {
    # These columns contain clearly corrupted or diagnostic-duration values.
    "chargetime_max",
    "chargetime_std",
    "chargetime_range",
    "first_cycle_duration",
    "tenth_cycle_duration",
}

METHODS = [
    "random",
    "uncertainty",
    "diversity",
    "hybrid",
]

TEST_BATCHES = [
    "batch1",
    "batch2",
    "batch3",
]

BUDGET_FRACTIONS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.75,
    1.00,
]

N_REPEATS = 20
INITIAL_FRACTION = 0.10
ACQUISITION_BATCH_SIZE = 3
HYBRID_LAMBDA = 0.50
RANDOM_SEED = 2026


def make_model(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        bootstrap=True,
        max_samples=None,
        random_state=seed,
        n_jobs=-1,
    )


def fit_preprocessor(
    x_selected: np.ndarray,
    max_components: int = 20,
) -> tuple[Pipeline, PCA | None]:
    preprocessing = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                RobustScaler(
                    quantile_range=(10.0, 90.0),
                ),
            ),
        ]
    )

    x_scaled = preprocessing.fit_transform(x_selected)

    n_components = min(
        max_components,
        x_scaled.shape[0] - 1,
        x_scaled.shape[1],
    )

    if n_components < 2:
        return preprocessing, None

    pca = PCA(
        n_components=n_components,
        random_state=RANDOM_SEED,
    )
    pca.fit(x_scaled)

    return preprocessing, pca


def transform_features(
    preprocessing: Pipeline,
    pca: PCA | None,
    x: np.ndarray,
) -> np.ndarray:
    x_scaled = preprocessing.transform(x)

    if pca is None:
        return x_scaled

    return pca.transform(x_scaled)


def tree_uncertainty(
    model: ExtraTreesRegressor,
    x: np.ndarray,
) -> np.ndarray:
    tree_predictions = np.column_stack(
        [
            estimator.predict(x)
            for estimator in model.estimators_
        ]
    )

    return np.std(
        tree_predictions,
        axis=1,
        ddof=1,
    )


def minimum_distance_to_selected(
    candidate_embeddings: np.ndarray,
    selected_embeddings: np.ndarray,
) -> np.ndarray:
    differences = (
        candidate_embeddings[:, None, :]
        -
        selected_embeddings[None, :, :]
    )

    distances = np.sqrt(
        np.sum(
            differences ** 2,
            axis=2,
        )
    )

    return np.min(
        distances,
        axis=1,
    )


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    minimum = np.nanmin(values)
    maximum = np.nanmax(values)

    if not np.isfinite(minimum) or not np.isfinite(maximum):
        return np.zeros_like(values)

    span = maximum - minimum

    if span <= 1e-12:
        return np.zeros_like(values)

    return (values - minimum) / span


def select_next_batch(
    method: str,
    rng: np.random.Generator,
    model: ExtraTreesRegressor,
    x_selected_model: np.ndarray,
    x_candidate_model: np.ndarray,
    x_selected_embedding: np.ndarray,
    x_candidate_embedding: np.ndarray,
    candidate_indices: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    batch_size = min(
        batch_size,
        len(candidate_indices),
    )

    if method == "random":
        local_positions = rng.choice(
            len(candidate_indices),
            size=batch_size,
            replace=False,
        )
        return candidate_indices[local_positions]

    uncertainty = tree_uncertainty(
        model,
        x_candidate_model,
    )

    diversity = minimum_distance_to_selected(
        x_candidate_embedding,
        x_selected_embedding,
    )

    uncertainty_norm = normalize(uncertainty)
    diversity_norm = normalize(diversity)

    if method == "uncertainty":
        score = uncertainty_norm
    elif method == "diversity":
        score = diversity_norm
    elif method == "hybrid":
        score = (
            HYBRID_LAMBDA * uncertainty_norm
            +
            (1.0 - HYBRID_LAMBDA) * diversity_norm
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    ranked_positions = np.argsort(score)[::-1]
    selected_positions = ranked_positions[:batch_size]

    return candidate_indices[selected_positions]


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    r2 = r2_score(
        y_true,
        y_pred,
    )

    mape = np.mean(
        np.abs(
            (y_true - y_pred)
            /
            np.maximum(
                np.abs(y_true),
                1e-8,
            )
        )
    ) * 100.0

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


def run_single_experiment(
    dataframe: pd.DataFrame,
    feature_cols: list[str],
    test_batch: str,
    method: str,
    repeat: int,
) -> tuple[list[dict], list[dict]]:
    # The fold/repeat seed is independent of the acquisition method.
    # Therefore, every method starts from exactly the same initial cells.
    base_seed = (
        RANDOM_SEED
        + repeat * 100
        + TEST_BATCHES.index(test_batch) * 10000
    )

    # Separate RNG for the initial labeled pool.
    initial_rng = np.random.default_rng(base_seed)

    # Method-specific RNG is used only when stochastic acquisition is needed.
    acquisition_seed = (
        base_seed
        + METHODS.index(method) * 100000
        + 7919
    )
    acquisition_rng = np.random.default_rng(acquisition_seed)

    train_mask = dataframe["source_batch"] != test_batch
    test_mask = dataframe["source_batch"] == test_batch

    train_df = dataframe.loc[train_mask].reset_index(drop=True)
    test_df = dataframe.loc[test_mask].reset_index(drop=True)

    x_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df[TARGET].to_numpy(dtype=float)

    x_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=float)

    n_train = len(train_df)

    initial_size = max(
        8,
        int(np.ceil(INITIAL_FRACTION * n_train)),
    )
    initial_size = min(initial_size, n_train)

    # Target-independent initialization:
    # candidate cycle-life labels are not used to construct the initial pool.
    selected_indices = np.sort(
        initial_rng.choice(
            n_train,
            size=initial_size,
            replace=False,
        )
    )

    candidate_indices = np.setdiff1d(
        np.arange(n_train),
        selected_indices,
    )

    target_sizes = sorted(
        set(
            min(
                n_train,
                max(
                    initial_size,
                    int(np.ceil(fraction * n_train)),
                ),
            )
            for fraction in BUDGET_FRACTIONS
        )
    )

    metric_rows = []
    prediction_rows = []

    for target_size in target_sizes:
        while len(selected_indices) < target_size:
            preprocessing, pca = fit_preprocessor(
                x_train[selected_indices]
            )

            x_selected_model = preprocessing.transform(
                x_train[selected_indices]
            )

            x_candidate_model = preprocessing.transform(
                x_train[candidate_indices]
            )

            x_selected_embedding = transform_features(
                preprocessing,
                pca,
                x_train[selected_indices],
            )

            x_candidate_embedding = transform_features(
                preprocessing,
                pca,
                x_train[candidate_indices],
            )

            model = make_model(base_seed + len(selected_indices))

            model.fit(
                x_selected_model,
                y_train[selected_indices],
            )

            acquisition_size = min(
                ACQUISITION_BATCH_SIZE,
                target_size - len(selected_indices),
                len(candidate_indices),
            )

            acquired = select_next_batch(
                method=method,
                rng=acquisition_rng,
                model=model,
                x_selected_model=x_selected_model,
                x_candidate_model=x_candidate_model,
                x_selected_embedding=x_selected_embedding,
                x_candidate_embedding=x_candidate_embedding,
                candidate_indices=candidate_indices,
                batch_size=acquisition_size,
            )

            selected_indices = np.sort(
                np.concatenate(
                    [selected_indices, acquired]
                )
            )

            candidate_indices = np.setdiff1d(
                candidate_indices,
                acquired,
            )

        preprocessing, pca = fit_preprocessor(
            x_train[selected_indices]
        )

        x_selected_model = preprocessing.transform(
            x_train[selected_indices]
        )

        x_test_model = preprocessing.transform(
            x_test
        )

        final_model = make_model(
            base_seed + target_size + 999
        )

        final_model.fit(
            x_selected_model,
            y_train[selected_indices],
        )

        test_prediction = final_model.predict(
            x_test_model
        )

        test_uncertainty = tree_uncertainty(
            final_model,
            x_test_model,
        )

        metrics = calculate_metrics(
            y_test,
            test_prediction,
        )

        actual_fraction = (
            len(selected_indices)
            /
            n_train
        )

        metric_rows.append(
            {
                "test_batch": test_batch,
                "method": method,
                "repeat": repeat,
                "base_seed": base_seed,
                "acquisition_seed": acquisition_seed,
                "n_train_pool": n_train,
                "n_selected": len(selected_indices),
                "selected_fraction": actual_fraction,
                **metrics,
            }
        )

        for index in range(len(test_df)):
            prediction_rows.append(
                {
                    "cell_id": test_df.loc[index, "cell_id"],
                    "source_batch": test_df.loc[
                        index,
                        "source_batch",
                    ],
                    "test_batch": test_batch,
                    "method": method,
                    "repeat": repeat,
                    "n_selected": len(selected_indices),
                    "selected_fraction": actual_fraction,
                    "cycle_life_true": y_test[index],
                    "cycle_life_predicted": test_prediction[index],
                    "prediction_uncertainty": test_uncertainty[index],
                }
            )

    return metric_rows, prediction_rows


def main() -> None:
    dataframe = pd.read_csv(INPUT)

    numeric_cols = dataframe.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    feature_cols = [
        column
        for column in numeric_cols
        if column != TARGET
        and column not in DROP_FEATURES
    ]

    print("=" * 90)
    print("ACTIVE CELL-SELECTION BASELINE")
    print("=" * 90)
    print(f"Cells: {len(dataframe)}")
    print(f"Features used: {len(feature_cols)}")
    print(f"Repeats: {N_REPEATS}")
    print(f"Methods: {METHODS}")
    print(f"Test batches: {TEST_BATCHES}")

    all_metrics = []
    all_predictions = []

    for test_batch in TEST_BATCHES:
        for method in METHODS:
            for repeat in range(N_REPEATS):
                print(
                    f"Test={test_batch:6s} | "
                    f"Method={method:11s} | "
                    f"Repeat={repeat + 1:02d}/{N_REPEATS}"
                )

                metrics, predictions = run_single_experiment(
                    dataframe=dataframe,
                    feature_cols=feature_cols,
                    test_batch=test_batch,
                    method=method,
                    repeat=repeat,
                )

                all_metrics.extend(metrics)
                all_predictions.extend(predictions)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.DataFrame(all_predictions)

    metrics_path = (
        TABLE_DIR
        / "active_learning_baseline_metrics.csv"
    )

    predictions_path = (
        PREDICTION_DIR
        / "active_learning_baseline_predictions.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    summary = (
        metrics_df
        .groupby(
            [
                "test_batch",
                "method",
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
        )
    )

    summary_path = (
        TABLE_DIR
        / "active_learning_baseline_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    configuration = {
        "input": str(INPUT),
        "n_cells": len(dataframe),
        "n_features": len(feature_cols),
        "drop_features": sorted(DROP_FEATURES),
        "methods": METHODS,
        "test_batches": TEST_BATCHES,
        "budget_fractions": BUDGET_FRACTIONS,
        "n_repeats": N_REPEATS,
        "initial_fraction": INITIAL_FRACTION,
        "acquisition_batch_size": ACQUISITION_BATCH_SIZE,
        "hybrid_lambda": HYBRID_LAMBDA,
        "random_seed": RANDOM_SEED,
    }

    config_path = (
        LOG_DIR
        / "active_learning_baseline_configuration.json"
    )

    with config_path.open("w") as file:
        json.dump(
            configuration,
            file,
            indent=2,
        )

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETE")
    print("=" * 90)
    print("Metrics:", metrics_path)
    print("Summary:", summary_path)
    print("Predictions:", predictions_path)
    print("Configuration:", config_path)

    print("\nSummary preview:")
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
