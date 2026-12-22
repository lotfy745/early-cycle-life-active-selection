from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch import nn


# ============================================================
# Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "data"
    / "processed"
    / "stanford_active_learning_features.csv"
)

RESULTS_ROOT = (
    ROOT
    / "results"
    / "Li_Bt_2"
    / "deep_learning"
)

TABLE_DIR = RESULTS_ROOT / "tables"
PREDICTION_DIR = RESULTS_ROOT / "predictions"
LOG_DIR = RESULTS_ROOT / "logs"
MODEL_DIR = RESULTS_ROOT / "models"

for directory in [
    TABLE_DIR,
    PREDICTION_DIR,
    LOG_DIR,
    MODEL_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


TARGET = "cycle_life"

TEST_BATCHES = [
    "batch1",
    "batch2",
    "batch3",
]

DROP_FEATURES = {
    "early_window",
    "chargetime_max",
    "chargetime_std",
    "chargetime_range",
    "first_cycle_duration",
    "tenth_cycle_duration",
}

IDENTIFIER_COLUMNS = {
    "cell_id",
    "source_batch",
    "charge_policy",
    "continuation_cell",
    "is_continued_from_batch2",
}

N_REPEATS = 20

VALIDATION_FRACTION = 0.20

MAX_EPOCHS = 1500
PATIENCE = 100

LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4

HIDDEN_DIMENSIONS = [128, 64]
DROPOUT_RATE = 0.20

RANDOM_SEED = 2026

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        True,
        warn_only=True,
    )


# ============================================================
# Model
# ============================================================

class MLPRegressor(nn.Module):
    def __init__(
        self,
        input_dimension: int,
        hidden_dimensions: list[int],
        dropout_rate: float,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        current_dimension = input_dimension

        for hidden_dimension in hidden_dimensions:
            layers.extend(
                [
                    nn.Linear(
                        current_dimension,
                        hidden_dimension,
                    ),
                    nn.LayerNorm(hidden_dimension),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                ]
            )

            current_dimension = hidden_dimension

        layers.append(
            nn.Linear(current_dimension, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(x).squeeze(-1)


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    y_predicted: np.ndarray,
) -> dict[str, float]:
    mae = mean_absolute_error(
        y_true,
        y_predicted,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_predicted,
        )
    )

    r2 = r2_score(
        y_true,
        y_predicted,
    )

    mape = (
        100.0
        * np.mean(
            np.abs(
                (
                    y_true
                    - y_predicted
                )
                /
                np.maximum(
                    np.abs(y_true),
                    1.0,
                )
            )
        )
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


# ============================================================
# Training helpers
# ============================================================

def train_for_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
) -> float:
    model.train()

    optimizer.zero_grad()

    prediction = model(x_train)

    loss = loss_function(
        prediction,
        y_train,
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0,
    )

    optimizer.step()

    return float(loss.item())


def validation_mae_original_scale(
    model: nn.Module,
    x_validation: torch.Tensor,
    y_validation_scaled: np.ndarray,
    target_scaler: StandardScaler,
) -> float:
    model.eval()

    with torch.no_grad():
        prediction_scaled = (
            model(x_validation)
            .cpu()
            .numpy()
            .reshape(-1, 1)
        )

    prediction = (
        target_scaler
        .inverse_transform(
            prediction_scaled
        )
        .ravel()
    )

    y_validation = (
        target_scaler
        .inverse_transform(
            y_validation_scaled.reshape(-1, 1)
        )
        .ravel()
    )

    return float(
        mean_absolute_error(
            y_validation,
            prediction,
        )
    )


def determine_best_epoch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> tuple[int, float]:
    (
        x_fit,
        x_validation,
        y_fit,
        y_validation,
    ) = train_test_split(
        x_train,
        y_train,
        test_size=VALIDATION_FRACTION,
        random_state=seed,
    )

    preprocessing = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),
            (
                "scaler",
                RobustScaler(
                    quantile_range=(10.0, 90.0),
                ),
            ),
        ]
    )

    x_fit_scaled = preprocessing.fit_transform(
        x_fit
    )

    x_validation_scaled = preprocessing.transform(
        x_validation
    )

    target_scaler = StandardScaler()

    y_fit_scaled = (
        target_scaler
        .fit_transform(
            y_fit.reshape(-1, 1)
        )
        .ravel()
    )

    y_validation_scaled = (
        target_scaler
        .transform(
            y_validation.reshape(-1, 1)
        )
        .ravel()
    )

    x_fit_tensor = torch.tensor(
        x_fit_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    y_fit_tensor = torch.tensor(
        y_fit_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    x_validation_tensor = torch.tensor(
        x_validation_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    model = MLPRegressor(
        input_dimension=x_fit_scaled.shape[1],
        hidden_dimensions=HIDDEN_DIMENSIONS,
        dropout_rate=DROPOUT_RATE,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_function = nn.HuberLoss(
        delta=1.0,
    )

    best_epoch = 1
    best_validation_mae = np.inf
    best_state = deepcopy(
        model.state_dict()
    )

    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_for_epoch(
            model=model,
            optimizer=optimizer,
            loss_function=loss_function,
            x_train=x_fit_tensor,
            y_train=y_fit_tensor,
        )

        validation_mae = (
            validation_mae_original_scale(
                model=model,
                x_validation=x_validation_tensor,
                y_validation_scaled=y_validation_scaled,
                target_scaler=target_scaler,
            )
        )

        if validation_mae < (
            best_validation_mae - 1.0e-6
        ):
            best_validation_mae = validation_mae
            best_epoch = epoch
            best_state = deepcopy(
                model.state_dict()
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= PATIENCE
        ):
            break

    model.load_state_dict(best_state)

    return (
        int(best_epoch),
        float(best_validation_mae),
    )


def fit_full_training_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    best_epoch: int,
    seed: int,
) -> tuple[
    MLPRegressor,
    Pipeline,
    StandardScaler,
]:
    preprocessing = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                ),
            ),
            (
                "scaler",
                RobustScaler(
                    quantile_range=(10.0, 90.0),
                ),
            ),
        ]
    )

    x_train_scaled = preprocessing.fit_transform(
        x_train
    )

    target_scaler = StandardScaler()

    y_train_scaled = (
        target_scaler
        .fit_transform(
            y_train.reshape(-1, 1)
        )
        .ravel()
    )

    x_train_tensor = torch.tensor(
        x_train_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    y_train_tensor = torch.tensor(
        y_train_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    set_seed(seed)

    model = MLPRegressor(
        input_dimension=x_train_scaled.shape[1],
        hidden_dimensions=HIDDEN_DIMENSIONS,
        dropout_rate=DROPOUT_RATE,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    loss_function = nn.HuberLoss(
        delta=1.0,
    )

    for _ in range(best_epoch):
        train_for_epoch(
            model=model,
            optimizer=optimizer,
            loss_function=loss_function,
            x_train=x_train_tensor,
            y_train=y_train_tensor,
        )

    return (
        model,
        preprocessing,
        target_scaler,
    )


def predict(
    model: nn.Module,
    preprocessing: Pipeline,
    target_scaler: StandardScaler,
    x_test: np.ndarray,
) -> np.ndarray:
    x_test_scaled = preprocessing.transform(
        x_test
    )

    x_test_tensor = torch.tensor(
        x_test_scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    model.eval()

    with torch.no_grad():
        prediction_scaled = (
            model(x_test_tensor)
            .cpu()
            .numpy()
            .reshape(-1, 1)
        )

    prediction = (
        target_scaler
        .inverse_transform(
            prediction_scaled
        )
        .ravel()
    )

    return prediction


# ============================================================
# Main experiment
# ============================================================

def main() -> None:
    dataframe = pd.read_csv(INPUT)

    numeric_columns = (
        dataframe
        .select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    feature_columns = [
        column
        for column in numeric_columns
        if column != TARGET
        and column not in DROP_FEATURES
        and column not in IDENTIFIER_COLUMNS
    ]

    print("=" * 90)
    print("MLP FEATURE-BASED DEEP-LEARNING BASELINE")
    print("=" * 90)
    print(f"Cells: {len(dataframe)}")
    print(f"Features used: {len(feature_columns)}")
    print(f"Repeats: {N_REPEATS}")
    print(f"Device: {DEVICE}")
    print(f"Held-out batches: {TEST_BATCHES}")

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for batch_index, test_batch in enumerate(
        TEST_BATCHES
    ):
        train_dataframe = dataframe[
            dataframe["source_batch"]
            != test_batch
        ].reset_index(drop=True)

        test_dataframe = dataframe[
            dataframe["source_batch"]
            == test_batch
        ].reset_index(drop=True)

        x_train = (
            train_dataframe[feature_columns]
            .to_numpy(dtype=float)
        )

        y_train = (
            train_dataframe[TARGET]
            .to_numpy(dtype=float)
        )

        x_test = (
            test_dataframe[feature_columns]
            .to_numpy(dtype=float)
        )

        y_test = (
            test_dataframe[TARGET]
            .to_numpy(dtype=float)
        )

        for repeat in range(N_REPEATS):
            seed = (
                RANDOM_SEED
                + repeat * 100
                + batch_index * 10000
            )

            set_seed(seed)

            print(
                f"Test={test_batch:6s} | "
                f"Repeat={repeat + 1:02d}/{N_REPEATS}"
            )

            (
                best_epoch,
                validation_mae,
            ) = determine_best_epoch(
                x_train=x_train,
                y_train=y_train,
                seed=seed,
            )

            (
                model,
                preprocessing,
                target_scaler,
            ) = fit_full_training_model(
                x_train=x_train,
                y_train=y_train,
                best_epoch=best_epoch,
                seed=seed,
            )

            y_prediction = predict(
                model=model,
                preprocessing=preprocessing,
                target_scaler=target_scaler,
                x_test=x_test,
            )

            metrics = calculate_metrics(
                y_true=y_test,
                y_predicted=y_prediction,
            )

            metric_rows.append(
                {
                    "test_batch": test_batch,
                    "repeat": repeat,
                    "seed": seed,
                    "n_train": len(train_dataframe),
                    "n_test": len(test_dataframe),
                    "n_features": len(feature_columns),
                    "best_epoch": best_epoch,
                    "validation_mae": validation_mae,
                    **metrics,
                }
            )

            for index in range(
                len(test_dataframe)
            ):
                prediction_rows.append(
                    {
                        "cell_id": test_dataframe.loc[
                            index,
                            "cell_id",
                        ],
                        "source_batch": test_batch,
                        "repeat": repeat,
                        "seed": seed,
                        "cycle_life_true": y_test[index],
                        "cycle_life_predicted": (
                            y_prediction[index]
                        ),
                    }
                )

            model_path = (
                MODEL_DIR
                / (
                    f"mlp_{test_batch}_"
                    f"repeat_{repeat:02d}.pt"
                )
            )

            torch.save(
                {
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "input_dimension": (
                        len(feature_columns)
                    ),
                    "hidden_dimensions": (
                        HIDDEN_DIMENSIONS
                    ),
                    "dropout_rate": (
                        DROPOUT_RATE
                    ),
                    "feature_columns": (
                        feature_columns
                    ),
                    "best_epoch": best_epoch,
                    "seed": seed,
                },
                model_path,
            )

    metrics_dataframe = pd.DataFrame(
        metric_rows
    )

    predictions_dataframe = pd.DataFrame(
        prediction_rows
    )

    metrics_path = (
        TABLE_DIR
        / "mlp_baseline_metrics.csv"
    )

    predictions_path = (
        PREDICTION_DIR
        / "mlp_baseline_predictions.csv"
    )

    metrics_dataframe.to_csv(
        metrics_path,
        index=False,
    )

    predictions_dataframe.to_csv(
        predictions_path,
        index=False,
    )

    summary = (
        metrics_dataframe.groupby(
            "test_batch",
            as_index=False,
        )
        .agg(
            n_train=("n_train", "first"),
            n_test=("n_test", "first"),
            best_epoch_mean=(
                "best_epoch",
                "mean",
            ),
            best_epoch_std=(
                "best_epoch",
                "std",
            ),
            validation_mae_mean=(
                "validation_mae",
                "mean",
            ),
            validation_mae_std=(
                "validation_mae",
                "std",
            ),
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
        / "mlp_baseline_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    configuration = {
        "input_file": str(INPUT),
        "device": str(DEVICE),
        "n_cells": len(dataframe),
        "n_features": len(feature_columns),
        "n_repeats": N_REPEATS,
        "test_batches": TEST_BATCHES,
        "validation_fraction": (
            VALIDATION_FRACTION
        ),
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_dimensions": (
            HIDDEN_DIMENSIONS
        ),
        "dropout_rate": DROPOUT_RATE,
        "loss": "HuberLoss",
        "optimizer": "AdamW",
        "target_scaling": "StandardScaler",
        "feature_scaling": (
            "RobustScaler(10th, 90th percentiles)"
        ),
        "random_seed": RANDOM_SEED,
    }

    configuration_path = (
        LOG_DIR
        / "mlp_baseline_configuration.json"
    )

    configuration_path.write_text(
        json.dumps(
            configuration,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("MLP BASELINE COMPLETE")
    print("=" * 90)
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {summary_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Configuration: {configuration_path}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
