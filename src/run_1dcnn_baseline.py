from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "stanford_mit_1dcnn_curves.npz"
RESULTS_ROOT = ROOT / "results" / "Li_Bt_2" / "deep_learning" / "cnn_1d"
TABLE_DIR = RESULTS_ROOT / "tables"
PREDICTION_DIR = RESULTS_ROOT / "predictions"
MODEL_DIR = RESULTS_ROOT / "models"
LOG_DIR = RESULTS_ROOT / "logs"

for directory in [TABLE_DIR, PREDICTION_DIR, MODEL_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

TEST_BATCHES = ["batch1", "batch2", "batch3"]
N_REPEATS = 20
VALIDATION_FRACTION = 0.20
MAX_EPOCHS = 500
PATIENCE = 50
BATCH_SIZE = 16
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
DROPOUT_RATE = 0.25
RANDOM_SEED = 2026
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class CNN1DRegressor(nn.Module):
    def __init__(self, n_channels: int, dropout_rate: float) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.regression_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regression_head(self.feature_extractor(x)).squeeze(-1)


class ChannelStandardizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "ChannelStandardizer":
        if x.ndim != 3:
            raise ValueError(f"Expected a 3D tensor, received {x.shape}")
        self.mean_ = x.mean(axis=(0, 2), keepdims=True)
        self.std_ = x.std(axis=(0, 2), keepdims=True)
        self.std_ = np.where(self.std_ < 1.0e-8, 1.0, self.std_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ChannelStandardizer has not been fitted.")
        return ((x - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def calculate_metrics(y_true: np.ndarray, y_predicted: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_predicted)
    rmse = np.sqrt(mean_squared_error(y_true, y_predicted))
    r2 = r2_score(y_true, y_predicted)
    mape = 100.0 * np.mean(
        np.abs((y_true - y_predicted) / np.maximum(np.abs(y_true), 1.0))
    )
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "mape": float(mape)}


def load_dataset() -> dict[str, np.ndarray]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")
    loaded = np.load(INPUT_FILE, allow_pickle=False)
    required = {"X", "y", "cell_ids", "source_batches", "channel_names"}
    missing = required - set(loaded.files)
    if missing:
        raise KeyError(f"Missing arrays in NPZ file: {sorted(missing)}")
    x = loaded["X"].astype(np.float32)
    y = loaded["y"].astype(np.float32)
    cell_ids = loaded["cell_ids"].astype(str)
    source_batches = loaded["source_batches"].astype(str)
    channel_names = loaded["channel_names"].astype(str)
    if x.ndim != 3:
        raise ValueError(f"Expected X shape (cells, channels, points), got {x.shape}")
    if len(x) != len(y):
        raise ValueError("Number of samples in X and y differs.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Input data contain non-finite values.")
    return {
        "X": x,
        "y": y,
        "cell_ids": cell_ids,
        "source_batches": source_batches,
        "channel_names": channel_names,
    }


def make_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
) -> float:
    model.train()
    losses: list[float] = []
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        prediction = model(x_batch)
        loss = loss_function(prediction, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict_scaled(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(DEVICE, non_blocking=True)
            predictions.append(model(x_batch).cpu().numpy())
    return np.concatenate(predictions)


def evaluate_validation_mae(
    model: nn.Module,
    loader: DataLoader,
    target_scaler: StandardScaler,
    y_true_original: np.ndarray,
) -> float:
    prediction_scaled = predict_scaled(model, loader)
    prediction_original = target_scaler.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    ).ravel()
    return float(mean_absolute_error(y_true_original, prediction_original))


def determine_best_epoch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> tuple[int, float]:
    x_fit, x_validation, y_fit, y_validation = train_test_split(
        x_train,
        y_train,
        test_size=VALIDATION_FRACTION,
        random_state=seed,
    )
    channel_scaler = ChannelStandardizer()
    x_fit_scaled = channel_scaler.fit_transform(x_fit)
    x_validation_scaled = channel_scaler.transform(x_validation)
    target_scaler = StandardScaler()
    y_fit_scaled = target_scaler.fit_transform(y_fit.reshape(-1, 1)).ravel().astype(np.float32)
    y_validation_scaled = target_scaler.transform(y_validation.reshape(-1, 1)).ravel().astype(np.float32)
    train_loader = make_loader(x_fit_scaled, y_fit_scaled, BATCH_SIZE, True, seed)
    validation_loader = make_loader(x_validation_scaled, y_validation_scaled, BATCH_SIZE, False, seed)
    set_seed(seed)
    model = CNN1DRegressor(x_train.shape[1], DROPOUT_RATE).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_function = nn.HuberLoss(delta=1.0)
    best_epoch = 1
    best_validation_mae = np.inf
    best_state = deepcopy(model.state_dict())
    epochs_without_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(model, train_loader, optimizer, loss_function)
        validation_mae = evaluate_validation_mae(
            model, validation_loader, target_scaler, y_validation
        )
        if validation_mae < best_validation_mae - 1.0e-6:
            best_validation_mae = validation_mae
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return int(best_epoch), float(best_validation_mae)


def fit_full_training_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    best_epoch: int,
    seed: int,
) -> tuple[CNN1DRegressor, ChannelStandardizer, StandardScaler]:
    channel_scaler = ChannelStandardizer()
    x_train_scaled = channel_scaler.fit_transform(x_train)
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    train_loader = make_loader(x_train_scaled, y_train_scaled, BATCH_SIZE, True, seed)
    set_seed(seed)
    model = CNN1DRegressor(x_train.shape[1], DROPOUT_RATE).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_function = nn.HuberLoss(delta=1.0)
    for _ in range(best_epoch):
        train_epoch(model, train_loader, optimizer, loss_function)
    return model, channel_scaler, target_scaler


def predict_original_scale(
    model: nn.Module,
    channel_scaler: ChannelStandardizer,
    target_scaler: StandardScaler,
    x_test: np.ndarray,
) -> np.ndarray:
    x_test_scaled = channel_scaler.transform(x_test)
    dummy_y = np.zeros(len(x_test_scaled), dtype=np.float32)
    test_loader = make_loader(x_test_scaled, dummy_y, BATCH_SIZE, False, RANDOM_SEED)
    prediction_scaled = predict_scaled(model, test_loader)
    return target_scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()


def main() -> None:
    data = load_dataset()
    x = data["X"]
    y = data["y"]
    cell_ids = data["cell_ids"]
    source_batches = data["source_batches"]
    channel_names = data["channel_names"]

    print("=" * 90)
    print("1D-CNN RAW-CURVE BASELINE")
    print("=" * 90)
    print(f"Cells: {len(x)}")
    print(f"Input shape: {x.shape}")
    print(f"Channels: {len(channel_names)}")
    print(f"Curve length: {x.shape[2]}")
    print(f"Repeats: {N_REPEATS}")
    print(f"Device: {DEVICE}")
    print(f"Held-out batches: {TEST_BATCHES}")

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for batch_index, test_batch in enumerate(TEST_BATCHES):
        train_mask = source_batches != test_batch
        test_mask = source_batches == test_batch
        x_train, y_train = x[train_mask], y[train_mask]
        x_test, y_test = x[test_mask], y[test_mask]
        test_cell_ids = cell_ids[test_mask]

        print("\n" + "-" * 90)
        print(
            f"Held-out batch: {test_batch} | "
            f"Train={len(x_train)} | Test={len(x_test)}"
        )

        for repeat in range(N_REPEATS):
            seed = RANDOM_SEED + repeat * 100 + batch_index * 10000
            set_seed(seed)
            print(f"Test={test_batch:6s} | Repeat={repeat + 1:02d}/{N_REPEATS}")

            best_epoch, validation_mae = determine_best_epoch(
                x_train, y_train, seed
            )
            model, channel_scaler, target_scaler = fit_full_training_model(
                x_train, y_train, best_epoch, seed
            )
            y_prediction = predict_original_scale(
                model, channel_scaler, target_scaler, x_test
            )
            metrics = calculate_metrics(y_test, y_prediction)

            metric_rows.append(
                {
                    "test_batch": test_batch,
                    "repeat": repeat,
                    "seed": seed,
                    "n_train": len(x_train),
                    "n_test": len(x_test),
                    "n_channels": x.shape[1],
                    "curve_length": x.shape[2],
                    "best_epoch": best_epoch,
                    "validation_mae": validation_mae,
                    **metrics,
                }
            )

            for index in range(len(y_test)):
                prediction_rows.append(
                    {
                        "cell_id": test_cell_ids[index],
                        "source_batch": test_batch,
                        "repeat": repeat,
                        "seed": seed,
                        "cycle_life_true": float(y_test[index]),
                        "cycle_life_predicted": float(y_prediction[index]),
                    }
                )

            model_path = MODEL_DIR / f"cnn1d_{test_batch}_repeat_{repeat:02d}.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "channel_names": channel_names.tolist(),
                    "channel_mean": channel_scaler.mean_,
                    "channel_std": channel_scaler.std_,
                    "target_mean": target_scaler.mean_,
                    "target_scale": target_scaler.scale_,
                    "best_epoch": best_epoch,
                    "seed": seed,
                },
                model_path,
            )

    metrics_dataframe = pd.DataFrame(metric_rows)
    predictions_dataframe = pd.DataFrame(prediction_rows)

    metrics_path = TABLE_DIR / "cnn1d_baseline_metrics.csv"
    predictions_path = PREDICTION_DIR / "cnn1d_baseline_predictions.csv"
    metrics_dataframe.to_csv(metrics_path, index=False)
    predictions_dataframe.to_csv(predictions_path, index=False)

    summary = (
        metrics_dataframe.groupby("test_batch", as_index=False)
        .agg(
            n_train=("n_train", "first"),
            n_test=("n_test", "first"),
            best_epoch_mean=("best_epoch", "mean"),
            best_epoch_std=("best_epoch", "std"),
            validation_mae_mean=("validation_mae", "mean"),
            validation_mae_std=("validation_mae", "std"),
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

    summary_path = TABLE_DIR / "cnn1d_baseline_summary.csv"
    summary.to_csv(summary_path, index=False)

    configuration = {
        "input_file": str(INPUT_FILE),
        "device": str(DEVICE),
        "n_cells": int(len(x)),
        "input_shape": list(x.shape),
        "channel_names": channel_names.tolist(),
        "test_batches": TEST_BATCHES,
        "n_repeats": N_REPEATS,
        "validation_fraction": VALIDATION_FRACTION,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout_rate": DROPOUT_RATE,
        "loss": "HuberLoss",
        "optimizer": "AdamW",
        "input_normalization": "Train-only channel-wise standardization",
        "target_normalization": "Train-only StandardScaler",
        "random_seed": RANDOM_SEED,
    }

    configuration_path = LOG_DIR / "cnn1d_baseline_configuration.json"
    configuration_path.write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("1D-CNN BASELINE COMPLETE")
    print("=" * 90)
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {summary_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Configuration: {configuration_path}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
