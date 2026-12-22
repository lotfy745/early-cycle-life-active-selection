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
RESULTS_ROOT = ROOT / "results" / "Li_Bt_2" / "deep_active_learning"
TABLE_DIR = RESULTS_ROOT / "tables"
PREDICTION_DIR = RESULTS_ROOT / "predictions"
SELECTION_DIR = RESULTS_ROOT / "selections"
MODEL_DIR = RESULTS_ROOT / "models"
LOG_DIR = RESULTS_ROOT / "logs"
for directory in [TABLE_DIR, PREDICTION_DIR, SELECTION_DIR, MODEL_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

TEST_BATCHES = ["batch1", "batch2", "batch3"]
METHODS = ["random", "uncertainty", "latent_diversity", "latent_hybrid"]
BUDGET_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
N_REPEATS = 20
VALIDATION_FRACTION = 0.20
MAX_EPOCHS = 200
PATIENCE = 25
BATCH_SIZE = 16
LEARNING_RATE = 1.0e-3
WEIGHT_DECAY = 1.0e-4
DROPOUT_RATE = 0.25
MC_PASSES = 20
HYBRID_ALPHA = 0.50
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
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.regression_head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout_rate), nn.Linear(32, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regression_head(self.encode(x)).squeeze(-1)


class ChannelStandardizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "ChannelStandardizer":
        self.mean_ = x.mean(axis=(0, 2), keepdims=True)
        self.std_ = x.std(axis=(0, 2), keepdims=True)
        self.std_ = np.where(self.std_ < 1.0e-8, 1.0, self.std_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Channel standardizer is not fitted.")
        return ((x - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def load_dataset() -> dict[str, np.ndarray]:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")
    data = np.load(INPUT_FILE, allow_pickle=False)
    required = {"X", "y", "cell_ids", "source_batches", "channel_names"}
    missing = required - set(data.files)
    if missing:
        raise KeyError(f"Missing arrays: {sorted(missing)}")
    x = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    cell_ids = data["cell_ids"].astype(str)
    source_batches = data["source_batches"].astype(str)
    channel_names = data["channel_names"].astype(str)
    if x.ndim != 3:
        raise ValueError(f"Expected X with 3 dimensions, got {x.shape}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains non-finite values.")
    return {"X": x, "y": y, "cell_ids": cell_ids, "source_batches": source_batches, "channel_names": channel_names}


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator,
                      num_workers=0, pin_memory=torch.cuda.is_available())


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                loss_function: nn.Module) -> float:
    model.train()
    losses = []
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE, non_blocking=True)
        y_batch = y_batch.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        loss = loss_function(model(x_batch), y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def predict_scaled(model: nn.Module, x: np.ndarray) -> np.ndarray:
    loader = make_loader(x, np.zeros(len(x), dtype=np.float32), False, RANDOM_SEED)
    model.eval()
    predictions = []
    with torch.no_grad():
        for x_batch, _ in loader:
            predictions.append(model(x_batch.to(DEVICE, non_blocking=True)).cpu().numpy())
    return np.concatenate(predictions)


def calculate_metrics(y_true: np.ndarray, y_predicted: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_predicted)
    rmse = np.sqrt(mean_squared_error(y_true, y_predicted))
    r2 = r2_score(y_true, y_predicted)
    mape = 100.0 * np.mean(np.abs((y_true - y_predicted) / np.maximum(np.abs(y_true), 1.0)))
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "mape": float(mape)}


def normalize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    minimum = np.nanmin(values)
    maximum = np.nanmax(values)
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum - minimum < 1.0e-12:
        return np.zeros_like(values, dtype=float)
    return (values - minimum) / (maximum - minimum)


def determine_best_epoch(x_labeled: np.ndarray, y_labeled: np.ndarray, seed: int) -> tuple[int, float]:
    if len(x_labeled) < 6:
        return 30, float("nan")
    x_fit, x_validation, y_fit, y_validation = train_test_split(
        x_labeled, y_labeled, test_size=VALIDATION_FRACTION, random_state=seed)
    channel_scaler = ChannelStandardizer()
    x_fit_scaled = channel_scaler.fit_transform(x_fit)
    x_validation_scaled = channel_scaler.transform(x_validation)
    target_scaler = StandardScaler()
    y_fit_scaled = target_scaler.fit_transform(y_fit.reshape(-1, 1)).ravel().astype(np.float32)
    train_loader = make_loader(x_fit_scaled, y_fit_scaled, True, seed)
    set_seed(seed)
    model = CNN1DRegressor(x_labeled.shape[1], DROPOUT_RATE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.HuberLoss(delta=1.0)
    best_epoch = 1
    best_validation_mae = np.inf
    best_state = deepcopy(model.state_dict())
    no_improvement = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(model, train_loader, optimizer, loss_function)
        prediction_scaled = predict_scaled(model, x_validation_scaled)
        prediction = target_scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()
        validation_mae = mean_absolute_error(y_validation, prediction)
        if validation_mae < best_validation_mae - 1.0e-6:
            best_validation_mae = float(validation_mae)
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1
        if no_improvement >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return int(best_epoch), float(best_validation_mae)


def fit_model(x_labeled: np.ndarray, y_labeled: np.ndarray, seed: int):
    best_epoch, validation_mae = determine_best_epoch(x_labeled, y_labeled, seed)
    channel_scaler = ChannelStandardizer()
    x_scaled = channel_scaler.fit_transform(x_labeled)
    target_scaler = StandardScaler()
    y_scaled = target_scaler.fit_transform(y_labeled.reshape(-1, 1)).ravel().astype(np.float32)
    train_loader = make_loader(x_scaled, y_scaled, True, seed)
    set_seed(seed)
    model = CNN1DRegressor(x_labeled.shape[1], DROPOUT_RATE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.HuberLoss(delta=1.0)
    for _ in range(best_epoch):
        train_epoch(model, train_loader, optimizer, loss_function)
    return model, channel_scaler, target_scaler, best_epoch, validation_mae


def extract_latent(model: CNN1DRegressor, x_scaled: np.ndarray) -> np.ndarray:
    loader = make_loader(x_scaled, np.zeros(len(x_scaled), dtype=np.float32), False, RANDOM_SEED)
    model.eval()
    rows = []
    with torch.no_grad():
        for x_batch, _ in loader:
            rows.append(model.encode(x_batch.to(DEVICE, non_blocking=True)).cpu().numpy())
    return np.concatenate(rows, axis=0)


def enable_dropout_only(model: nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def mc_dropout_uncertainty(model: CNN1DRegressor, x_scaled: np.ndarray,
                           target_scaler: StandardScaler) -> tuple[np.ndarray, np.ndarray]:
    loader = make_loader(x_scaled, np.zeros(len(x_scaled), dtype=np.float32), False, RANDOM_SEED)
    passes = []
    for _ in range(MC_PASSES):
        enable_dropout_only(model)
        current = []
        with torch.no_grad():
            for x_batch, _ in loader:
                current.append(model(x_batch.to(DEVICE, non_blocking=True)).cpu().numpy())
        scaled = np.concatenate(current)
        original = target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()
        passes.append(original)
    matrix = np.stack(passes, axis=0)
    return matrix.mean(axis=0), matrix.std(axis=0, ddof=1)


def minimum_latent_distance(candidate_latent: np.ndarray, labeled_latent: np.ndarray) -> np.ndarray:
    distances = np.sqrt(np.sum((candidate_latent[:, None, :] - labeled_latent[None, :, :]) ** 2, axis=2))
    return distances.min(axis=1)


def choose_new_indices(method: str, model: CNN1DRegressor, channel_scaler: ChannelStandardizer,
                       target_scaler: StandardScaler, x_pool: np.ndarray, labeled_indices: np.ndarray,
                       unlabeled_indices: np.ndarray, n_to_add: int, rng: np.random.Generator):
    if n_to_add <= 0:
        return np.asarray([], dtype=int), {}
    if method == "random":
        chosen = rng.choice(unlabeled_indices, size=n_to_add, replace=False)
        return np.asarray(chosen, dtype=int), {int(i): {"uncertainty": np.nan, "diversity": np.nan, "score": np.nan} for i in chosen}
    x_labeled_scaled = channel_scaler.transform(x_pool[labeled_indices])
    x_unlabeled_scaled = channel_scaler.transform(x_pool[unlabeled_indices])
    latent_labeled = extract_latent(model, x_labeled_scaled)
    latent_unlabeled = extract_latent(model, x_unlabeled_scaled)
    _, uncertainty = mc_dropout_uncertainty(model, x_unlabeled_scaled, target_scaler)
    diversity = minimum_latent_distance(latent_unlabeled, latent_labeled)
    uncertainty_norm = normalize_scores(uncertainty)
    diversity_norm = normalize_scores(diversity)
    if method == "uncertainty":
        score = uncertainty_norm
    elif method == "latent_diversity":
        score = diversity_norm
    elif method == "latent_hybrid":
        score = HYBRID_ALPHA * uncertainty_norm + (1.0 - HYBRID_ALPHA) * diversity_norm
    else:
        raise ValueError(f"Unknown acquisition method: {method}")
    ranking = np.argsort(-score, kind="mergesort")
    selected_local = ranking[:n_to_add]
    chosen = unlabeled_indices[selected_local]
    metadata = {int(g): {"uncertainty": float(uncertainty[l]), "diversity": float(diversity[l]), "score": float(score[l])}
                for l, g in zip(selected_local, chosen)}
    return np.asarray(chosen, dtype=int), metadata


def main() -> None:
    data = load_dataset()
    x = data["X"]
    y = data["y"]
    cell_ids = data["cell_ids"]
    source_batches = data["source_batches"]
    channel_names = data["channel_names"]

    print("=" * 96)
    print("DEEP ACTIVE CELL SELECTION WITH CNN LATENT REPRESENTATIONS")
    print("=" * 96)
    print(f"Cells: {len(x)}")
    print(f"Input shape: {x.shape}")
    print("Latent dimension: 128")
    print(f"Methods: {METHODS}")
    print(f"Budgets: {BUDGET_FRACTIONS}")
    print(f"Repeats: {N_REPEATS}")
    print(f"MC passes: {MC_PASSES}")
    print(f"Device: {DEVICE}")

    metric_rows = []
    prediction_rows = []
    selection_rows = []

    for batch_index, test_batch in enumerate(TEST_BATCHES):
        train_mask = source_batches != test_batch
        test_mask = source_batches == test_batch
        x_pool, y_pool, pool_cell_ids = x[train_mask], y[train_mask], cell_ids[train_mask]
        x_test, y_test, test_cell_ids = x[test_mask], y[test_mask], cell_ids[test_mask]
        n_pool = len(x_pool)
        budget_sizes = [min(n_pool, max(2, int(round(f * n_pool)))) for f in BUDGET_FRACTIONS]
        print("\n" + "-" * 96)
        print(f"Held-out={test_batch} | Pool={n_pool} | Test={len(x_test)} | Budgets={budget_sizes}")

        for repeat in range(N_REPEATS):
            repeat_seed = RANDOM_SEED + batch_index * 10000 + repeat * 100
            rng_initial = np.random.default_rng(repeat_seed)
            shared_initial = np.sort(rng_initial.choice(np.arange(n_pool), size=budget_sizes[0], replace=False))

            for method_index, method in enumerate(METHODS):
                print(f"Test={test_batch:6s} | Method={method:16s} | Repeat={repeat + 1:02d}/{N_REPEATS}")
                acquisition_seed = repeat_seed + method_index * 1000
                rng_method = np.random.default_rng(acquisition_seed)
                labeled_indices = shared_initial.copy()

                for budget_index, budget_size in enumerate(budget_sizes):
                    if len(labeled_indices) < budget_size:
                        acquisition_model, acquisition_scaler, acquisition_target_scaler, _, _ = fit_model(
                            x_pool[labeled_indices], y_pool[labeled_indices], repeat_seed + budget_index * 10)
                        unlabeled_indices = np.setdiff1d(np.arange(n_pool), labeled_indices, assume_unique=False)
                        newly_selected, metadata = choose_new_indices(
                            method, acquisition_model, acquisition_scaler, acquisition_target_scaler,
                            x_pool, labeled_indices, unlabeled_indices, budget_size - len(labeled_indices), rng_method)
                        for selected_index in newly_selected:
                            details = metadata[int(selected_index)]
                            selection_rows.append({
                                "test_batch": test_batch, "method": method, "repeat": repeat, "seed": acquisition_seed,
                                "nominal_budget": BUDGET_FRACTIONS[budget_index], "selected_fraction": budget_size / n_pool,
                                "budget_size": budget_size, "cell_id": pool_cell_ids[selected_index],
                                "pool_index": int(selected_index), "uncertainty": details["uncertainty"],
                                "diversity": details["diversity"], "acquisition_score": details["score"],
                            })
                        labeled_indices = np.sort(np.concatenate([labeled_indices, newly_selected]))

                    model, channel_scaler, target_scaler, best_epoch, validation_mae = fit_model(
                        x_pool[labeled_indices], y_pool[labeled_indices], repeat_seed + budget_index * 10 + 1)
                    prediction_scaled = predict_scaled(model, channel_scaler.transform(x_test))
                    prediction = target_scaler.inverse_transform(prediction_scaled.reshape(-1, 1)).ravel()
                    metrics = calculate_metrics(y_test, prediction)
                    actual_fraction = len(labeled_indices) / n_pool
                    metric_rows.append({
                        "test_batch": test_batch, "method": method, "repeat": repeat, "seed": acquisition_seed,
                        "nominal_budget": BUDGET_FRACTIONS[budget_index], "selected_fraction": actual_fraction,
                        "n_selected": len(labeled_indices), "n_pool": n_pool, "n_test": len(x_test),
                        "best_epoch": best_epoch, "validation_mae": validation_mae, **metrics,
                    })
                    for sample_index in range(len(y_test)):
                        prediction_rows.append({
                            "cell_id": test_cell_ids[sample_index], "test_batch": test_batch, "method": method,
                            "repeat": repeat, "seed": acquisition_seed, "nominal_budget": BUDGET_FRACTIONS[budget_index],
                            "selected_fraction": actual_fraction, "n_selected": len(labeled_indices),
                            "cycle_life_true": float(y_test[sample_index]),
                            "cycle_life_predicted": float(prediction[sample_index]),
                        })

    metrics_dataframe = pd.DataFrame(metric_rows)
    predictions_dataframe = pd.DataFrame(prediction_rows)
    selections_dataframe = pd.DataFrame(selection_rows)
    metrics_path = TABLE_DIR / "deep_active_learning_metrics.csv"
    predictions_path = PREDICTION_DIR / "deep_active_learning_predictions.csv"
    selections_path = SELECTION_DIR / "selected_cells.csv"
    metrics_dataframe.to_csv(metrics_path, index=False)
    predictions_dataframe.to_csv(predictions_path, index=False)
    selections_dataframe.to_csv(selections_path, index=False)

    summary = metrics_dataframe.groupby(
        ["test_batch", "method", "nominal_budget", "selected_fraction", "n_selected"], as_index=False
    ).agg(
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
        r2_mean=("r2", "mean"), r2_std=("r2", "std"),
        mape_mean=("mape", "mean"), mape_std=("mape", "std"),
        best_epoch_mean=("best_epoch", "mean"), validation_mae_mean=("validation_mae", "mean"),
    )
    summary_path = TABLE_DIR / "deep_active_learning_summary.csv"
    summary.to_csv(summary_path, index=False)

    configuration = {
        "input_file": str(INPUT_FILE), "device": str(DEVICE), "input_shape": list(x.shape),
        "channel_names": channel_names.tolist(), "latent_dimension": 128, "methods": METHODS,
        "budget_fractions": BUDGET_FRACTIONS, "n_repeats": N_REPEATS,
        "validation_fraction": VALIDATION_FRACTION, "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "dropout_rate": DROPOUT_RATE, "mc_passes": MC_PASSES,
        "hybrid_alpha": HYBRID_ALPHA,
        "selection_protocol": "CNN retrained only on currently labeled cells at every acquisition round",
        "initial_pool_protocol": "Target-independent random initial pool shared across all methods within each batch and repeat",
        "random_seed": RANDOM_SEED,
    }
    configuration_path = LOG_DIR / "deep_active_learning_configuration.json"
    configuration_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print("DEEP ACTIVE LEARNING COMPLETE")
    print("=" * 96)
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {summary_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Selections: {selections_path}")
    print(f"Configuration: {configuration_path}")
    print("\nSummary preview:")
    print(summary.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
