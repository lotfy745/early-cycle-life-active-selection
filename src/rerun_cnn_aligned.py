"""
Rerun of the 1D-CNN experiments with inputs aligned to the engineered features.

What changes:  only the CNN input. The curves of the 10th and the 100th USABLE record of each
               cell are used, i.e. exactly the records behind the engineered descriptors.
               (The original input used stored keys 10 and 100 for every cell.)
What does not: network, training, seeds, selection rules and statistics. This file calls the
               original scripts in src/ and only redirects their input and output paths.
Nothing that already exists is overwritten. New files:
    data/processed/stanford_mit_1dcnn_curves_aligned.npz
    results/Li_Bt_2_aligned/...

Usage (from the project folder):
    python src/rerun_cnn_aligned.py check      # packages, GPU, and 3 old runs repeated (about 1 min)
    python src/rerun_cnn_aligned.py build      # new input, verified against the feature table
    python src/rerun_cnn_aligned.py full       # full-source CNN, 60 runs
    python src/rerun_cnn_aligned.py active     # active learning; finished batches are skipped on restart
    python src/rerun_cnn_aligned.py analyze    # tables and figures
    python src/rerun_cnn_aligned.py all        # build + full + active + analyze
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import gc
import importlib
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

PROCESSED = ROOT / "data" / "processed"
PICKLES = ROOT / "data" / "interim" / "stanford_mit"
FEATURES = PROCESSED / "stanford_active_learning_features.csv"
OLD_INPUT = PROCESSED / "stanford_mit_1dcnn_curves.npz"
NEW_INPUT = PROCESSED / "stanford_mit_1dcnn_curves_aligned.npz"
NEW_MANIFEST = PROCESSED / "stanford_mit_1dcnn_manifest_aligned.csv"
OLD_RESULTS = ROOT / "results" / "Li_Bt_2"
NEW_RESULTS = ROOT / "results" / "Li_Bt_2_aligned"
LOGS = NEW_RESULTS / "logs"

POSITIONS = (10, 100)  # usable records, counted from 1
SIGNALS = ("Qdlin", "Tdlin", "dQdV")
LENGTH = 1000
BATCHES = ("batch1", "batch2", "batch3")
TOLERANCE = 1.0e-4


class Tee:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")
        self.screen = sys.__stdout__

    def write(self, text: str) -> int:
        self.screen.write(text)
        self.file.write(text)
        self.flush()
        return len(text)

    def flush(self) -> None:
        self.screen.flush()
        self.file.flush()


def redirect(module, **paths) -> None:
    for name, value in paths.items():
        if not hasattr(module, name):
            raise AttributeError(f"{module.__name__} has no {name}; the original script changed.")
        if name.endswith("_DIR"):
            value.mkdir(parents=True, exist_ok=True)
        setattr(module, name, value)


# ---------------------------------------------------------------- check
def step_check() -> None:
    import scipy
    import sklearn
    import torch

    print("Python", platform.python_version(), "| NumPy", np.__version__, "| pandas", pd.__version__,
          "| SciPy", scipy.__version__, "| scikit-learn", sklearn.__version__, "| PyTorch", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT AVAILABLE (runs would be very slow)")
    for path in (FEATURES, OLD_INPUT, *[PICKLES / f"{b}.pkl" for b in BATCHES],
                 OLD_RESULTS / "tables" / "active_learning_baseline_metrics.csv"):
        print("found  " if path.exists() else "MISSING", path.relative_to(ROOT))

    old_metrics = OLD_RESULTS / "deep_learning" / "cnn_1d" / "tables" / "cnn1d_baseline_metrics.csv"
    if not (OLD_INPUT.exists() and old_metrics.exists()):
        return
    cnn = importlib.import_module("run_1dcnn_baseline")
    data = cnn.load_dataset()
    stored = pd.read_csv(old_metrics).query("test_batch == 'batch1'").set_index("repeat")
    train = data["source_batches"] != "batch1"
    print("\nRepeating three of the old runs with the OLD input (held-out batch 1):")
    worst = 0.0
    for repeat in range(3):
        seed = cnn.RANDOM_SEED + repeat * 100
        cnn.set_seed(seed)
        epoch, _ = cnn.determine_best_epoch(data["X"][train], data["y"][train], seed)
        fitted = cnn.fit_full_training_model(data["X"][train], data["y"][train], epoch, seed)
        mae = cnn.calculate_metrics(data["y"][~train], cnn.predict_original_scale(*fitted, data["X"][~train]))["mae"]
        worst = max(worst, abs(mae - stored.loc[repeat, "mae"]))
        print(f"  repeat {repeat}: MAE now {mae:8.2f} | stored {stored.loc[repeat, 'mae']:8.2f} "
              f"| best epoch now {epoch:3d} | stored {int(stored.loc[repeat, 'best_epoch']):3d}")
    print(f"Largest difference: {worst:.3f} cycles.",
          "The old runs are reproduced." if worst < 0.5 else
          "Not identical to the stored runs. Single CNN runs vary strongly, so this needs a look before the long run.")


# ---------------------------------------------------------------- build
def read_signal(cycle, name: str):
    if not isinstance(cycle, dict) or name not in cycle:
        return None
    values = np.asarray(cycle[name], dtype=np.float64).reshape(-1)
    return values if values.size == LENGTH and np.isfinite(values).all() else None


def usable_records(cycles: dict, needed: int) -> list[str]:
    """Stored keys of the first `needed` records that hold all three curves."""
    keys = []
    for key in sorted(cycles, key=lambda k: int(k)):
        if all(read_signal(cycles[key], name) is not None for name in SIGNALS):
            keys.append(key)
            if len(keys) == needed:
                break
    return keys


def step_build() -> None:
    if NEW_INPUT.exists():
        print("Already built, nothing to do:", NEW_INPUT.relative_to(ROOT))
        return
    table = pd.read_csv(FEATURES)
    table["cell_id"] = table["cell_id"].astype(str)
    curves: dict[str, np.ndarray] = {}
    used: dict[str, tuple[str, str, str]] = {}

    for batch in BATCHES:
        with open(PICKLES / f"{batch}.pkl", "rb") as handle:
            cells = pickle.load(handle)
        wanted = [c for c in table.loc[table["source_batch"] == batch, "cell_id"] if c in cells]
        print(f"{batch}: {len(cells)} records loaded, {len(wanted)} cells needed")
        for cell_id in wanted:
            cycles = cells[cell_id]["cycles"]
            keys = usable_records(cycles, POSITIONS[1])
            if len(keys) < POSITIONS[1]:
                raise ValueError(f"{cell_id}: only {len(keys)} usable records")
            first, second = keys[POSITIONS[0] - 1], keys[POSITIONS[1] - 1]
            channels = []
            for name in SIGNALS:
                early, late = read_signal(cycles[first], name), read_signal(cycles[second], name)
                channels += [early, late, late - early]
            curves[cell_id] = np.stack(channels)
            used[cell_id] = (keys[0], first, second)
        del cells
        gc.collect()

    missing = [c for c in table["cell_id"] if c not in curves]
    if missing:
        raise ValueError(f"Cells not found in the pickle files: {missing}")

    cell_ids = table["cell_id"].to_numpy(dtype=str)
    batches = table["source_batch"].to_numpy(dtype=str)
    x = np.stack([curves[c] for c in cell_ids])
    keys = pd.DataFrame([used[c] for c in cell_ids], columns=["first_usable_key", "key_position_10", "key_position_100"])
    print("\nStored keys used (number of cells):")
    print(pd.concat([pd.Series(batches, name="batch"), keys], axis=1).value_counts().sort_index().to_string())

    # The variances of the three difference curves must equal those in the feature table.
    print("\nComparison with the feature table (largest relative difference over 124 cells):")
    for channel, column in ((2, "Qdlin_delta_var"), (5, "Tdlin_delta_var"), (8, "dQdV_delta_var")):
        reference = table[column].to_numpy(float)
        error = np.abs(x[:, channel].var(axis=1, ddof=1) - reference) / np.abs(reference)
        print(f"  {column:16s} {error.max():.2e}")
        if error.max() > TOLERANCE:
            bad = cell_ids[error > TOLERANCE]
            raise ValueError(f"{column} does not match the feature table for {len(bad)} cells, e.g. {list(bad[:5])}. "
                             "Nothing was saved.")
    print("  All cells match: the CNN and the descriptors now use the same records.")

    old = np.load(OLD_INPUT, allow_pickle=False)
    if not np.array_equal(old["cell_ids"].astype(str), cell_ids):
        raise ValueError("Cell order differs from the old input.")
    changed = np.abs(old["X"] - x.astype(np.float32)).max(axis=(1, 2)) > 1.0e-4
    print("\nCells whose input changed:", {b: int(changed[batches == b].sum()) for b in BATCHES})

    np.savez_compressed(NEW_INPUT, X=x.astype(np.float32), y=table["cycle_life"].to_numpy(np.float32),
                        cell_ids=cell_ids, source_batches=batches, channel_names=old["channel_names"],
                        reference_positions=np.asarray(POSITIONS, dtype=np.int32))
    pd.concat([table[["cell_id", "source_batch", "cycle_life"]], keys], axis=1).to_csv(NEW_MANIFEST, index=False)
    print("Saved:", NEW_INPUT.relative_to(ROOT), x.shape)


def require_new_input() -> None:
    if not NEW_INPUT.exists():
        raise SystemExit("Run the build step first: python src/rerun_cnn_aligned.py build")


# ---------------------------------------------------------------- full-source CNN
def step_full() -> None:
    require_new_input()
    root = NEW_RESULTS / "deep_learning" / "cnn_1d"
    if (root / "tables" / "cnn1d_baseline_summary.csv").exists():
        print("Already finished, nothing to do:", root.relative_to(ROOT))
        return
    cnn = importlib.import_module("run_1dcnn_baseline")
    redirect(cnn, INPUT_FILE=NEW_INPUT, RESULTS_ROOT=root, TABLE_DIR=root / "tables",
             PREDICTION_DIR=root / "predictions", MODEL_DIR=root / "models", LOG_DIR=root / "logs")
    cnn.main()


# ---------------------------------------------------------------- active learning
def step_active() -> None:
    require_new_input()
    root = NEW_RESULTS / "deep_active_learning"
    files = {"tables": "deep_active_learning_metrics.csv", "predictions": "deep_active_learning_predictions.csv",
             "selections": "selected_cells.csv"}
    deep = importlib.import_module("run_deep_active_cell_selection")
    base_seed, original = deep.RANDOM_SEED, list(deep.TEST_BATCHES)

    for index, batch in enumerate(original):
        part = root / "parts" / batch
        if (part / "DONE").exists():
            print(batch, "already finished, skipped")
            continue
        redirect(deep, INPUT_FILE=NEW_INPUT, RESULTS_ROOT=part, TABLE_DIR=part / "tables",
                 PREDICTION_DIR=part / "predictions", SELECTION_DIR=part / "selections",
                 MODEL_DIR=part / "models", LOG_DIR=part / "logs")
        # One batch per call. The seed offset keeps the seeds of the original three-batch run.
        deep.TEST_BATCHES = [batch]
        deep.RANDOM_SEED = base_seed + index * 10000
        start = time.time()
        deep.main()
        (part / "DONE").write_text(f"{time.time() - start:.0f} s\n", encoding="utf-8")

    for folder, name in files.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        pd.concat([pd.read_csv(root / "parts" / b / folder / name, float_precision="round_trip") for b in original],
                  ignore_index=True).to_csv(root / folder / name, index=False)
    print("All three batches finished:", (root / "tables" / files["tables"]).relative_to(ROOT))


# ---------------------------------------------------------------- tables and figures
def step_analyze() -> None:
    metrics = NEW_RESULTS / "deep_active_learning" / "tables" / "deep_active_learning_metrics.csv"
    if not metrics.exists():
        raise SystemExit("Run the active step first.")
    analysis = importlib.import_module("analyze_deep_active_learning_results")
    root = NEW_RESULTS / "deep_active_learning" / "analysis"
    redirect(analysis, INPUT_FILE=metrics, OUTPUT_ROOT=root, TABLE_DIR=root / "tables",
             FIGURE_DIR=root / "figures", LOG_DIR=root / "logs")
    analysis.main()
    comparison = importlib.import_module("compare_feature_and_deep_active_learning")
    root = NEW_RESULTS / "integrated_comparison"
    redirect(comparison, DEEP_METRICS=metrics, OUTPUT_ROOT=root, TABLE_DIR=root / "tables",
             FIGURE_DIR=root / "figures", LOG_DIR=root / "logs")
    comparison.main()

    old = pd.read_csv(OLD_RESULTS / "deep_active_learning" / "tables" / "deep_active_learning_metrics.csv")
    new = pd.read_csv(metrics)
    mean = lambda d: d.groupby(["test_batch", "nominal_budget", "method"])["mae"].mean()
    both = pd.DataFrame({"old_input": mean(old), "aligned_input": mean(new)}).round(2).reset_index()
    both.to_csv(NEW_RESULTS / "old_vs_aligned_mae.csv", index=False)
    print("\nMean MAE with the old and the aligned input:")
    print(both.to_string(index=False))


STEPS = {"check": step_check, "build": step_build, "full": step_full, "active": step_active, "analyze": step_analyze}


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    names = ["build", "full", "active", "analyze"] if choice == "all" else [choice]
    if any(name not in STEPS for name in names):
        raise SystemExit(__doc__)
    for name in names:
        sys.stdout = Tee(LOGS / f"{name}.txt")
        print(f"\n===== {name} | {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        start = time.time()
        try:
            STEPS[name]()
        except BaseException as error:
            print(f"STOPPED in step '{name}': {type(error).__name__}: {error}")
            raise
        print(f"===== {name} finished in {(time.time() - start) / 60:.1f} min =====")
        sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
