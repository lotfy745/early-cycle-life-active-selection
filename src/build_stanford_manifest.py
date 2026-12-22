from __future__ import annotations

import gc
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path("/mnt/e/Li_Ion_Battary_3/active_cell_battery_project")
INTERIM_DIR = ROOT / "data/interim/stanford_mit"
OUTPUT_DIR = ROOT / "data/processed/Li_Bt_2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARLY_START = 1
EARLY_END = 100

BATCH_FILES = {
    "batch1": INTERIM_DIR / "batch1.pkl",
    "batch2": INTERIM_DIR / "batch2.pkl",
    "batch3": INTERIM_DIR / "batch3.pkl",
}


def scalar_value(value: Any) -> Any:
    """Convert nested scalar-like objects into a simple Python value."""
    if value is None:
        return np.nan

    try:
        array = np.asarray(value)

        if array.size == 0:
            return np.nan

        if array.size == 1:
            item = array.reshape(-1)[0]

            if isinstance(item, np.generic):
                item = item.item()

            return item

    except Exception:
        pass

    return value


def safe_float(value: Any) -> float:
    """Convert a scalar-like object to float when possible."""
    value = scalar_value(value)

    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def summarize_summary_fields(summary: Any) -> dict[str, Any]:
    """Return lightweight information about the summary dictionary."""
    result = {
        "summary_present": False,
        "summary_fields": "",
        "summary_min_length": np.nan,
        "summary_max_length": np.nan,
    }

    if not isinstance(summary, dict):
        return result

    result["summary_present"] = True
    fields = sorted(summary.keys())
    result["summary_fields"] = "|".join(fields)

    lengths = []

    for value in summary.values():
        try:
            lengths.append(len(value))
        except TypeError:
            continue

    if lengths:
        result["summary_min_length"] = min(lengths)
        result["summary_max_length"] = max(lengths)

    return result


def inspect_cycles(cycles: Any) -> dict[str, Any]:
    """Inspect cycle availability without retaining large arrays."""
    result = {
        "cycles_present": False,
        "n_stored_cycles": 0,
        "min_cycle_index": np.nan,
        "max_cycle_index": np.nan,
        "early_window_complete": False,
        "missing_early_cycles": "",
        "first_cycle_fields": "",
    }

    if not isinstance(cycles, dict) or not cycles:
        return result

    result["cycles_present"] = True
    result["n_stored_cycles"] = len(cycles)

    numeric_indices = []

    for key in cycles.keys():
        try:
            numeric_indices.append(int(key))
            continue
        except (TypeError, ValueError):
            pass

        text = str(key)
        digits = "".join(character for character in text if character.isdigit())

        if digits:
            numeric_indices.append(int(digits))

    if numeric_indices:
        numeric_indices = sorted(set(numeric_indices))
        result["min_cycle_index"] = min(numeric_indices)
        result["max_cycle_index"] = max(numeric_indices)

        expected = set(range(EARLY_START, EARLY_END + 1))
        available = set(numeric_indices)
        missing = sorted(expected - available)

        result["early_window_complete"] = len(missing) == 0
        result["missing_early_cycles"] = ",".join(map(str, missing))

    first_key = next(iter(cycles))
    first_cycle = cycles[first_key]

    if isinstance(first_cycle, dict):
        result["first_cycle_fields"] = "|".join(sorted(first_cycle.keys()))

    return result


def main() -> None:
    rows: list[dict[str, Any]] = []

    for batch_name, batch_path in BATCH_FILES.items():
        print("=" * 90)
        print(f"Loading {batch_name}: {batch_path}")

        if not batch_path.exists():
            print(f"ERROR: file not found: {batch_path}")
            continue

        with batch_path.open("rb") as file:
            batch_data = pickle.load(file)

        print(f"Loaded {len(batch_data)} cells")

        for cell_id, cell in batch_data.items():
            if not isinstance(cell, dict):
                rows.append(
                    {
                        "cell_id": cell_id,
                        "batch": batch_name,
                        "valid_cell_dictionary": False,
                    }
                )
                continue

            cycle_life = safe_float(cell.get("cycle_life"))
            charge_policy = scalar_value(cell.get("charge_policy"))

            summary_info = summarize_summary_fields(cell.get("summary"))
            cycle_info = inspect_cycles(cell.get("cycles"))

            row = {
                "cell_id": cell_id,
                "batch": batch_name,
                "valid_cell_dictionary": True,
                "cycle_life": cycle_life,
                "charge_policy": str(charge_policy),
                **summary_info,
                **cycle_info,
            }

            row["cycle_life_valid"] = (
                np.isfinite(cycle_life) and cycle_life > 0
            )

            max_cycle = row["max_cycle_index"]

            row["cycle_count_consistent"] = (
                np.isfinite(cycle_life)
                and np.isfinite(max_cycle)
                and max_cycle >= min(cycle_life - 5, EARLY_END)
            )

            row["initial_qc_pass"] = bool(
                row["cycle_life_valid"]
                and row["cycles_present"]
                and row["early_window_complete"]
            )

            rows.append(row)

        del batch_data
        gc.collect()

    manifest = pd.DataFrame(rows)
    manifest = manifest.sort_values(["batch", "cell_id"]).reset_index(drop=True)

    csv_path = OUTPUT_DIR / "stanford_cell_manifest.csv"
    parquet_path = OUTPUT_DIR / "stanford_cell_manifest.parquet"

    manifest.to_csv(csv_path, index=False)
    manifest.to_parquet(parquet_path, index=False)

    print("\n" + "=" * 90)
    print("STANFORD–MIT MANIFEST SUMMARY")
    print("=" * 90)
    print(f"Total converted cells: {len(manifest)}")

    if not manifest.empty:
        print("\nCells per batch:")
        print(manifest.groupby("batch")["cell_id"].count())

        print("\nInitial QC result:")
        print(manifest["initial_qc_pass"].value_counts(dropna=False))

        print("\nEarly-window availability:")
        print(manifest["early_window_complete"].value_counts(dropna=False))

        valid_life = manifest.loc[
            manifest["cycle_life_valid"], "cycle_life"
        ]

        if not valid_life.empty:
            print("\nCycle-life statistics:")
            print(valid_life.describe())

        failed = manifest.loc[
            ~manifest["initial_qc_pass"],
            [
                "cell_id",
                "batch",
                "cycle_life",
                "n_stored_cycles",
                "min_cycle_index",
                "max_cycle_index",
                "missing_early_cycles",
            ],
        ]

        if not failed.empty:
            print("\nCells failing initial QC:")
            print(failed.to_string(index=False))

    print(f"\nSaved CSV:     {csv_path}")
    print(f"Saved Parquet: {parquet_path}")


if __name__ == "__main__":
    main()
