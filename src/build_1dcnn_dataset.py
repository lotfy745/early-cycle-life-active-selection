from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_PICKLE_DIR = (
    ROOT
    / "data"
    / "interim"
    / "stanford_mit"
)

CLEAN_FEATURE_FILE = (
    ROOT
    / "data"
    / "processed"
    / "stanford_active_learning_features.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_NPZ = (
    OUTPUT_DIR
    / "stanford_mit_1dcnn_curves.npz"
)

OUTPUT_MANIFEST = (
    OUTPUT_DIR
    / "stanford_mit_1dcnn_manifest.csv"
)

OUTPUT_CONFIG = (
    OUTPUT_DIR
    / "stanford_mit_1dcnn_configuration.json"
)


REFERENCE_CYCLE_1 = 10
REFERENCE_CYCLE_2 = 100

EXPECTED_LENGTH = 1000

BASE_SIGNALS = [
    "Qdlin",
    "Tdlin",
    "dQdV",
]

CHANNEL_NAMES = [
    "Qdlin_cycle10",
    "Qdlin_cycle100",
    "delta_Qdlin_100_minus_10",
    "Tdlin_cycle10",
    "Tdlin_cycle100",
    "delta_Tdlin_100_minus_10",
    "dQdV_cycle10",
    "dQdV_cycle100",
    "delta_dQdV_100_minus_10",
]


def load_raw_cells() -> dict[str, dict]:
    combined: dict[str, dict] = {}

    for path in sorted(
        RAW_PICKLE_DIR.glob("batch*.pkl")
    ):
        with open(path, "rb") as file:
            batch_data = pickle.load(file)

        if not isinstance(batch_data, dict):
            raise TypeError(
                f"Expected dictionary in {path}, "
                f"received {type(batch_data)}"
            )

        overlap = set(combined).intersection(
            batch_data
        )

        if overlap:
            raise ValueError(
                f"Duplicated cell IDs detected: "
                f"{sorted(overlap)[:5]}"
            )

        combined.update(batch_data)

        print(
            f"Loaded {len(batch_data):3d} cells "
            f"from {path.name}"
        )

    return combined


def get_valid_signal(
    cell_id: str,
    cell: dict,
    cycle_index: int,
    signal_name: str,
) -> np.ndarray:
    cycles = cell.get("cycles")

    if not isinstance(cycles, dict):
        raise ValueError(
            f"{cell_id}: cycles container is invalid."
        )

    cycle_key = str(cycle_index)

    if cycle_key not in cycles:
        raise KeyError(
            f"{cell_id}: cycle key {cycle_key} "
            f"was not found."
        )

    cycle = cycles[cycle_key]

    if not isinstance(cycle, dict):
        raise ValueError(
            f"{cell_id}: cycle {cycle_key} "
            f"is not a dictionary."
        )

    if signal_name not in cycle:
        raise KeyError(
            f"{cell_id}: signal {signal_name} "
            f"was not found at cycle {cycle_key}."
        )

    signal = np.asarray(
        cycle[signal_name],
        dtype=np.float64,
    ).reshape(-1)

    if signal.size != EXPECTED_LENGTH:
        raise ValueError(
            f"{cell_id}: {signal_name} at cycle "
            f"{cycle_key} has length {signal.size}; "
            f"expected {EXPECTED_LENGTH}."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            f"{cell_id}: {signal_name} at cycle "
            f"{cycle_key} contains non-finite values."
        )

    return signal


def infer_batch_from_cell_id(
    cell_id: str,
) -> str:
    if cell_id.startswith("b1"):
        return "batch1"

    if cell_id.startswith("b2"):
        return "batch2"

    if cell_id.startswith("b3"):
        return "batch3"

    raise ValueError(
        f"Cannot infer batch from cell ID: {cell_id}"
    )


def main() -> None:
    print("=" * 88)
    print("BUILDING 1D-CNN CURVE DATASET")
    print("=" * 88)

    if not CLEAN_FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Clean feature file not found: "
            f"{CLEAN_FEATURE_FILE}"
        )

    clean_dataframe = pd.read_csv(
        CLEAN_FEATURE_FILE
    )

    required_columns = {
        "cell_id",
        "cycle_life",
    }

    missing_columns = (
        required_columns
        - set(clean_dataframe.columns)
    )

    if missing_columns:
        raise KeyError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    clean_dataframe["cell_id"] = (
        clean_dataframe["cell_id"]
        .astype(str)
    )

    if clean_dataframe["cell_id"].duplicated().any():
        duplicated = (
            clean_dataframe.loc[
                clean_dataframe["cell_id"].duplicated(
                    keep=False
                ),
                "cell_id",
            ]
            .tolist()
        )

        raise ValueError(
            f"Duplicate cleaned cell IDs: "
            f"{duplicated[:10]}"
        )

    raw_cells = load_raw_cells()

    feature_tensors: list[np.ndarray] = []
    target_values: list[float] = []
    cell_ids: list[str] = []
    source_batches: list[str] = []
    manifest_rows: list[dict] = []
    rejected_rows: list[dict] = []

    for _, row in clean_dataframe.iterrows():
        cell_id = str(row["cell_id"])

        if cell_id not in raw_cells:
            rejected_rows.append(
                {
                    "cell_id": cell_id,
                    "reason": (
                        "Cell ID not found in raw pickle files"
                    ),
                }
            )
            continue

        cell = raw_cells[cell_id]

        try:
            channels: list[np.ndarray] = []

            for signal_name in BASE_SIGNALS:
                signal_10 = get_valid_signal(
                    cell_id=cell_id,
                    cell=cell,
                    cycle_index=REFERENCE_CYCLE_1,
                    signal_name=signal_name,
                )

                signal_100 = get_valid_signal(
                    cell_id=cell_id,
                    cell=cell,
                    cycle_index=REFERENCE_CYCLE_2,
                    signal_name=signal_name,
                )

                signal_difference = (
                    signal_100
                    - signal_10
                )

                channels.extend(
                    [
                        signal_10,
                        signal_100,
                        signal_difference,
                    ]
                )

            cell_tensor = np.stack(
                channels,
                axis=0,
            ).astype(np.float32)

            if cell_tensor.shape != (
                len(CHANNEL_NAMES),
                EXPECTED_LENGTH,
            ):
                raise ValueError(
                    f"Unexpected tensor shape: "
                    f"{cell_tensor.shape}"
                )

            if "source_batch" in clean_dataframe.columns:
                source_batch = str(
                    row["source_batch"]
                )
            else:
                source_batch = (
                    infer_batch_from_cell_id(
                        cell_id
                    )
                )

            feature_tensors.append(
                cell_tensor
            )

            target_values.append(
                float(row["cycle_life"])
            )

            cell_ids.append(cell_id)
            source_batches.append(source_batch)

            manifest_rows.append(
                {
                    "cell_id": cell_id,
                    "source_batch": source_batch,
                    "cycle_life": float(
                        row["cycle_life"]
                    ),
                    "cycle_index_1": (
                        REFERENCE_CYCLE_1
                    ),
                    "cycle_index_2": (
                        REFERENCE_CYCLE_2
                    ),
                    "n_channels": len(
                        CHANNEL_NAMES
                    ),
                    "curve_length": (
                        EXPECTED_LENGTH
                    ),
                    "status": "included",
                }
            )

        except Exception as error:
            rejected_rows.append(
                {
                    "cell_id": cell_id,
                    "reason": str(error),
                }
            )

    if not feature_tensors:
        raise RuntimeError(
            "No valid cells were produced."
        )

    X = np.stack(
        feature_tensors,
        axis=0,
    ).astype(np.float32)

    y = np.asarray(
        target_values,
        dtype=np.float32,
    )

    cell_ids_array = np.asarray(
        cell_ids,
        dtype=str,
    )

    source_batches_array = np.asarray(
        source_batches,
        dtype=str,
    )

    channel_names_array = np.asarray(
        CHANNEL_NAMES,
        dtype=str,
    )

    np.savez_compressed(
        OUTPUT_NPZ,
        X=X,
        y=y,
        cell_ids=cell_ids_array,
        source_batches=source_batches_array,
        channel_names=channel_names_array,
        reference_cycles=np.asarray(
            [
                REFERENCE_CYCLE_1,
                REFERENCE_CYCLE_2,
            ],
            dtype=np.int32,
        ),
    )

    manifest_dataframe = pd.DataFrame(
        manifest_rows
    )

    manifest_dataframe.to_csv(
        OUTPUT_MANIFEST,
        index=False,
    )

    rejected_path = (
        OUTPUT_DIR
        / "stanford_mit_1dcnn_rejected_cells.csv"
    )

    pd.DataFrame(
        rejected_rows,
        columns=[
            "cell_id",
            "reason",
        ],
    ).to_csv(
        rejected_path,
        index=False,
    )

    configuration = {
        "clean_feature_file": str(
            CLEAN_FEATURE_FILE
        ),
        "raw_pickle_directory": str(
            RAW_PICKLE_DIR
        ),
        "output_npz": str(OUTPUT_NPZ),
        "reference_cycle_1": (
            REFERENCE_CYCLE_1
        ),
        "reference_cycle_2": (
            REFERENCE_CYCLE_2
        ),
        "expected_curve_length": (
            EXPECTED_LENGTH
        ),
        "base_signals": BASE_SIGNALS,
        "channel_names": CHANNEL_NAMES,
        "n_clean_cells_requested": int(
            len(clean_dataframe)
        ),
        "n_cells_included": int(
            len(cell_ids)
        ),
        "n_cells_rejected": int(
            len(rejected_rows)
        ),
        "tensor_shape": list(X.shape),
    }

    OUTPUT_CONFIG.write_text(
        json.dumps(
            configuration,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("DATASET BUILD COMPLETE")
    print("=" * 88)

    print(
        f"Requested cleaned cells: "
        f"{len(clean_dataframe)}"
    )

    print(
        f"Included cells: "
        f"{len(cell_ids)}"
    )

    print(
        f"Rejected cells: "
        f"{len(rejected_rows)}"
    )

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    print(
        "Batch counts:"
    )

    print(
        pd.Series(
            source_batches_array
        )
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        f"\nDataset: {OUTPUT_NPZ}"
    )

    print(
        f"Manifest: {OUTPUT_MANIFEST}"
    )

    print(
        f"Rejected cells: {rejected_path}"
    )

    print(
        f"Configuration: {OUTPUT_CONFIG}"
    )

    if rejected_rows:
        print(
            "\nRejected-cell preview:"
        )

        print(
            pd.DataFrame(
                rejected_rows
            )
            .head(20)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
