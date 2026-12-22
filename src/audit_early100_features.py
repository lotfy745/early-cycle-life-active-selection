from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("data/features/stanford_mit_early100_features.csv")
OUTPUT_DIR = Path("results/Li_Bt_2/tables")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

ID_COLS = [
    "cell_id",
    "source_batch",
    "charge_policy",
    "continuation_cell",
    "is_continued_from_batch2",
]

TARGET = "cycle_life"

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
feature_cols = [
    col for col in numeric_cols
    if col not in {TARGET, "early_window"}
]

rows = []

for col in feature_cols:
    series = df[col].replace([np.inf, -np.inf], np.nan).dropna()

    if len(series) < 4:
        continue

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr

    mask = (df[col] < lower) | (df[col] > upper)

    for idx in df.index[mask]:
        row = {
            "cell_id": df.loc[idx, "cell_id"],
            "source_batch": df.loc[idx, "source_batch"],
            "feature": col,
            "value": df.loc[idx, col],
            "lower_bound": lower,
            "upper_bound": upper,
        }
        rows.append(row)

outliers = pd.DataFrame(rows)

if not outliers.empty:
    outliers = outliers.sort_values(
        ["cell_id", "feature"]
    ).reset_index(drop=True)

outliers.to_csv(
    OUTPUT_DIR / "early100_feature_outliers.csv",
    index=False
)

cell_summary = (
    outliers.groupby(["cell_id", "source_batch"])
    .size()
    .reset_index(name="n_outlier_features")
    .sort_values("n_outlier_features", ascending=False)
)

cell_summary.to_csv(
    OUTPUT_DIR / "early100_outlier_cells_summary.csv",
    index=False
)

feature_summary = (
    outliers.groupby("feature")
    .size()
    .reset_index(name="n_outlier_cells")
    .sort_values("n_outlier_cells", ascending=False)
)

feature_summary.to_csv(
    OUTPUT_DIR / "early100_outlier_features_summary.csv",
    index=False
)

print("=" * 90)
print("EARLY-100 FEATURE AUDIT")
print("=" * 90)
print("Rows:", len(df))
print("Numeric features:", len(feature_cols))
print("Total outlier records:", len(outliers))
print("Cells with at least one outlier:", cell_summary.shape[0])

print("\nTop cells by number of outlier features:")
print(cell_summary.head(20).to_string(index=False))

print("\nTop features by number of outlier cells:")
print(feature_summary.head(30).to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "early100_feature_outliers.csv")
print(OUTPUT_DIR / "early100_outlier_cells_summary.csv")
print(OUTPUT_DIR / "early100_outlier_features_summary.csv")
