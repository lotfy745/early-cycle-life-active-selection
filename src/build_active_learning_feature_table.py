from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("data/features/stanford_mit_early100_features.csv")
OUTPUT = Path(
    "data/processed/Li_Bt_2/"
    "stanford_active_learning_features.csv"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

identifier_cols = [
    "cell_id",
    "source_batch",
    "charge_policy",
    "continuation_cell",
    "is_continued_from_batch2",
]

target_col = "cycle_life"

drop_cols = [
    "early_window",
    "early_first_cycle_key",
    "early_tenth_cycle_key",
    "early_last_cycle_key",
]

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

feature_cols = [
    col for col in numeric_cols
    if col not in {target_col, *drop_cols}
]

result = df[
    identifier_cols + [target_col] + feature_cols
].copy()

result = result.replace([np.inf, -np.inf], np.nan)

missing_counts = result[feature_cols].isna().sum()
bad_missing = missing_counts[missing_counts > 0]

if not bad_missing.empty:
    print("Features containing missing values:")
    print(bad_missing.to_string())

constant_features = [
    col for col in feature_cols
    if result[col].nunique(dropna=False) <= 1
]

if constant_features:
    print("\nDropping constant features:")
    print(constant_features)
    result = result.drop(columns=constant_features)

result.to_csv(OUTPUT, index=False)

print("=" * 90)
print("ACTIVE-LEARNING FEATURE TABLE")
print("=" * 90)
print("Rows:", len(result))
print("Columns:", len(result.columns))
print("Feature columns:", len(result.columns) - len(identifier_cols) - 1)
print("Saved:", OUTPUT)
