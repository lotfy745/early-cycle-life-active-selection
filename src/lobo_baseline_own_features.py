"""One-feature linear baseline fitted to the project's own descriptor table.

log10(cycle life) = w0 + w1 * log10 Var[Q100(V) - Q10(V)], ordinary least squares,
leave-one-batch-out, all source cells labeled. The variance is the column
Qdlin_delta_var of data/processed/stanford_active_learning_features.csv, so the model
sees the same two records as Extra Trees and the 1D-CNN.

Usage, from the project folder:  python3 src/lobo_baseline_own_features.py
Needs NumPy only. There is no random step.
"""
import csv
import sys
from pathlib import Path

import numpy as np

table = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "stanford_active_learning_features.csv")

with open(table, newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
batch = np.array([r["source_batch"] for r in rows])
life = np.array([float(r["cycle_life"]) for r in rows])
x = np.log10([float(r["Qdlin_delta_var"]) for r in rows])

print(f"{len(rows)} cells")
for held_out in ("batch1", "batch2", "batch3"):
    source, test = batch != held_out, batch == held_out
    design = np.column_stack([np.ones(source.sum()), x[source]])
    w0, w1 = np.linalg.lstsq(design, np.log10(life[source]), rcond=None)[0]
    error = 10 ** (w0 + w1 * x[test]) - life[test]
    r2 = 1 - (error ** 2).sum() / ((life[test] - life[test].mean()) ** 2).sum()
    print(f"held-out {held_out}: {source.sum()} source cells, {test.sum()} test cells | "
          f"MAE {np.abs(error).mean():.1f}  RMSE {np.sqrt((error ** 2).mean()):.1f}  R2 {r2:.3f}")
