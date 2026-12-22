"""Source-cell selection with the one-feature linear model, and two-sided tests for all three models.

Model:     log10(cycle life) = w0 + w1 * x,  x = log10 Var[Q100(V) - Q10(V)]  (column Qdlin_delta_var
           of the descriptor table, i.e. the tenth and hundredth usable records), ordinary least squares.
Protocol:  the one of run_active_learning_baseline.py: same folds, seeds, starting cells, budgets
           (rounded upward), up to three cells per step, 20 repeats. The random draws are the same cells.
Rules:     random
           uncertainty  standard error of a new prediction on the log scale (constant factor omitted)
           diversity    distance in x to the nearest labeled cell
           hybrid       mean of the two scores after rescaling each to 0-1 among the candidates
Tests:     two-sided paired Wilcoxon signed-rank test against random selection, Holm correction over the
           63 comparisons of each model (Extra Trees, 1D-CNN, linear model).

Usage, from the project folder:  python3 src/run_linear_selection.py
Output: results/Li_Bt_2_linear/  (metrics, summary, paired statistics, log)
"""
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "stanford_active_learning_features.csv"
TREES = ROOT / "results" / "Li_Bt_2" / "tables" / "active_learning_baseline_metrics.csv"
CNN = ROOT / "results" / "Li_Bt_2_aligned" / "deep_active_learning" / "tables" / "deep_active_learning_metrics.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "Li_Bt_2_linear"
OUT.mkdir(parents=True, exist_ok=True)

BATCHES = ["batch1", "batch2", "batch3"]
METHODS = ["random", "uncertainty", "diversity", "hybrid"]
BUDGETS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
N_REPEATS, SEED, STEP = 20, 2026, 3


def rescale(score):
    span = score.max() - score.min()
    return (score - score.min()) / span if span > 1e-12 else np.zeros_like(score)


def choose(method, x, labeled, candidates, k, rng):
    if method == "random":
        return candidates[rng.choice(len(candidates), size=k, replace=False)]
    xl, xc = x[labeled], x[candidates]
    uncertainty = np.sqrt(1 + 1 / len(xl) + (xc - xl.mean()) ** 2 / ((xl - xl.mean()) ** 2).sum())
    distance = np.abs(xc[:, None] - xl[None, :]).min(axis=1)
    score = {"uncertainty": rescale(uncertainty), "diversity": rescale(distance),
             "hybrid": 0.5 * rescale(uncertainty) + 0.5 * rescale(distance)}[method]
    return candidates[np.argsort(score)[::-1][:k]]


def run_linear(table):
    rows = []
    for batch_index, batch in enumerate(BATCHES):
        source = table[table.source_batch != batch].reset_index(drop=True)
        test = table[table.source_batch == batch]
        x, y = np.log10(source.Qdlin_delta_var.to_numpy()), np.log10(source.cycle_life.to_numpy(float))
        x_test, life = np.log10(test.Qdlin_delta_var.to_numpy()), test.cycle_life.to_numpy(float)
        n = len(source)
        start = max(8, int(np.ceil(0.10 * n)))
        sizes = [min(n, max(start, int(np.ceil(b * n)))) for b in BUDGETS]
        for method_index, method in enumerate(METHODS):
            for repeat in range(N_REPEATS):
                seed = SEED + repeat * 100 + batch_index * 10000
                labeled = np.sort(np.random.default_rng(seed).choice(n, size=start, replace=False))
                candidates = np.setdiff1d(np.arange(n), labeled)
                rng = np.random.default_rng(seed + method_index * 100000 + 7919)
                for budget, size in zip(BUDGETS, sizes):
                    while len(labeled) < size:
                        new = choose(method, x, labeled, candidates, min(STEP, size - len(labeled)), rng)
                        labeled = np.sort(np.concatenate([labeled, new]))
                        candidates = np.setdiff1d(candidates, new)
                    slope, intercept = np.polyfit(x[labeled], y[labeled], 1)
                    error = 10 ** (intercept + slope * x_test) - life
                    rows.append({
                        "test_batch": batch, "method": method, "repeat": repeat, "budget": budget, "n_selected": size,
                        "mae": np.abs(error).mean(), "rmse": np.sqrt((error ** 2).mean()),
                        "r2": 1 - (error ** 2).sum() / ((life - life.mean()) ** 2).sum(),
                        "mape": 100 * np.abs(error / life).mean(),
                    })
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, dtype=float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def compare(model, data):
    wide = data.pivot_table(index=["test_batch", "budget", "repeat"], columns="method", values="mae")
    rows = []
    for (batch, budget), g in wide.groupby(level=[0, 1]):
        for method in METHODS[1:]:
            d = g["random"] - g[method]
            rows.append({
                "model": model, "test_batch": batch, "budget": budget, "method": method,
                "random_mae": g["random"].mean(), "random_sd": g["random"].std(), "mae": g[method].mean(),
                "sd": g[method].std(), "gain_cycles": d.mean(), "gain_percent": 100 * d.mean() / g["random"].mean(),
                "p": 1.0 if np.allclose(d, 0) else wilcoxon(d, alternative="two-sided").pvalue,
            })
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p)
    return result


def main():
    linear = run_linear(pd.read_csv(FEATURES))
    trees = pd.read_csv(TREES)
    order = {b: sorted(g.n_selected.unique()) for b, g in trees.groupby("test_batch")}
    trees["budget"] = [BUDGETS[order[b].index(n)] for b, n in zip(trees.test_batch, trees.n_selected)]
    cnn = pd.read_csv(CNN)
    cnn["method"], cnn["budget"] = cnn.method.str.replace("latent_", ""), cnn.nominal_budget
    stats = pd.concat([compare("extra_trees", trees), compare("cnn", cnn), compare("linear", linear)], ignore_index=True)

    linear.to_csv(OUT / "linear_selection_metrics.csv", index=False)
    summary = linear.groupby(["test_batch", "budget", "n_selected", "method"])[["mae", "rmse", "r2", "mape"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT / "linear_selection_summary.csv", index=False)
    stats.to_csv(OUT / "paired_statistics_two_sided.csv", index=False)

    lines = [f"Python {platform.python_version()} | NumPy {np.__version__} | pandas {pd.__version__} | SciPy {scipy.__version__}", ""]
    full = linear[(linear.budget == 1.0) & (linear.method == "random") & (linear.repeat == 0)]
    lines += ["Linear model, all source cells:", full[["test_batch", "mae", "rmse", "r2", "mape"]].round(3).to_string(index=False), ""]
    lines += ["Linear model, mean MAE:", linear.groupby(["test_batch", "budget", "method"]).mae.mean().unstack()[METHODS].round(1).to_string(), ""]
    for model, g in stats.groupby("model", sort=False):
        s = g[g.p_holm < 0.05]
        lines.append(f"{model}: {len(g)} two-sided tests, {(s.gain_cycles > 0).sum()} significant gains, "
                     f"{(s.gain_cycles < 0).sum()} significant losses")
    text = "\n".join(lines)
    (OUT / "log.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
