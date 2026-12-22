"""Draws Figs. 3-6, S3, S4, S5, S8 and S9 from the stored result tables, at their printed size.

Usage, from the project folder:  python3 src/plot_paper_figures.py
Input:  results/Li_Bt_2/tables/active_learning_baseline_metrics.csv                         (Extra Trees)
        results/Li_Bt_2_aligned/deep_active_learning/tables/deep_active_learning_metrics.csv (1D-CNN)
        results/Li_Bt_2_aligned/integrated_comparison/tables/paired_statistics.csv           (Fig. 5)
        results/Li_Bt_2_linear/linear_selection_metrics.csv                                  (linear model)
Output: results/paper_figures/*.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

BATCHES = ["batch1", "batch2", "batch3"]
TITLES = ["Batch 1", "Batch 2", "Batch 3"]
BUDGETS = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00])
# label, colour (Okabe-Ito), marker
STYLE = {
    "random": ("Random", "#6E6E6E", "o"),
    "uncertainty": ("Uncertainty", "#D55E00", "s"),
    "diversity": ("Diversity", "#009E73", "^"),
    "hybrid": ("Hybrid", "#0072B2", "D"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def draw_rules(ax, data, metric):
    for method, (label, colour, marker) in STYLE.items():
        g = data[data.method == method].groupby("budget")[metric]
        x, mean, sd = 100 * BUDGETS, g.mean().to_numpy(), g.std().to_numpy()
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.11, lw=0)
        ax.plot(x, mean, color=colour, marker=marker, ms=3.8, lw=1.3, label=label,
                zorder=3 if method == "random" else 4)
    ax.set_xticks([10, 20, 30, 40, 50, 75, 100])
    ax.set_xlabel("Labeling budget (%)")
    ax.margins(x=0.03)


def three_panels(data, metric, ylabel, name, prefix=""):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), layout="constrained")
    for ax, batch, title in zip(axes, BATCHES, TITLES):
        draw_rules(ax, data[data.test_batch == batch], metric)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [prefix + l.lower() if prefix and l in ("Diversity", "Hybrid") else l for l in labels]
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, handlelength=2.2)
    save(fig, name)


def luminance(rgb):
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def heatmap(values, rows, budgets, figsize, name, group_lines=()):
    values = np.asarray(values, dtype=float)
    step = 10 if np.abs(values).max() > 20 else 5
    limit = np.ceil(np.abs(values).max() / step) * step
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    image = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i, k in np.ndindex(values.shape):
        light = luminance(image.cmap(image.norm(values[i, k]))[:3])
        black = (light + 0.05) / 0.05 > 1.05 / (light + 0.05)
        ax.text(k, i, f"{values[i, k]:.1f}".replace("-", "−"), ha="center", va="center",
                color="black" if black else "white", fontsize=8)
    ax.set_xticks(range(len(budgets)), [f"{round(100 * b)}%" for b in budgets])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(-0.5, len(budgets)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Labeling budget")
    for row in group_lines:
        ax.axhline(row - 0.5, color="black", lw=1)
    bar = fig.colorbar(image, ax=ax, ticks=[-limit, -limit / 2, 0, limit / 2, limit], pad=0.02)
    bar.set_label("Gain in MAE (%)")
    bar.outline.set_visible(False)
    save(fig, name)


def gain_table(data, methods, budgets):
    mean = data.groupby(["test_batch", "method", "budget"]).mae.mean()
    return np.array([[100 * (1 - mean[b, m, x] / mean[b, "random", x]) for x in budgets] for b in BATCHES for m in methods])


trees = pd.read_csv(RESULTS / "Li_Bt_2" / "tables" / "active_learning_baseline_metrics.csv")
order = {b: sorted(g.n_selected.unique()) for b, g in trees.groupby("test_batch")}
trees["budget"] = [BUDGETS[order[b].index(n)] for b, n in zip(trees.test_batch, trees.n_selected)]

cnn = pd.read_csv(RESULTS / "Li_Bt_2_aligned" / "deep_active_learning" / "tables" / "deep_active_learning_metrics.csv")
cnn["method"] = cnn.method.str.replace("latent_", "")
cnn["budget"] = cnn.nominal_budget

three_panels(trees, "mae", "MAE (cycles)", "figure_mae_learning_curves_by_batch")          # Fig. 3
three_panels(cnn, "mae", "MAE (cycles)", "cnn_mae_learning_curves_by_batch", "Latent ")     # Fig. 4
three_panels(pd.read_csv(RESULTS / "Li_Bt_2_linear" / "linear_selection_metrics.csv"), "mae", "MAE (cycles)",
             "linear_mae_learning_curves_by_batch")                                         # Fig. 6
three_panels(trees, "rmse", "RMSE (cycles)", "feature-rmse")                                # Fig. S3
three_panels(trees, "r2", "$R^2$", "feature-r2")                                            # Fig. S4

fig, ax = plt.subplots(figsize=(4.6, 2.9), layout="constrained")                            # Fig. S5
draw_rules(ax, trees, "mae")
ax.set_ylabel("Mean MAE of the three batches (cycles)")
ax.legend(frameon=False, ncol=2)
save(fig, "feature-macro-mae")

middle = list(BUDGETS[1:6])
framework = pd.read_csv(RESULTS / "Li_Bt_2_aligned" / "integrated_comparison" / "tables" / "paired_statistics.csv")
heatmap(framework.pivot(index="test_batch", columns="target_budget", values="deep_gain_percent")[middle],
        TITLES, middle, (3.4, 1.75), "relative_gain_heatmap")                               # Fig. 5
heatmap(gain_table(trees, ["hybrid"], middle), TITLES, middle, (4.4, 1.9),
        "figure_hybrid_mae_improvement_heatmap")                                            # Fig. S8
rules = ["uncertainty", "diversity", "hybrid"]
names = ["uncertainty", "latent diversity", "latent hybrid"]
heatmap(gain_table(cnn, rules, middle), [f"{t}, {n}" for t in TITLES for n in names], middle, (5.6, 3.4),
        "latent-gain-vs-random", group_lines=(3, 6))                                        # Fig. S9
