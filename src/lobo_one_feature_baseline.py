"""One-feature baseline (Severson 'variance' model) under the manuscript's leave-one-batch-out splits.
Data:  git clone https://github.com/petermattia/revisit-severson-et-al
Usage: python lobo_one_feature_baseline.py <path-to-clone>
Feature: log10 Var[Q100(V)-Q10(V)]; target: log10(cycle life); ordinary least squares (2 parameters).
"""
import sys
import numpy as np

root = sys.argv[1]
# Cell order in generate_voltage_arrays.m: batch 1 = cells 1-41, batch 2 = 42-84, batch 3 = 85-124
test1 = [*range(1, 84, 2), 84]
train = [c for c in range(1, 85) if c not in test1]
y, Q = np.zeros(124), {}
for split, cells in (("train", train), ("test1", test1), ("test2", list(range(85, 125)))):
    lab = np.loadtxt(f"{root}/data/cycle_lives/{split}_cycle_lives.csv")
    for k, c in enumerate(cells):
        y[c - 1] = lab[k]
        Q[c - 1] = np.loadtxt(f"{root}/data/{split}/cell{k+1}.csv", delimiter=",")  # 1000 x 99, cycles 2..100
batch = np.array([1] * 41 + [2] * 43 + [3] * 40)
print(f"n={len(y)}  range={y.min():.0f}-{y.max():.0f}  median={np.median(y):.1f}")

def feature(lo, hi):
    """lo/hi: per-cell cycle numbers (2..100)."""
    return np.array([np.log10(np.var(Q[i][:, hi[i] - 2] - Q[i][:, lo[i] - 2])) for i in range(124)])

def predict(x, src, tgt):
    s, c = np.polyfit(x[src], np.log10(y[src]), 1)
    return 10 ** (s * x[tgt] + c)

def metrics(t, p):
    e = p - t
    return np.abs(e).mean(), np.sqrt((e**2).mean()), 1 - (e**2).sum() / ((t - t.mean())**2).sum(), 100 * (np.abs(e) / t).mean()

x = feature(np.full(124, 10), np.full(124, 100))
# Sensitivity to a one-record offset between batches, in both directions
xs = feature(np.where(batch == 1, 9, 10), np.where(batch == 1, 99, 100))
xt = feature(np.where(batch == 1, 10, 9), np.where(batch == 1, 100, 99))
rng = np.random.default_rng(0)
for b in (1, 2, 3):
    S, T = np.where(batch != b)[0], np.where(batch == b)[0]
    print(f"\nHeld-out batch {b}: mean life {y[T].mean():.0f}, SD {y[T].std():.1f}")
    for name, p in (("constant = source mean", np.full(len(T), y[S].mean())),
                    ("one-feature model", predict(x, S, T)),
                    ("  batch 1 one record earlier", predict(xs, S, T)),
                    ("  batches 2,3 one record earlier", predict(xt, S, T))):
        print("  %-33s MAE %.1f  RMSE %.1f  R2 %.3f  MAPE %.1f%%" % (name, *metrics(y[T], p)))
    for f in (.1, .2, .3, .4, .5, .75):
        n = round(f * len(S))
        m = [metrics(y[T], predict(x, rng.choice(S, n, replace=False), T))[0] for _ in range(1000)]
        print(f"  random {int(f*100):3d}% ({n:2d} cells): MAE {np.mean(m):.1f} +/- {np.std(m):.1f}")
