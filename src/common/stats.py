"""Inference helpers for forecast comparison. Imported by src/main/run_experiments.py."""
import numpy as np
from scipy import stats


def block_bootstrap_ci(d, block=300, reps=1000, seed=0, level=0.95):
    """Moving-block bootstrap CI for mean(d), d = loss differences in time order."""
    d = np.asarray(d, float); n = len(d); nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    means = d[idx].mean(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def diebold_mariano(e1, e2, lag=300):
    """DM test on loss differential d = e1 - e2 (losses already computed), Newey-West HAC variance, two-sided."""
    d = np.asarray(e1, float) - np.asarray(e2, float); n = len(d); dc = d - d.mean()
    gamma0 = dc @ dc / n
    v = gamma0 + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k] / n) for k in range(1, lag + 1))
    s = d.mean() / np.sqrt(max(v, 1e-18) / n)
    return float(s), float(2 * stats.norm.sf(abs(s)))
