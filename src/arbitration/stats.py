"""Bootstrap intervals over items and the dose-response trend."""

import numpy as np
from scipy.stats import spearmanr


def boot_ci(values, n=1000, seed=0):
    """95% interval of the mean, resampling items with replacement."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def paired_boot(a, b, n=1000, seed=0):
    """mean(a) - mean(b) with a 95% interval, resampling the same items for both."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3:
        return {"n": int(len(a))}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(a), (n, len(a)))
    diffs = a[draws].mean(1) - b[draws].mean(1)
    return {
        "n": int(len(a)),
        "diff": float(a.mean() - b.mean()),
        "ci": (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))),
    }


def dose_trend(levels, rates):
    """Spearman correlation between edit strength and the image's win rate."""
    rho, p = spearmanr(levels, rates)
    return float(rho), float(p)
