"""Paired statistics used for every hypothesis (Dror et al. 2018)."""
import numpy as np


def paired_bootstrap(diffs, n_boot=10_000, seed=0, alpha=0.05):
    """Mean of per-question differences with a percentile bootstrap CI."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def paired_permutation(diffs, n_perm=10_000, seed=0):
    """Two-sided sign-flip permutation test for mean difference = 0."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n_perm + 1))


def holm(pvalues, alpha=0.05):
    """Holm-Bonferroni. Returns a list of booleans (rejected) in the input order."""
    order = np.argsort(pvalues)
    rejected = [False] * len(pvalues)
    m = len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return rejected
