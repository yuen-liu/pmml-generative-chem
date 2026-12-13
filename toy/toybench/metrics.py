"""Metrics, all measured against the exact pi.

Total variation is reported twice:

 * exact_tv  -- 0.5 * sum_x |q(x) - pi(x)|, using the sampler's own enumerated q. Zero
   estimator noise. Available for the tabular RL and GFlowNet policies.
 * plugin_tv -- the same quantity with q replaced by the empirical distribution of n
   samples, with a bootstrap standard error. This is biased upward by O(sqrt(|X|/n)):
   with n = 16000 draws over 32768 states most states are empty, so plug-in TV is large
   even for a perfect sampler. Its decay with n is the "TV goes down with more samples"
   test; it is not a substitute for exact TV.

SMC carries weighted particles rather than a parametric q, so its q is the weighted
empirical distribution over X -- still an enumerable vector over 32768 states, hence
exact_tv is defined for it too, with the caveat that it is exact for *that particle set*,
not for an underlying parametric family.
"""

from __future__ import annotations

import numpy as np


def total_variation(q: np.ndarray, pi: np.ndarray) -> float:
    return float(0.5 * np.abs(q - pi).sum())


def empirical_distribution(samples: np.ndarray, size: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Normalised histogram over flat state indices."""
    counts = np.bincount(samples, weights=weights, minlength=size).astype(float)
    total = counts.sum()
    return counts / total if total > 0 else counts


def plugin_tv(
    sample_indices: np.ndarray,
    pi: np.ndarray,
    *,
    n_bootstrap: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Plug-in TV from samples, with a bootstrap SE (0.0 if n_bootstrap == 0)."""
    size = len(pi)
    tv = total_variation(empirical_distribution(sample_indices, size), pi)
    if n_bootstrap <= 0:
        return tv, 0.0
    rng = rng or np.random.default_rng(0)
    n = len(sample_indices)
    boots = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        resample = sample_indices[rng.integers(0, n, size=n)]
        boots[b] = total_variation(empirical_distribution(resample, size), pi)
    return tv, float(boots.std(ddof=1))


def iid_tv_floor(
    pi: np.ndarray, n: int, *, repeats: int = 5, rng: np.random.Generator | None = None
) -> float:
    """Mean plug-in TV of n exact iid draws from pi: the floor any n-sample estimate faces.

    With n draws over |X| = 32768 states most states are empty, so even a perfect sampler
    scores a large plug-in TV. The floor is what a *correct* sampler looks like at that
    sample size, and it is the reference every finite-support TV in this benchmark is read
    against -- including SMC's, whose q is its particle set rather than a parametric model.
    """
    rng = rng or np.random.default_rng(0)
    vals = [
        total_variation(empirical_distribution(rng.choice(len(pi), size=n, p=pi), len(pi)), pi)
        for _ in range(repeats)
    ]
    return float(np.mean(vals))


def mode_coverage(q: np.ndarray, basins: np.ndarray, threshold: float) -> float:
    """Fraction of planted modes whose basin receives at least `threshold` of q's mass."""
    mass = basins @ q
    return float((mass >= threshold).mean())


def mean_reward(q: np.ndarray, rewards: np.ndarray) -> float:
    return float(q @ rewards)


def normalised_ess(log_weights: np.ndarray) -> float:
    """ESS / n from unnormalised log weights."""
    m = log_weights.max()
    w = np.exp(log_weights - m)
    s = w.sum()
    if s <= 0:
        return 0.0
    wn = w / s
    return float(1.0 / (len(wn) * np.sum(wn**2)))
