"""The reward r(x) = lambda_b * r_b(x) + lambda_s * r_s(x).

r_s -- the "synthesizability" term -- is smooth and additive over slots: a per-fragment
cost, with no modes of its own.

r_b -- the "binding" term -- plants K well-separated reference tuples and pays a bonus
for Hamming proximity to the nearest one:

    r_b(x) = max_k decay ** hamming(x, m_k)

`max`, not a sum, so basins never double-count; with a minimum pairwise separation of 4
on F = 5 slots the radius-1 basins are disjoint with a two-slot margin, so "which mode
did the sampler find" is never ambiguous.

The K references are drawn under two constraints, both fixed before any sampler exists:

 1. pairwise Hamming distance >= min_separation;
 2. their log p(m_k) is stratified across a quantile range of log p over all of X.

Constraint 2 is what makes the collapse claim testable. If every mode sat in an equally
probable region of the prior, a sampler that collapsed onto two of them would look fine
on everything except coverage. Spreading the modes across the prior makes pi itself weight
the basins unevenly, and a collapsing sampler concentrates on the prior-easy, high-reward
ones -- the failure mode reported by Neeser et al. (2026, JCIM 66:14391).
"""

from __future__ import annotations

import numpy as np

from .prior import MarkovPrior
from .space import Space


class PlantedReward:
    def __init__(
        self,
        space: Space,
        prior: MarkovPrior,
        *,
        seed: int,
        n_modes: int,
        min_mode_separation: int,
        mode_decay: float,
        basin_radius: int,
        lambda_b: float,
        lambda_s: float,
        stratify_low_quantile: float,
        stratify_high_quantile: float,
    ):
        self.space = space
        self.n_modes = n_modes
        self.mode_decay = mode_decay
        self.basin_radius = basin_radius
        self.lambda_b = lambda_b
        self.lambda_s = lambda_s

        rng = np.random.default_rng(seed)
        self.fragment_cost = rng.random(space.vocab)
        self.modes = _plant_modes(
            space,
            prior,
            rng,
            n_modes=n_modes,
            min_separation=min_mode_separation,
            low_q=stratify_low_quantile,
            high_q=stratify_high_quantile,
        )

    def binding(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.int64))
        d = (x[:, None, :] != self.modes[None, :, :]).sum(-1)  # (n, K)
        return (self.mode_decay ** d.astype(float)).max(axis=1)

    def synth(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.int64))
        return -self.fragment_cost[x].mean(axis=1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.lambda_b * self.binding(x) + self.lambda_s * self.synth(x)

    def table(self) -> np.ndarray:
        """r over every state, in index order."""
        return self(self.space.enumerate())

    def basin_masks(self) -> np.ndarray:
        """(K, |X|) boolean masks: states within basin_radius of each planted mode."""
        states = self.space.enumerate()
        d = (states[:, None, :] != self.modes[None, :, :]).sum(-1)  # (|X|, K)
        return (d <= self.basin_radius).T.copy()


def _plant_modes(
    space: Space,
    prior: MarkovPrior,
    rng: np.random.Generator,
    *,
    n_modes: int,
    min_separation: int,
    low_q: float,
    high_q: float,
) -> np.ndarray:
    """Pick K separated references whose prior log-probabilities are stratified.

    The target log p values are K equally spaced quantiles of log p over X between low_q
    and high_q. Modes are chosen greedily in order of those targets: for each target, the
    candidate state closest to it in log p that is far enough from every mode already
    chosen. Deterministic given the seed; rng only breaks ties among equal candidates.
    """
    log_p = prior.log_prob_table()
    targets = np.quantile(log_p, np.linspace(low_q, high_q, n_modes))
    states = space.enumerate()

    order = rng.permutation(space.size)  # tie-breaking order, seeded
    chosen: list[np.ndarray] = []
    for target in targets:
        candidates = order[np.argsort(np.abs(log_p[order] - target), kind="stable")]
        for idx in candidates:
            cand = states[idx]
            if all((cand != m).sum() >= min_separation for m in chosen):
                chosen.append(cand)
                break
        else:  # pragma: no cover -- cannot happen for the configured V, F, K
            raise RuntimeError("no state satisfies the mode separation constraint")
    return np.stack(chosen)


def reward_from_config(space: Space, prior: MarkovPrior, cfg: dict) -> PlantedReward:
    rc = cfg["reward"]
    return PlantedReward(
        space,
        prior,
        seed=rc["seed"],
        n_modes=rc["n_modes"],
        min_mode_separation=rc["min_mode_separation"],
        mode_decay=rc["mode_decay"],
        basin_radius=rc["basin_radius"],
        lambda_b=rc["lambda_b"],
        lambda_s=rc["lambda_s"],
        stratify_low_quantile=rc["stratify_low_quantile"],
        stratify_high_quantile=rc["stratify_high_quantile"],
    )
