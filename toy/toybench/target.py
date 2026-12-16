"""Ground truth: the tilted conditional pi(x|c) ∝ p(x|c) * exp(r(x)/beta).

All |X| states are enumerated, so logZ, pi, E_pi[r] and pi's own mode coverage are exact.
Every metric in this benchmark is measured against this table, never against a sample
estimate of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR, target_hash
from .prior import MarkovPrior, prior_from_config
from .reward import PlantedReward, reward_from_config
from .space import Space, space_from_config


@dataclass
class Target:
    space: Space
    prior: MarkovPrior
    reward: PlantedReward
    beta: float
    log_prior: np.ndarray  # (|X|,)
    rewards: np.ndarray  # (|X|,)
    log_pi: np.ndarray  # (|X|,)
    log_z: float
    basins: np.ndarray  # (K, |X|) bool

    @property
    def pi(self) -> np.ndarray:
        return np.exp(self.log_pi)

    @property
    def prior_probs(self) -> np.ndarray:
        return np.exp(self.log_prior)

    def basin_mass(self, probs: np.ndarray) -> np.ndarray:
        """Mass each planted basin receives under a distribution over X."""
        return self.basins @ probs

    def mean_reward(self, probs: np.ndarray) -> float:
        return float(probs @ self.rewards)


def build_target(cfg: dict) -> Target:
    space = space_from_config(cfg)
    prior = prior_from_config(space, cfg)
    reward = reward_from_config(space, prior, cfg)
    beta = cfg["target"]["beta"]

    log_prior = prior.log_prob_table()
    rewards = reward.table()
    unnorm = log_prior + rewards / beta
    m = unnorm.max()
    log_z = float(m + np.log(np.exp(unnorm - m).sum()))
    log_pi = unnorm - log_z

    return Target(
        space=space,
        prior=prior,
        reward=reward,
        beta=beta,
        log_prior=log_prior,
        rewards=rewards,
        log_pi=log_pi,
        log_z=log_z,
        basins=reward.basin_masks(),
    )


def cached_target(cfg: dict, cache_dir: Path | None = None) -> Target:
    """Build the target, caching the exact tables to results/pi_<hash>.npz.

    The cache is a convenience for inspection and for the sweep; it is keyed by a hash of
    the target-defining config, and the tables are cheap enough to rebuild from scratch,
    so a stale cache cannot silently be used against a different pi.
    """
    cache_dir = cache_dir or RESULTS_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"pi_{target_hash(cfg)}.npz"
    target = build_target(cfg)
    if not path.exists():
        np.savez_compressed(
            path,
            log_prior=target.log_prior,
            rewards=target.rewards,
            log_pi=target.log_pi,
            log_z=target.log_z,
            modes=target.reward.modes,
        )
    return target
