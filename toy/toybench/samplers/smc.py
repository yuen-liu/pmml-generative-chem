"""SMC sampler: the prior as proposal, the exponential tilt as the weighting term.

Annealed over temperature. The particle system tracks a sequence of intermediate targets

    pi_t(x) ∝ p(x) * exp(gamma_t * r(x) / beta),    gamma: 0 -> 1,

starting at gamma_0 = 0, where the target is the prior and an exact draw is available, and
ending at gamma_T = 1, which is pi. Each step reweights by the incremental tilt
exp((gamma_t - gamma_{t-1}) * r(x) / beta), resamples when the normalized ESS falls below
a threshold, and then applies a pi_t-invariant Metropolis-within-Gibbs sweep.

WHY TEMPERATURE AND NOT SLOTS. The real system anneals over *noise level*: the twisted
diffusion sampler (Wu et al. 2023, NeurIPS) reweights particles along the reverse-diffusion
trajectory. Annealing gamma from 0 to 1 is the toy analogue of that schedule. A
slot-by-slot sequence would instead be the analogue of an autoregressive decoder, which is
not the sampler this project uses.

The move kernel proposes a uniform replacement for one slot and accepts by Metropolis, so
it is exactly pi_t-invariant; applying it to weighted particles leaves the weights valid.
"""

from __future__ import annotations

import numpy as np

from ..metrics import normalised_ess
from ..prior import MarkovPrior
from ..space import Space
from .base import Callback


class SMCSampler:
    name = "smc"

    def __init__(
        self,
        space: Space,
        prior: MarkovPrior,
        log_prior: np.ndarray,
        rewards: np.ndarray,
        beta: float,
        *,
        seed: int,
        n_particles: int,
        ess_threshold: float,
        mcmc_moves_per_step: int,
        total_steps: int,
    ):
        self.space = space
        self.log_prior = np.asarray(log_prior, dtype=np.float64)
        self.rewards = np.asarray(rewards, dtype=np.float64)
        self.beta = beta
        self.ess_threshold = ess_threshold
        self.mcmc_moves_per_step = mcmc_moves_per_step
        self.total_steps = total_steps
        self.rng = np.random.default_rng(seed)
        # Separate stream for evaluation draws, so measuring a checkpoint cannot
        # consume randomness that the particle system's own evolution depends on.
        self.eval_rng = np.random.default_rng(seed + 1)

        # gamma_0 = 0: the first target is the prior itself, so the initial particles are
        # exact draws from it and no initial weighting is needed.
        self.gammas = np.linspace(0.0, 1.0, total_steps + 1)
        self.particles = space.to_index(prior.sample(n_particles, self.rng))
        self.log_weights = np.zeros(n_particles)
        self.step = 0
        self.ess_history: list[tuple[int, float]] = [(0, 1.0)]
        self.n_resamples = 0

    # -- the two quantities every step needs -------------------------------------------

    def _log_target(self, idx: np.ndarray, gamma: float) -> np.ndarray:
        return self.log_prior[idx] + gamma * self.rewards[idx] / self.beta

    @property
    def normalised_weights(self) -> np.ndarray:
        w = np.exp(self.log_weights - self.log_weights.max())
        return w / w.sum()

    @property
    def ess(self) -> float:
        return normalised_ess(self.log_weights)

    # -- one annealing step ------------------------------------------------------------

    def fit(self, steps: int, callback: Callback | None = None) -> None:
        if callback is not None:
            callback(self.step, self)
        for _ in range(steps):
            if self.step >= self.total_steps:
                break
            d_gamma = self.gammas[self.step + 1] - self.gammas[self.step]
            self.log_weights += d_gamma * self.rewards[self.particles] / self.beta
            self.step += 1
            gamma = self.gammas[self.step]

            ess = self.ess
            self.ess_history.append((self.step, ess))
            if ess < self.ess_threshold:
                self._resample()
            for _ in range(self.mcmc_moves_per_step):
                self._gibbs_sweep(gamma)
            if callback is not None:
                callback(self.step, self)

    def _resample(self) -> None:
        n = len(self.particles)
        idx = self.rng.choice(n, size=n, replace=True, p=self.normalised_weights)
        self.particles = self.particles[idx]
        self.log_weights = np.zeros(n)
        self.n_resamples += 1

    def _gibbs_sweep(self, gamma: float) -> None:
        """One Metropolis-within-Gibbs sweep over slots, invariant to pi_t."""
        V, F = self.space.vocab, self.space.n_slots
        n = len(self.particles)
        current = self._log_target(self.particles, gamma)
        for f in range(F):
            place = V ** (F - 1 - f)
            old_value = (self.particles // place) % V
            new_value = self.rng.integers(0, V, size=n)
            proposal = self.particles + (new_value - old_value) * place
            proposed = self._log_target(proposal, gamma)
            accept = np.log(self.rng.random(n)) < (proposed - current)
            self.particles = np.where(accept, proposal, self.particles)
            current = np.where(accept, proposed, current)

    # -- interface ---------------------------------------------------------------------

    def sample(self, n: int) -> np.ndarray:
        return self.eval_rng.choice(self.particles, size=n, replace=True, p=self.normalised_weights)

    def dist(self) -> np.ndarray:
        """The weighted empirical distribution over X.

        Exact for this particle set -- unlike the RL and GFlowNet policies, which have a
        parametric q, SMC's 'distribution' is its particles, so TV against pi measured
        here includes the particle system's own Monte Carlo error. Reported as such.
        """
        probs = np.bincount(self.particles, weights=self.normalised_weights, minlength=self.space.size)
        return probs / probs.sum()


def smc_from_config(space, target, cfg, overrides=None):
    sc = dict(cfg["smc"])
    sc.update(overrides or {})
    return SMCSampler(
        space,
        target.prior,
        target.log_prior,
        target.rewards,
        target.beta,
        seed=cfg["run"]["seed"],
        n_particles=sc["n_particles"],
        ess_threshold=sc["ess_threshold"],
        mcmc_moves_per_step=sc["mcmc_moves_per_step"],
        total_steps=cfg["run"]["train_steps"],
    )
