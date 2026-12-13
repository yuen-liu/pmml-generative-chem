"""RL sampler: KL-regularized REINFORCE over the autoregressive construction.

Objective

    J(q) = E_q[r(x)] - beta * KL(q || p)

whose exact maximizer is q*(x) ∝ p(x) exp(r(x)/beta) = pi. The optimum of the objective
*is* the target, so anything the sampler does wrong is optimization or finite-sample, not
a misspecified objective -- which is the whole point of the comparison.

Gradient estimator. With F(x) = r(x) - beta*(log q(x) - log p(x)),

    grad J = E_q[(F(x) - b) grad log q(x)]

using a running-mean baseline b. The term E_q[grad F] contributes
-beta * E_q[grad log q] = 0 and is dropped.

NOTE ON THE KL. Here the KL to the prior is the exact, trajectory-level KL: log q(x) and
log p(x) are both available in closed form for a complete sample. For a real diffusion
model the trajectory-level KL is intractable and the penalty is instead applied per
denoising step, which is only a bound on it. Making that term exact is precisely what the
toy setting buys, so that collapse cannot be blamed on a loose KL surrogate.
"""

from __future__ import annotations

import numpy as np
import torch

from ..space import Space
from .base import Callback
from .policy import TabularARPolicy


class RLSampler:
    name = "rl"

    def __init__(
        self,
        space: Space,
        log_prior: np.ndarray,
        rewards: np.ndarray,
        beta: float,
        *,
        seed: int,
        batch_size: int,
        learning_rate: float,
        baseline_momentum: float,
        entropy_bonus: float,
    ):
        self.space = space
        self.policy = TabularARPolicy(space, seed)
        self.log_prior = torch.from_numpy(np.asarray(log_prior, dtype=np.float64)).float()
        self.rewards = torch.from_numpy(np.asarray(rewards, dtype=np.float64)).float()
        self.beta = beta
        self.batch_size = batch_size
        self.baseline_momentum = baseline_momentum
        self.entropy_bonus = entropy_bonus
        self.optimizer = torch.optim.Adam(self.policy.parameters, lr=learning_rate)
        self.baseline = 0.0
        self.step = 0

    def fit(self, steps: int, callback: Callback | None = None) -> None:
        if callback is not None:
            callback(self.step, self)
        for _ in range(steps):
            idx, log_q = self.policy.sample_with_log_prob(self.batch_size)
            reward = self.rewards[idx]
            log_p = self.log_prior[idx]
            advantage = reward - self.beta * (log_q.detach() - log_p)

            self.baseline = (
                self.baseline_momentum * self.baseline
                + (1 - self.baseline_momentum) * advantage.mean().item()
            )
            loss = -((advantage - self.baseline) * log_q).mean()
            if self.entropy_bonus:
                loss = loss + self.entropy_bonus * log_q.mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.step += 1
            if callback is not None:
                callback(self.step, self)

    def sample(self, n: int) -> np.ndarray:
        with torch.no_grad():
            idx, _ = self.policy.sample_with_log_prob(
                n, generator=self.policy.eval_generator
            )
        return idx.numpy()

    def dist(self) -> np.ndarray:
        return self.policy.dist()


def rl_from_config(space, target, cfg, overrides=None):
    rc = dict(cfg["rl"])
    rc.update(overrides or {})
    return RLSampler(
        space,
        target.log_prior,
        target.rewards,
        target.beta,
        seed=cfg["run"]["seed"],
        batch_size=rc["batch_size"],
        learning_rate=rc["learning_rate"],
        baseline_momentum=rc["baseline_momentum"],
        entropy_bonus=rc["entropy_bonus"],
    )
