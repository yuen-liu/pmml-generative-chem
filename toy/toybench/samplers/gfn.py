"""GFlowNet sampler: trajectory balance, terminating probability proportional to reward.

The "reward" a GFlowNet is asked to match is the unnormalized target itself,

    R(x) = p(x) * exp(r(x) / beta),   so   log R(x) = log p(x) + r(x)/beta,

so the trajectory-balance fixed point is exactly pi -- the same optimum as the RL
objective, reached by a different route. Loss, per sampled trajectory:

    ( log Z_theta + log P_F(x) - log R(x) )^2

The backward policy is identically 1 and is not parameterized: the construction graph is a
tree over prefixes (each complete tuple has exactly one construction order), so there is
nothing for P_B to weight.

TB is off-policy, so trajectories are drawn from an epsilon-uniform behaviour policy while
log P_F is the policy's own log-probability of what was drawn.
"""

from __future__ import annotations

import numpy as np
import torch

from ..space import Space
from .base import Callback
from .policy import TabularARPolicy


class GFlowNetSampler:
    name = "gfn"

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
        logz_learning_rate: float,
        exploration_eps: float,
    ):
        self.space = space
        self.policy = TabularARPolicy(space, seed)
        log_reward = np.asarray(log_prior, dtype=np.float64) + np.asarray(rewards, dtype=np.float64) / beta
        self.log_reward = torch.from_numpy(log_reward).float()
        self.batch_size = batch_size
        self.exploration_eps = exploration_eps
        self.log_z = torch.zeros(1, requires_grad=True)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.policy.parameters, "lr": learning_rate},
                {"params": [self.log_z], "lr": logz_learning_rate},
            ]
        )
        self.step = 0

    def fit(self, steps: int, callback: Callback | None = None) -> None:
        if callback is not None:
            callback(self.step, self)
        for _ in range(steps):
            idx, log_pf = self.policy.sample_with_log_prob(
                self.batch_size, epsilon=self.exploration_eps
            )
            loss = ((self.log_z + log_pf - self.log_reward[idx]) ** 2).mean()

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


def gfn_from_config(space, target, cfg, overrides=None):
    gc = dict(cfg["gfn"])
    gc.update(overrides or {})
    return GFlowNetSampler(
        space,
        target.log_prior,
        target.rewards,
        target.beta,
        seed=cfg["run"]["seed"],
        batch_size=gc["batch_size"],
        learning_rate=gc["learning_rate"],
        logz_learning_rate=gc["logz_learning_rate"],
        exploration_eps=gc["exploration_eps"],
    )
