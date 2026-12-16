"""The analytic prior p(x|c).

A first-order Markov autoregressive chain over slots:

    p(x) = p(x_1) * prod_{f>1} p(x_f | x_{f-1}),
    p(x_f | x_{f-1} = u) = softmax(a[f] + W[u])     (W unused at f = 0)

Mild coupling between adjacent slots, so the prior is not factorized and the samplers
have something to model, but it is normalized in closed form at every step. There is a
single pocket c in the toy setting; it is absorbed into the fixed parameters.
"""

from __future__ import annotations

import numpy as np

from .space import Space


class MarkovPrior:
    def __init__(self, space: Space, seed: int, slot_logit_scale: float, coupling_scale: float):
        self.space = space
        rng = np.random.default_rng(seed)
        V, F = space.vocab, space.n_slots
        self.slot_logits = rng.normal(0.0, slot_logit_scale, size=(F, V))
        self.coupling = rng.normal(0.0, coupling_scale, size=(V, V))

    def conditional_logits(self, slot: int, prev: np.ndarray | None) -> np.ndarray:
        """Unnormalized logits for slot `slot`, given the previous slot's values.

        prev is None at slot 0; otherwise an (n,) int array. Returns (n, V) -- or (1, V)
        at slot 0.
        """
        base = self.slot_logits[slot]
        if slot == 0 or prev is None:
            return base[None, :]
        return base[None, :] + self.coupling[np.asarray(prev, dtype=np.int64)]

    def conditional_log_prob(self, slot: int, prev: np.ndarray | None) -> np.ndarray:
        logits = self.conditional_logits(slot, prev)
        return logits - _logsumexp(logits, axis=-1, keepdims=True)

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """log p(x) for an (n, F) array of tuples."""
        x = np.atleast_2d(np.asarray(x, dtype=np.int64))
        out = np.zeros(len(x))
        for f in range(self.space.n_slots):
            prev = None if f == 0 else x[:, f - 1]
            lp = self.conditional_log_prob(f, prev)
            if lp.shape[0] == 1:
                lp = np.broadcast_to(lp, (len(x), self.space.vocab))
            out += lp[np.arange(len(x)), x[:, f]]
        return out

    def log_prob_table(self) -> np.ndarray:
        """log p over every state, in index order. Shape (|X|,)."""
        return self.log_prob(self.space.enumerate())

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        x = np.empty((n, self.space.n_slots), dtype=np.int64)
        for f in range(self.space.n_slots):
            prev = None if f == 0 else x[:, f - 1]
            probs = np.exp(self.conditional_log_prob(f, prev))
            if probs.shape[0] == 1:
                probs = np.broadcast_to(probs, (n, self.space.vocab))
            x[:, f] = _categorical(probs, rng)
        return x


def _logsumexp(a: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def _categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise categorical draw from an (n, V) probability matrix."""
    cdf = np.cumsum(probs, axis=-1)
    u = rng.random((probs.shape[0], 1)) * cdf[:, -1:]
    return (u > cdf).sum(axis=-1)


def prior_from_config(space: Space, cfg: dict) -> MarkovPrior:
    pc = cfg["prior"]
    return MarkovPrior(
        space,
        seed=pc["seed"],
        slot_logit_scale=pc["slot_logit_scale"],
        coupling_scale=pc["coupling_scale"],
    )
