"""The toy molecule space: F slots, V fragments each, small enough to enumerate.

A "molecule" is a tuple x = (x_1, ..., x_F) with x_f in {0, ..., V-1}. States are
indexed in base-V with slot 0 as the most significant digit, so that prefixes of the
autoregressive construction are contiguous blocks of indices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Space:
    n_slots: int
    vocab: int

    @property
    def size(self) -> int:
        return self.vocab**self.n_slots

    def enumerate(self) -> np.ndarray:
        """All states as an (size, n_slots) int array, in index order."""
        idx = np.arange(self.size)
        digits = np.empty((self.size, self.n_slots), dtype=np.int64)
        for f in range(self.n_slots - 1, -1, -1):
            digits[:, f] = idx % self.vocab
            idx = idx // self.vocab
        return digits

    def to_index(self, x: np.ndarray) -> np.ndarray:
        """(..., n_slots) tuples -> flat indices."""
        weights = self.vocab ** np.arange(self.n_slots - 1, -1, -1)
        return np.asarray(x, dtype=np.int64) @ weights

    def from_index(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty(idx.shape + (self.n_slots,), dtype=np.int64)
        rest = idx
        for f in range(self.n_slots - 1, -1, -1):
            out[..., f] = rest % self.vocab
            rest = rest // self.vocab
        return out

    def hamming(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Hamming distance, broadcasting over leading axes."""
        return (np.asarray(x) != np.asarray(y)).sum(-1)

    # -- prefix bookkeeping, shared by the tabular RL and GFlowNet policies --------

    @property
    def n_contexts(self) -> int:
        """Number of distinct prefixes (x_1..x_f) for f = 0..F-1.

        1 + V + V^2 + ... + V^(F-1): the tabular policies carry one row of logits per
        prefix, so the policy family contains every distribution on X exactly. Any gap
        to pi is therefore optimisation or finite-sample, not capacity -- which is the
        claim under test.
        """
        return sum(self.vocab**f for f in range(self.n_slots))

    def context_offsets(self) -> np.ndarray:
        """Starting row, per slot, of that slot's prefix block in the policy table."""
        offs = np.zeros(self.n_slots, dtype=np.int64)
        for f in range(1, self.n_slots):
            offs[f] = offs[f - 1] + self.vocab ** (f - 1)
        return offs

    def context_ids(self, x: np.ndarray, slot: int) -> np.ndarray:
        """Row index in the policy table for the prefix x[:, :slot]."""
        offs = self.context_offsets()
        if slot == 0:
            return np.zeros(len(x), dtype=np.int64)
        weights = self.vocab ** np.arange(slot - 1, -1, -1)
        return offs[slot] + np.asarray(x[:, :slot], dtype=np.int64) @ weights


def space_from_config(cfg: dict) -> Space:
    return Space(n_slots=cfg["space"]["n_slots"], vocab=cfg["space"]["vocab"])
