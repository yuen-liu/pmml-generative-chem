"""One interface for the three samplers.

Every sampler works in flat state indices, and log p(x) and r(x) are table lookups: the
space is enumerable, so there is no reason to recompute them. `dist()` returns the
sampler's distribution over all |X| states when it has one, which is what makes exact TV
possible.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

Callback = Callable[[int, "Sampler"], None]


class Sampler(Protocol):
    name: str

    def fit(self, steps: int, callback: Callback | None = None) -> None:
        """Advance the sampler by `steps`, calling `callback(step, self)` at checkpoints."""

    def sample(self, n: int) -> np.ndarray:
        """Draw n states, returned as flat indices."""

    def dist(self) -> np.ndarray | None:
        """The sampler's distribution over all |X| states, or None if it has none."""
