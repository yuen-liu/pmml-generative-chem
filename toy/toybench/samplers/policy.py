"""The tabular autoregressive policy shared by the RL and GFlowNet samplers.

One row of logits per prefix (x_1..x_f), f = 0..F-1 -- 4681 rows of 8 for the configured
space. This family contains every distribution on X exactly, so neither sampler can be
excused by a parameterization too small to represent pi: any gap is optimisation or
finite-sample. See notes/toy_prereg.md.

Initialised at zero logits, i.e. uniform over X -- deliberately *not* at the prior, so a
sampler that is supposed to recover p has to actually get there.
"""

from __future__ import annotations

import numpy as np
import torch

from ..space import Space


class TabularARPolicy:
    def __init__(self, space: Space, seed: int):
        self.space = space
        self.logits = torch.zeros(space.n_contexts, space.vocab, requires_grad=True)
        self.generator = torch.Generator().manual_seed(seed)
        # Evaluation draws come from a separate stream. Sharing one generator would let
        # the act of measuring a checkpoint consume randomness and change the training
        # trajectory, so a run with checkpoints would not match the same run without them.
        self.eval_generator = torch.Generator().manual_seed(seed + 1)

        # Precomputed per-state context rows and slot values, so log q over all of X is a
        # gather rather than a loop over states.
        states = space.enumerate()
        self._all_contexts = torch.from_numpy(
            np.stack([space.context_ids(states, f) for f in range(space.n_slots)], axis=1)
        )
        self._all_values = torch.from_numpy(states)

    @property
    def parameters(self) -> list[torch.Tensor]:
        return [self.logits]

    def log_prob_table(self) -> torch.Tensor:
        """log q over every state, in index order. Differentiable. Shape (|X|,)."""
        log_probs = torch.log_softmax(self.logits, dim=-1)  # (n_contexts, V)
        per_slot = log_probs[self._all_contexts, self._all_values]  # (|X|, F)
        return per_slot.sum(dim=-1)

    def dist(self) -> np.ndarray:
        with torch.no_grad():
            return torch.exp(self.log_prob_table()).numpy().astype(np.float64)

    def sample_with_log_prob(
        self, n: int, epsilon: float = 0.0, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample n states; return (flat indices, log q of those states under the policy).

        With epsilon > 0 the *behaviour* policy mixes in uniform exploration, but the
        returned log q is the policy's own -- correct for the off-policy trajectory-balance
        objective, and not used as an on-policy score anywhere.
        """
        F, V = self.space.n_slots, self.space.vocab
        x = torch.zeros(n, F, dtype=torch.long)
        log_q = torch.zeros(n)
        for f in range(F):
            ctx = torch.from_numpy(self.space.context_ids(x.numpy(), f))
            lp = torch.log_softmax(self.logits[ctx], dim=-1)  # (n, V)
            probs = lp.detach().exp()
            if epsilon > 0:
                probs = (1 - epsilon) * probs + epsilon / V
            draw = torch.multinomial(probs, 1, generator=generator or self.generator).squeeze(-1)
            x[:, f] = draw
            log_q = log_q + lp[torch.arange(n), draw]
        weights = torch.from_numpy(V ** np.arange(F - 1, -1, -1))
        return (x * weights).sum(-1), log_q
