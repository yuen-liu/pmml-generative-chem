"""Day-1 gate: the toy space, the prior and the exact pi."""

from __future__ import annotations

import numpy as np

from toybench.config import load_config
from toybench.metrics import total_variation
from toybench.space import space_from_config
from toybench.target import build_target


def test_space_index_roundtrip():
    space = space_from_config(load_config())
    states = space.enumerate()
    assert states.shape == (space.size, space.n_slots)
    idx = space.to_index(states)
    assert np.array_equal(idx, np.arange(space.size))
    assert np.array_equal(space.from_index(idx), states)


def test_prior_normalised():
    cfg = load_config()
    target = build_target(cfg)
    assert abs(target.prior_probs.sum() - 1.0) < 1e-10
    # the prior is coupled between adjacent slots, not factorized: check that the
    # product of its marginals is a different distribution
    states = target.space.enumerate()
    marginals = [
        np.bincount(states[:, f], weights=target.prior_probs, minlength=target.space.vocab)
        for f in range(target.space.n_slots)
    ]
    factorized = np.ones(target.space.size)
    for f, m in enumerate(marginals):
        factorized *= m[states[:, f]]
    assert total_variation(factorized / factorized.sum(), target.prior_probs) > 0.05


def test_pi_sums_to_one():
    target = build_target(load_config())
    assert abs(target.pi.sum() - 1.0) < 1e-10
    assert np.all(target.pi > 0)


def test_pi_is_the_tilted_prior():
    """log pi - log p - r/beta is constant, and the constant is logZ."""
    target = build_target(load_config())
    residual = target.log_pi - target.log_prior - target.rewards / target.beta
    assert np.allclose(residual, -target.log_z)


def test_pi_equals_prior_when_reward_is_flat():
    cfg = load_config()
    cfg["reward"]["lambda_b"] = 0.0
    cfg["reward"]["lambda_s"] = 0.0
    target = build_target(cfg)
    assert total_variation(target.pi, target.prior_probs) < 1e-12


def test_planted_modes_are_separated_and_stratified():
    cfg = load_config()
    target = build_target(cfg)
    modes = target.reward.modes
    k = cfg["reward"]["n_modes"]
    assert modes.shape == (k, target.space.n_slots)
    d = (modes[:, None, :] != modes[None, :, :]).sum(-1)
    off_diagonal = d[~np.eye(k, dtype=bool)]
    assert off_diagonal.min() >= cfg["reward"]["min_mode_separation"]
    # basins must be disjoint, or "which mode" is ambiguous
    assert (target.basins.sum(axis=0) > 1).sum() == 0
    # stratified across the prior: the modes' log p must actually spread
    log_p = target.prior.log_prob(modes)
    assert log_p.max() - log_p.min() > 1.0


def test_pi_covers_every_planted_mode():
    """The coverage metric needs headroom: pi itself must cover all K modes."""
    cfg = load_config()
    target = build_target(cfg)
    mass = target.basin_mass(target.pi)
    assert np.all(mass >= cfg["metrics"]["coverage_mass_threshold"])
    assert mass.sum() > 0.5  # the tilt has actually moved mass onto the modes
    # and the prior does not, so there is something to learn
    assert target.basin_mass(target.prior_probs).sum() < 0.05
