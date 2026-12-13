"""Metric behaviour: TV bounds, the more-samples test, coverage, ESS."""

from __future__ import annotations

import numpy as np
import pytest

from toybench.config import load_config
from toybench.metrics import (
    empirical_distribution,
    iid_tv_floor,
    mean_reward,
    mode_coverage,
    normalised_ess,
    plugin_tv,
    total_variation,
)
from toybench.target import build_target


@pytest.fixture(scope="module")
def target():
    return build_target(load_config())


def test_tv_is_zero_against_itself_and_one_for_disjoint_support(target):
    assert total_variation(target.pi, target.pi) == pytest.approx(0.0, abs=1e-12)
    a = np.zeros(target.space.size)
    b = np.zeros(target.space.size)
    a[0] = 1.0
    b[1] = 1.0
    assert total_variation(a, b) == pytest.approx(1.0)


def test_plugin_tv_falls_with_more_samples(target):
    """The specified more-samples test, run on exact draws from pi.

    Plug-in TV is biased upward by O(sqrt(|X|/n)); with exact samples that bias is all
    there is, so it must fall monotonically as n grows.
    """
    rng = np.random.default_rng(11)
    sizes = load_config()["metrics"]["tv_sample_sizes"]
    tvs = []
    for n in sizes:
        samples = rng.choice(target.space.size, size=n, p=target.pi)
        tv, se = plugin_tv(samples, target.pi, n_bootstrap=50, rng=rng)
        tvs.append(tv)
        assert se > 0
    assert tvs == sorted(tvs, reverse=True), f"plug-in TV did not fall with n: {tvs}"
    assert tvs[-1] < 0.5 * tvs[0]


def test_iid_floor_matches_plugin_tv_of_exact_draws(target):
    rng = np.random.default_rng(3)
    n = 8000
    floor = iid_tv_floor(target.pi, n, repeats=5, rng=rng)
    samples = rng.choice(target.space.size, size=n, p=target.pi)
    tv, _ = plugin_tv(samples, target.pi)
    assert abs(tv - floor) < 0.02


def test_mode_coverage_counts_basins_over_the_threshold(target):
    cfg = load_config()
    threshold = cfg["metrics"]["coverage_mass_threshold"]
    k = cfg["reward"]["n_modes"]
    assert mode_coverage(target.pi, target.basins, threshold) == 1.0

    # a sampler collapsed onto a single mode covers exactly one of K
    collapsed = np.zeros(target.space.size)
    collapsed[np.flatnonzero(target.basins[0])[0]] = 1.0
    assert mode_coverage(collapsed, target.basins, threshold) == pytest.approx(1.0 / k)

    # the prior reaches none of them
    assert mode_coverage(target.prior_probs, target.basins, threshold) == 0.0


def test_mean_reward_ordering(target):
    """The tilt raises mean reward above the prior's, and no distribution beats the max."""
    assert mean_reward(target.pi, target.rewards) > mean_reward(target.prior_probs, target.rewards)
    assert mean_reward(target.pi, target.rewards) < target.rewards.max()


def test_empirical_distribution_normalises(target):
    samples = np.array([0, 0, 1, 5])
    q = empirical_distribution(samples, target.space.size)
    assert q.sum() == pytest.approx(1.0)
    assert q[0] == pytest.approx(0.5)


def test_normalised_ess_bounds():
    n = 100
    assert normalised_ess(np.zeros(n)) == pytest.approx(1.0)  # equal weights
    degenerate = np.full(n, -1e6)
    degenerate[0] = 0.0
    assert normalised_ess(degenerate) == pytest.approx(1.0 / n)
