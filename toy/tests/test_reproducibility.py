"""Measuring a run must not change it, and the same seed must give the same run."""

from __future__ import annotations

import numpy as np
import pytest

from toybench.config import load_config
from toybench.metrics import total_variation
from toybench.runner import FACTORIES
from toybench.target import build_target

STEPS = 60


@pytest.fixture(scope="module")
def target():
    return build_target(load_config())


@pytest.mark.parametrize("name", ["rl", "gfn", "smc"])
def test_checkpointing_does_not_perturb_training(target, name):
    """A run evaluated at every step must end where the unevaluated run ends.

    Evaluation draws samples. If those draws came from the generator driving training,
    the act of measuring would change the trajectory and a checkpointed curve would not
    describe the run it claims to.
    """
    cfg = load_config()
    cfg["run"]["train_steps"] = STEPS

    plain = FACTORIES[name](target.space, target, cfg)
    plain.fit(STEPS)

    measured = FACTORIES[name](target.space, target, cfg)
    measured.fit(STEPS, lambda step, s: s.sample(500))

    assert total_variation(plain.dist(), measured.dist()) < 1e-12


@pytest.mark.parametrize("name", ["rl", "gfn", "smc"])
def test_same_seed_same_run(target, name):
    cfg = load_config()
    cfg["run"]["train_steps"] = STEPS
    a = FACTORIES[name](target.space, target, cfg)
    b = FACTORIES[name](target.space, target, cfg)
    a.fit(STEPS)
    b.fit(STEPS)
    assert np.array_equal(a.dist(), b.dist())


@pytest.mark.parametrize("name", ["rl", "gfn", "smc"])
def test_different_seeds_differ(target, name):
    cfg = load_config()
    cfg["run"]["train_steps"] = STEPS
    a = FACTORIES[name](target.space, target, cfg)
    cfg_b = load_config()
    cfg_b["run"]["train_steps"] = STEPS
    cfg_b["run"]["seed"] = cfg["run"]["seed"] + 1
    b = FACTORIES[name](target.space, target, cfg_b)
    a.fit(STEPS)
    b.fit(STEPS)
    assert total_variation(a.dist(), b.dist()) > 0
