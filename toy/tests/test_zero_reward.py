"""Day-2 gate: with r = 0 the target is the prior, and every sampler must recover it.

No result from this benchmark is trusted until this passes. A sampler that cannot
reproduce pi when there is nothing to maximize is broken, and any mode collapse it shows
later would be a bug rather than the phenomenon under test.

The RL and GFlowNet policies are parametric, so their TV to pi can go to zero. SMC's q is
its particle set, so its TV is floored by the sample size: it is checked against the floor
that exact iid draws from pi achieve at the same n, not against zero.

GATE STEP SIZE. The two parametric samplers are gated at lr = 0.01 over 4000 steps, not at
the configured default of 0.05 over 600. At a constant step size, stochastic-gradient noise
leaves the parameters jittering in a ball around the optimum rather than settling in it:
at lr = 0.05 both samplers plateau near TV = 0.07 and go no lower however long they run.
That is a property of constant-step-size SGD, not a defect of either sampler, so the
correctness gate is run where the iterates can actually settle. The plateau itself is
reported in results/README.md, because it is part of why neither sampler reaches pi inside
the run budget.
"""

from __future__ import annotations

import numpy as np
import pytest

from toybench.config import load_config
from toybench.metrics import iid_tv_floor, total_variation
from toybench.samplers.gfn import gfn_from_config
from toybench.samplers.rl import rl_from_config
from toybench.samplers.smc import smc_from_config
from toybench.target import build_target

STEPS = 4000
GATE_LEARNING_RATE = 0.01


@pytest.fixture(scope="module")
def flat_target():
    cfg = load_config()
    cfg["reward"]["lambda_b"] = 0.0
    cfg["reward"]["lambda_s"] = 0.0
    cfg["run"]["train_steps"] = STEPS
    target = build_target(cfg)
    assert total_variation(target.pi, target.prior_probs) < 1e-12
    return cfg, target


@pytest.mark.parametrize("factory", [rl_from_config, gfn_from_config], ids=["rl", "gfn"])
def test_parametric_samplers_recover_the_prior(flat_target, factory):
    cfg, target = flat_target
    sampler = factory(target.space, target, cfg, {"learning_rate": GATE_LEARNING_RATE})
    before = total_variation(sampler.dist(), target.pi)
    sampler.fit(STEPS)
    after = total_variation(sampler.dist(), target.pi)
    assert before > 0.5  # starts uniform, so there is a real distance to close
    assert after < 0.05, f"{sampler.name} did not recover the prior: TV = {after:.3f}"


def test_smc_recovers_the_prior_to_the_sample_floor(flat_target):
    cfg, target = flat_target
    sampler = smc_from_config(target.space, target, cfg)
    sampler.fit(STEPS)
    tv = total_variation(sampler.dist(), target.pi)
    floor = iid_tv_floor(target.pi, cfg["smc"]["n_particles"], rng=np.random.default_rng(0))
    assert tv < 1.15 * floor, f"SMC TV {tv:.3f} exceeds the iid floor {floor:.3f} by >15%"
    # with a flat reward the tilt is constant, so the weights never degenerate
    assert sampler.ess > 0.99
    assert sampler.n_resamples == 0


def test_smc_weights_are_exact_when_the_tilt_is_flat(flat_target):
    cfg, target = flat_target
    sampler = smc_from_config(target.space, target, cfg)
    sampler.fit(10)
    assert np.allclose(sampler.log_weights, sampler.log_weights[0])
