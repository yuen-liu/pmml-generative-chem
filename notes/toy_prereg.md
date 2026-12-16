# Pre-registration — toy benchmark for pocket-conditioned sampling

Committed before any sampler was written and before any sampler was run. The target
(space, prior, reward, planted modes, β) was fixed before this file; the samplers did not
exist when it was written. Nothing below may be revised after a result is seen — if the
prediction fails, the failure is the result.

## What is being tested

Given a prior `p(x|c)`, a reward `r(x) = λ_b·r_b(x,c) + λ_s·r_s(x)` and the tilted
conditional

    π(x|c) ∝ p(x|c) · exp(r(x)/β)

the claim under test is that **reward-maximizing finetuning collapses onto a few
high-reward modes even when the KL penalty to the prior makes π the exact optimum of its
objective** — i.e. the collapse is an optimization and finite-sample phenomenon, not a
property of the objective. Published precedent: Neeser et al. 2026, JCIM 66:14391, where
uniqueness fell from 0.85 to 0.42 over single-pocket training and was patched with early
stopping and a diversity filter rather than by targeting π.

The toy space makes π enumerable exactly (|X| = 8^5 = 32768), so every metric is measured
against the true π, not against a sample estimate of it.

## The prediction

**RL (KL-regularized REINFORCE) matches or beats GFlowNet and SMC on mean reward, while
losing to both on total variation distance to π and on planted-mode coverage.**

Stated concretely, at the end of the budgeted run:

1. `mean_reward(RL) >= mean_reward(GFN)` and `>= mean_reward(SMC)`;
2. `exact_TV(RL) > exact_TV(GFN)` and `> exact_TV(SMC)`;
3. `mode_coverage(RL) < 6/6`, while GFN and SMC reach more modes than RL does.

### Why the capacity explanation is excluded in advance

Both the RL and the GFlowNet policies are **tabular over full prefixes** (4681 contexts ×
8 logits). This family contains π exactly — any distribution on X is representable — so a
TV gap cannot be attributed to a parameterization that is too small. Any gap is
optimization or finite-sample, which is the claim.

### Why the target cannot be accused of being built for the prediction

The K = 6 planted modes are pairwise Hamming-separated by ≥ 4 of 5 slots (basins of
radius 1 are disjoint with a two-slot margin) and are **stratified across the prior's
log-probability**, spanning its 30th–70th percentile. β was then set, once, so that π
places ~69% of its mass inside the union of basins. The consequence, measured on the exact
π and recorded here before any sampler ran:

| quantity | value |
|---|---|
| π mass in the union of the 6 basins | 0.691 |
| per-basin π mass | 0.107, 0.024, 0.091, 0.153, 0.188, 0.128 |
| spread across basins (max/min) | 8.0× |
| **π's own mode coverage** | **6/6** |
| prior's mode coverage | 0/6 |
| E_π[r] | 0.493 |
| E_p[r] | −0.198 |

π covers all six modes, so the coverage metric has full headroom: any sampler that fails to
cover a mode fails against π, not against an unreachable ceiling. The 8× spread means
collapse has a predictable direction — onto the prior-easy basins — rather than being a
coin flip.

## Equal budget, and selection on the metric RL is predicted to win

The prereg above guards against tuning toward the prediction. It does not by itself guard
against **undertuning RL**, which is the obvious objection to the result. Therefore:

- Each sampler gets an **identical hyperparameter budget: six configurations**.
  - RL: six learning rates, `[0.005, 0.01, 0.02, 0.05, 0.1, 0.2]`
  - GFlowNet: six learning rates, `[0.005, 0.01, 0.02, 0.05, 0.1, 0.2]`
  - SMC: six ESS resampling thresholds, `[0.1, 0.25, 0.4, 0.5, 0.7, 0.9]`
- Within each sampler the reported configuration is **selected by mean reward, never by
  TV or by coverage.** Selecting on the metric RL is predicted to win makes the comparison
  unimpeachable: RL is given its best shot at exactly the quantity it is supposed to win,
  and the TV and coverage numbers are then whatever that configuration happens to produce.
- All six configurations per sampler are reported, not only the selected one.

## Falsification

The prediction fails if, under this protocol, RL's TV to π is no worse than GFlowNet's and
SMC's, or if RL covers all six planted modes. **A null result is informative and will be
reported as a null result.** It will not be rescued by changing β, the mode layout, the
learning-rate grid, the number of training steps, or the selection rule.

## Scope

Synthetic benchmark only. No real molecules, no docking, no pretrained checkpoints, no
GPU. The real pipeline (CrossDocked, KLIFS, diffusion models, docking) is deliberately not
scaffolded here.
