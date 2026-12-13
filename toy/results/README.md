# Results — what reproduced and what did not

Run: `./toy/run_toy.sh`, config `configs/default.toml`, 3 samplers × 6 configurations ×
5 seeds × 600 steps, ~6 minutes on CPU. All metrics are against the **exact** π over
|X| = 32768. The prediction and protocol were registered in
[`../../notes/toy_prereg.md`](../../notes/toy_prereg.md) before any sampler was written.

## Headline: the prediction did not reproduce

> **Pre-registered:** RL matches or beats the others on mean reward while losing on TV and
> mode coverage.

**The mean-reward half is false. RL lost on every metric, including the one it was
predicted to win and the one used to select its configuration.**

Selected configuration per sampler, chosen by mean reward across seeds, never by TV or
coverage. Mean ± sd over 5 seeds at step 600:

| sampler | selected | mean reward ↑ | exact TV ↓ | mode coverage ↑ |
|---|---|---|---|---|
| RL (KL-regularized) | lr = 0.05 | **0.387 ± 0.051** | 0.297 ± 0.078 | 5.0 / 6 |
| GFlowNet (TB) | lr = 0.1 | **0.449 ± 0.046** | 0.193 ± 0.098 | 5.2 / 6 |
| SMC (annealed) | ESS thr = 0.9 | **0.495 ± 0.005** | 0.110 ± 0.004 | **6.0 / 6** |
| — *exact π* | — | *0.493* | *0* | *6 / 6* |
| — *prior* | — | *−0.198* | *0.752* | *0 / 6* |

Against the three registered clauses:

1. `mean_reward(RL) ≥ GFN, SMC` — **FALSE.** RL is last: 0.387 < 0.449 < 0.495.
2. `exact_TV(RL) > GFN, SMC` — **TRUE.** 0.297 > 0.193 > 0.110.
3. `coverage(RL) < 6/6`, and the others reach more modes — **TRUE.** 5.0 vs 5.2 and 6.0.

So the *ordering* on fidelity reproduced and the *ordering on reward did not*. The
registered prediction is reported as failed. It was not rescued by changing β, the mode
layout, the grid, the step budget or the selection rule.

### Why this is a real null and not an undertuned RL

The protocol was built to make exactly this objection unavailable:

- Both learned samplers use the **same tabular full-prefix policy** (4681 contexts × 8
  logits), a family that contains π exactly. A capacity excuse is unavailable to either.
- Both got an **identical budget**: six learning rates over the same grid, five seeds each.
- RL's reported configuration was **selected by mean reward** — its best shot at the one
  metric it was supposed to win. The selected lr = 0.05 is in fact its best point on the
  whole grid, and that best (0.387) still sits below every GFlowNet configuration from
  lr = 0.05 upward (0.423-0.449) and below all six SMC configurations (0.489-0.495).
- Nothing about RL is degenerate: it clears the zero-reward gate, recovering the prior to
  TV < 0.05 when r ≡ 0 (at lr = 0.01, where the iterates settle rather than orbit; note 4).

RL is simply slower per step at this budget. Its curve is still descending at step 600
(TV 0.300 → 0.297 over the last 100 steps, coverage flat at 5.0), so a longer run would
narrow the gap. That is a statement about the budget, and the budget was fixed in advance
and shared.

## The mechanism predicted did show up — in both learned samplers

The claim was not only about ordering, it was about *mode collapse onto prior-easy,
high-reward modes*. That signature is present, and it is directional exactly as
registered — but it belongs to both learned samplers, not to RL alone, and it never
inflates reward.

Per-seed, the basin dropped below the 1% threshold:

| seed | RL misses | GFlowNet misses |
|---|---|---|
| 1234 | — | — |
| 1235 | basin 0 | — |
| 1236 | basin 0 | basin 0 |
| 1237 | basins 0, 5 | basins 0, 5 |
| 1238 | basin 0 | basin 0 |

**Basin 0 is the lowest-prior planted mode** (log p = −15.01, against −12.20 for the
highest), and it is the one both learned samplers drop, in 4/5 and 3/5 seeds. π gives it
10.7% of its mass; RL gives it 0.1–0.2% in the seeds that drop it. The modes that survive
are the prior-easy ones. This is the predicted direction of collapse, and it is why the
stratified mode layout was fixed in advance — had the modes sat at equal prior
probability, this would have been invisible.

SMC drops nothing: its per-basin masses (0.109, 0.024, 0.088, 0.153, 0.191, 0.128) track
π's (0.107, 0.024, 0.091, 0.153, 0.188, 0.128) to within particle noise.

## What this says about the central claim

The project's claim is that collapse is an **optimization and finite-sample phenomenon**,
not a property of the objective. This benchmark supports the "not the objective" half
cleanly and complicates the rest:

- **The objective is exonerated.** Both learned samplers have π as the exact optimum —
  RL's KL-regularized objective is maximized at π, and the TB fixed point *is* π — and
  both still lose a mode. The failure cannot be attributed to a misspecified target, a
  loose KL, or an inexpressive policy, because all three are exact here by construction.
- **It is not specific to reward maximization.** GFlowNet, which is not a
  reward-maximizing method, drops the same low-prior mode almost as often. The common
  factor is learning a policy from finite on-policy samples, not maximizing reward.
- **Collapse did not inflate reward.** The registered expectation was that RL's mean
  reward would look good *because* it had collapsed. That is not what happens at this
  budget: RL's mass is less concentrated than π's, not more (entropy 4.68 vs π's 4.38,
  with 40.6% of its mass outside all basins against π's 30.9%), and its mean reward never
  rises above E_π[r] at any checkpoint. There is no peak-then-decline in either reward or
  coverage. The Neeser et al. pattern — reward up, diversity down — is not reproduced
  here; what is reproduced is diversity loss without the reward gain.
- **The sampler that does not learn is the one that hits π.** SMC reaches TV = 0.110
  against an iid-sampling floor of 0.122, i.e. it is at the noise floor for its particle
  count, and covers 6/6. The caveat is that it is doing a different job: it has the exact
  prior to propose from and the exact tilt to weight by, neither of which a real pipeline
  has in closed form.

## The figure

`../figures/fig_toy1_tv_coverage.pdf` — exact TV and mode coverage against steps, three
samplers, band = spread across seeds, with the iid plug-in-TV floor and π's own coverage
drawn as the reference lines.

**Read SMC's curve carefully.** Its horizontal axis is an annealing schedule (γ: 0 → 1),
not progress toward π: by construction its intermediate targets are π_t ≠ π, so only its
final point is a draw from π. It looks "behind" until step ~500 for that reason alone.
RL and GFlowNet target π at every step.

## Methodology notes, including two things that went wrong

1. **Evaluation was perturbing training.** Checkpoint evaluation drew samples from the
   generator that also drove training, so a checkpointed run did not follow the same
   trajectory as an unmeasured one (RL at lr = 0.2 gave TV 0.467 measured against 0.511
   unmeasured). Fixed by giving every sampler a separate evaluation stream;
   `tests/test_reproducibility.py` now asserts that a run evaluated at every step ends
   exactly where the unevaluated run ends. **All numbers here are post-fix.**
2. **Seed replicates were added after the first sweep**, not registered in advance. The
   first single-seed sweep put RL and GFlowNet within noise of each other on mean reward
   and the ordering flipped between runs, which is not a basis for an ordering claim. The
   selection rule was not changed — still mean reward — and the grids were not changed;
   only the number of seeds. This is disclosed because it is a post-hoc protocol change,
   even though it makes the comparison harder to pass, not easier.
3. **Plug-in TV is floored.** With 20000 draws over 32768 states, exact iid samples from π
   score a plug-in TV of 0.122. Every sampled TV is read against that floor; the exact,
   enumerated TV is the primary number. `tests/test_metrics.py` checks plug-in TV falls
   monotonically with n (0.266 → 0.070 over n = 1000 → 64000).
4. **Constant step sizes do not converge, they orbit.** At lr = 0.05 both learned samplers
   plateau near TV = 0.07 on the zero-reward target and go no lower however long they run
   — ordinary constant-step-size SGD noise. The correctness gate therefore runs at
   lr = 0.01 over 4000 steps, where the iterates settle. This also bounds how close either
   sampler could get to π within the main run's budget.
5. **SMC's ESS barely moves**, so its grid is nearly flat: all six thresholds give mean
   reward within 0.006 and TV within 0.009 of each other, and the selected threshold (0.9)
   is not meaningfully better than the others. Per-step ESS is in `ess.csv`. The annealing
   schedule is gentle enough (600 steps from γ = 0 to 1) that weights never degenerate
   badly, which is why the resampling threshold hardly matters.

## Files

| File | Contents |
|---|---|
| `metrics.csv` | every sampler × configuration × seed × checkpoint |
| `selection.csv` | final-step metrics for all 90 runs, with the selected flag |
| `reference.csv` | E_π[r], E_p[r], π's coverage, basin mass, the iid TV floor, logZ |
| `ess.csv` | SMC's normalized ESS per annealing step |
| `run_log.txt` | console output of the last end-to-end run |
| `pi_<hash>.npz` | cached exact π, keyed by a hash of the target-defining config (gitignored) |
