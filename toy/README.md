# Toy benchmark: can a sampler hit the tilted conditional exactly?

A synthetic benchmark where the target distribution is enumerable, built to test one
claim: that reward-maximizing finetuning collapses onto a few high-reward modes **even
when a KL penalty to the prior makes the tilted conditional the exact optimum of its own
objective** — i.e. that the collapse is an optimization and finite-sample phenomenon, not
a property of the objective.

Given a prior `p(x|c)` and a reward `r(x) = λ_b·r_b(x,c) + λ_s·r_s(x)`, the target is

    π(x|c) ∝ p(x|c) · exp(r(x)/β)

Here |X| = 8^5 = 32768, so π is enumerated and normalized exactly and **every metric is
measured against the true π, never against a sample estimate of it.**

The prediction, the equal per-sampler budget and the selection rule were registered in
[`../notes/toy_prereg.md`](../notes/toy_prereg.md) before any sampler was written.
What reproduced and what did not is in [`results/README.md`](results/README.md).

## Running it

```sh
python -m venv toy/.venv
toy/.venv/bin/pip install -r toy/requirements.txt
./toy/run_toy.sh                 # tests, sweep, figure — CPU only, a few minutes
```

`run_toy.sh` runs the test suite first, including the zero-reward gate: no result here is
trusted until every sampler is shown to recover π when r ≡ 0.

## What is in it

| File | Role |
|---|---|
| `configs/default.toml` | every hyperparameter; nothing numeric lives in the code |
| `toybench/space.py` | the F × V tuple space, index arithmetic, prefix bookkeeping |
| `toybench/prior.py` | the analytic first-order Markov autoregressive prior |
| `toybench/reward.py` | the smooth term, the K planted modes, the basins |
| `toybench/target.py` | exact π, logZ, cached ground truth |
| `toybench/samplers/policy.py` | the tabular full-prefix policy shared by RL and GFlowNet |
| `toybench/samplers/{rl,gfn,smc}.py` | the three samplers behind one interface |
| `toybench/metrics.py` | TV (exact and plug-in, with SE), mode coverage, mean reward, ESS |
| `toybench/runner.py` | the budgeted sweep and all CSV output |
| `toybench/plotting.py` | the figure |
| `tests/` | exact π, zero-reward recovery, TV vs n, reproducibility |

## The setup

**Space.** A "molecule" is 5 fragment slots over a vocabulary of 8, so |X| = 32768.

**Prior.** A first-order Markov autoregressive chain, `p(x_f | x_{f-1}) = softmax(a[f] +
W[x_{f-1}])`, parameters fixed by seed. Coupled between adjacent slots — not factorized,
so the samplers have something to model — but normalized in closed form at every step.

**Reward.** `r_s` is a smooth additive per-fragment cost with no modes of its own.
`r_b(x) = max_k decay^{hamming(x, m_k)}` plants K = 6 references at pairwise Hamming
distance ≥ 4 of 5, so the radius-1 basins are disjoint with a two-slot margin.

The references are **stratified across the prior's log-probability** (30th–70th
percentile), and β was then set once, against the exact π and before any sampler existed,
so that π places ~69% of its mass inside the union of basins. This is what makes the claim
testable rather than decorative: π itself covers all six modes, so coverage has full
headroom, while the 8× spread of π's mass across basins gives collapse a predictable
direction — onto the prior-easy basins.

**Samplers**, one interface, all three working in flat state indices with `log p` and `r`
as table lookups:

- **RL** — REINFORCE on `E_q[r] − β·KL(q‖p)`, whose exact maximizer is π. The KL here is
  the true trajectory-level KL, available in closed form; in a real diffusion model it is
  intractable and applied per denoising step instead, which is only a bound. Making it
  exact is what the toy setting buys: collapse cannot be blamed on a loose KL surrogate.
- **GFlowNet** — trajectory balance with terminating reward `R(x) = p(x)·exp(r(x)/β)`, so
  the TB fixed point is also exactly π. The backward policy is identically 1 and is not
  parameterized; the construction graph is a tree over prefixes.
- **SMC** — the prior as proposal, the exponential tilt as the weighting term, resampling
  below an ESS threshold, annealed over temperature (`γ: 0 → 1`). Annealing over
  temperature rather than over slots is the toy analogue of the real sampler's schedule:
  the twisted diffusion sampler (Wu et al. 2023, NeurIPS) reweights along the
  reverse-diffusion trajectory, i.e. over **noise level**. A slot-by-slot sequence would
  be the analogue of an autoregressive decoder, which is not the sampler this project uses.

Both learned policies are **tabular over full prefixes** (4681 contexts × 8 logits), a
family that contains π exactly. Neither sampler can be excused by too small a
parameterization: any gap to π is optimization or finite-sample.

## Metrics

All against the exact π.

- **Exact TV** — `½Σ|q(x) − π(x)|` over the enumerated q. No estimator noise.
- **Plug-in TV** — the same quantity from n draws, with a bootstrap SE. Biased upward by
  O(√(|X|/n)), so it is read against the **floor**: the plug-in TV that exact iid draws
  from π achieve at the same n. SMC's q is its particle set rather than a parametric
  model, so the floor is the only fair reference for it.
- **Mode coverage** — the fraction of the K planted modes whose basin receives ≥ 1% of q's
  mass, with π's own coverage (6/6) as the ceiling.
- **Mean reward** — `E_q[r]`, the metric collapse inflates, with `E_π[r]` as reference.
- **ESS** — SMC's normalized effective sample size, per annealing step, in `results/ess.csv`.

## Scope

Synthetic only: no real molecules, no docking, no pretrained checkpoints, no GPU. The real
pipeline (CrossDocked, KLIFS, diffusion models) is deliberately not scaffolded here.
