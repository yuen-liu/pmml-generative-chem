# Pre-registration — DrugFlow pocket-conditioning negative control

Experiment #1: does the public DrugFlow checkpoint use the pocket it is conditioned on?
Inference only, no finetuning. Written and committed **before any generation run**. The pockets,
the docking protocol, the metric and the decision rule below are fixed here. Nothing may be
revised after a number is seen — if the gap is absent, the absence is the result.

## What is being tested

The proposal's premise is that pocket-conditioned generative models can be studied for
*compositional* generalisation across pocket parts. That presupposes something more basic:
**that the model conditions on the pocket at all.** If molecules generated for pocket Q dock as
well into pocket P as molecules generated for P, the conditioning signal is weak or ignored, the
model is effectively an unconditional prior over drug-like molecules, and no part-structured
claim about it can mean anything.

### What Neeser et al. actually report, and what we are not claiming

Neeser et al. 2026, JCIM 66:14391 generate molecules for their intended pocket and then re-dock
each molecule into its intended pocket and into mismatched pockets from the CrossDocked test
set. **Conditioning is fixed at generation time; only the docking target is swapped.** This
experiment follows that design.

Their widely quoted **15–23% is not the size of the matched-mismatched gap.** It is the
*reduction in* that gap shown by preference-aligned models relative to the baseline model's own
gap, in three of four cases, with the fourth showing no change. **We are measuring the baseline
gap itself, which they do not report as a headline number. Nothing here reproduces, confirms or
contradicts their 15–23%, and no claim to that effect may be written into the results.** Their
work enters this prereg only as the source of the design and of the primary metric.

## The six pockets

From the **CrossDocked test split** shipped inside `processed_crossdocked.zip` (Zenodo
14919171), which contains paired receptor PDB and reference-ligand SDF files for all 100 test
pockets — the same split the model was evaluated on, and held out from its training.

Selection is mechanical and fixed before any score exists: keep pockets whose reference ligand
parses in RDKit and has **20–45 heavy atoms** (59 of 100 qualify), sort by filename, and take
**six evenly spaced indices** (0, 12, 23, 35, 46, 58) across that sorted list. Filename order is
PDB-code order and so is unrelated to anything biological or to any score; even spacing avoids
clustering on near-duplicate entries. The size filter keeps per-heavy-atom efficiency
comparable across targets and excludes both fragments (minimum in the split is 6 heavy atoms)
and outsized ligands (maximum is 57).

| # | PDB | Reference ligand heavy atoms | Pocket residues |
|---|---|---|---|
| 1 | 14gs | 22 | 32 |
| 2 | 1umd | 26 | 68 |
| 3 | 3kc1 | 21 | 37 |
| 4 | 4g3d | 27 | 63 |
| 5 | 4tos | 42 | 63 |
| 6 | 5w2g | 27 | 51 |

Full filenames are resolved by `negctrl/select_pockets.py`, which reproduces this table.

## Design: generate once, dock everywhere

**Generation.** Public `drugflow.ckpt`, `src/generate.py`, default sampling settings, molecule
size sampled by the model, seed 0. **N = 300 molecules per pocket**, 1800 in total. Each
molecule's conditioning pocket — its *intended* pocket — is fixed here and never changes.

**Docking.** Every generated molecule is re-docked into **all six pockets**, including its own:
a full 6 × 6 matrix, 10,800 docking runs. Re-docking is required because DrugFlow emits each
molecule in its own pocket's coordinate frame, so mismatched coordinates are meaningless in
another receptor. Crucially, **every cell of the matrix is docked by the identical procedure**,
including the diagonal — molecules get no credit for arriving pre-posed in their intended
pocket.

gnina v1.1, box auto-set from the receiving pocket's own reference ligand
(`--autobox_ligand <target ref>.sdf --autobox_add 4`), `--seed 0`, default exhaustiveness and
number of modes, and **`--cnn_scoring none`**: the primary metric is the Vina term, so CNN
rescoring would only add cost. Best pose per molecule per target is taken.

The bundled all-in-one evaluator is deliberately not used for this. Generation runs on the GPU
(~1.25 GPU-hours for 1800 molecules); docking is distributed across the 48 CPU cores.

One generation run yields every pairwise comparison, so the matrix also supports **two
independent views** of the same effect, both reported:

- **By target (receptor held fixed, provenance varied)** — for target T, molecules intended for
  T against molecules intended for the other five, all docked into T. This controls for the fact
  that some receptors are simply easier to dock into. **This is the primary view.**
- **By source (molecule set held fixed, target varied)** — for molecules intended for P, their
  score in P against their score in the other five. This controls for the fact that some
  generated sets are simply better molecules.

An effect that appears in one view but not the other is diagnostic, not noise, and will be
reported as such.

## Metric and primary quantity

**Vina efficiency**, the per-heavy-atom Vina score in kcal/mol per heavy atom — Neeser et al.'s
headline metric, and preferred here over raw Vina score because raw score scales with molecule
size and the six reference ligands differ in size by a factor of two. Computed as gnina's Vina
affinity for the best pose divided by the molecule's RDKit heavy-atom count. **Lower (more
negative) is better.**

For receiving target T:

    gap_T = mean_efficiency(intended for T) - mean_efficiency(intended elsewhere)

**A model that uses its conditioning gives a negative gap** (intended molecules score better in
their own pocket). The sign convention is stated here explicitly because the metric's own "good"
direction is also negative, and a sign slip would invert the conclusion.

Pooled gap = mean of the six per-target gaps. Raw Vina score is recorded alongside as a
secondary, descriptive quantity.

## Uncertainty: the effective n is six, not 1800

**The molecule-level CI is not the inferential basis for the pooled claim, and is not permitted
to be used as one.** The 6 × 6 matrix reuses the *same* 300 molecules across each row, and
molecules generated for one pocket are not independent of each other — they come from one
sampling run against one conditioning input. Treating 1800 molecule-level observations as
independent would produce a CI that excludes zero almost regardless of the truth, making the
"CI excludes zero" criterion vacuous and silently loading the entire decision onto the 5%
threshold.

Therefore, fixed in advance:

- **The pooled gap is bootstrapped by source pocket** — resample the six source pockets with
  replacement (equivalently, cluster standard errors on source pocket), 10,000 resamples.
  **Effective n = 6.** The resulting CI will be wide; that width is the honest state of the
  evidence at six pockets, not a defect to be narrowed.
- **The six per-target gaps are reported individually, always, alongside the pooled number** —
  as a table and in the figure. The pooled value never appears without them. Consistency of sign
  across the six is as much a part of the result as the pooled magnitude, which is why the
  decision rule requires ≥ 5 of 6 to agree in direction.
- Per-target molecule-level bootstrap CIs are still computed and reported, but **labelled as
  within-pocket precision only** — they describe spread among that pocket's molecules and say
  nothing about generalisation across pockets.

## Positive control: the native ligand, and when a null may not be read

Each pocket's own crystallographic reference ligand is docked into all six pockets under the
identical protocol — 36 runs against 10,800, so effectively free.

These are the ligands that genuinely belong to their pockets, so **the native ligands should
show the largest intended-vs-mismatched gap in the experiment.** This is registered as a
**gating check, not a descriptive extra**:

> If the native reference ligands do not show a clear negative gap, the docking setup is wrong —
> wrong box, wrong protonation, wrong pose handling — rather than the model being unconditioned.
> **In that case no null result about DrugFlow may be read from this experiment at all.** The
> finding is then a methods failure, it will be reported as a methods failure, and the docking
> protocol has to be fixed and the whole matrix rerun before any claim about conditioning is
> made.

This makes the native-ligand gap the ceiling the model's gap is read against, and the figure's
reference line — the role π's own 6/6 coverage plays in the toy benchmark.

## The prediction

**Molecules dock better into the pocket they were generated for than into pockets they were not:
a clearly non-zero, negative pooled gap.**

Decided in advance, with a grey zone declared rather than discovered:

Every "CI" below means the 95% interval **bootstrapped by source pocket, effective n = 6**,
never the molecule-level interval.

- **Supported** — pooled gap is negative, its CI excludes zero, and its magnitude is **≥ 5%**
  of the mean intended-pocket efficiency, with the gap negative in **≥ 5 of 6** targets.
- **Ambiguous** — CI excludes zero but magnitude is between 2% and 5%, or the direction is
  inconsistent across targets. Reported as weak conditioning, not as support.
- **Null** — the CI includes zero, or the magnitude is **< 2%**.

All three readings are conditional on the native-ligand positive control passing. If it does
not, none of them applies.

### If the result is null

**A null is not a tuning problem to be worked around.** If the gap is near zero, the honest
reading is that this checkpoint largely ignores its pocket conditioning, and **the
part-structured premise of the whole proposal needs rethinking before any finetuning experiment
is run.** That will be stated plainly in those terms. It will not be rescued by switching
docking programs, re-picking pockets, raising N, moving to CNN or raw Vina score, or restricting
to a subset that behaves. Any variant run afterwards is exploratory and will be labelled as
such, and the registered result stands as the result.

A null would also not be a claim that DrugFlow generates bad molecules. A model can generate
excellent molecules while ignoring the pocket; that is exactly what this control exists to
detect, and the diversity baselines below would still stand.

## Baseline diversity (descriptive, no prediction)

Recorded on each pocket's intended-pocket generation run — the pre-finetuning reference line
every later result is measured against:

- unique fraction (canonical SMILES, after sanitisation)
- count and fraction of distinct Bemis–Murcko scaffolds
- mean and full distribution of pairwise Tanimoto distance (ECFP4, radius 2, 2048 bits)

No prediction is registered. These exist so a later diversity collapse has a fixed number to be
measured against, on the same pockets with the same code.

**Validity** (RDKit sanitisation, PoseBusters intramolecular checks) is a property of generation
alone and is recorded per pocket as a descriptive baseline. It has no matched/mismatched
contrast in this design: conditioning is fixed at generation, so the same 300 molecules appear
in every cell of their row. Receptor-dependent failures — clash with the receptor, and molecules
gnina cannot place in the box at all — do vary across the matrix and are reported per cell,
including the failure count, so that a gap cannot be an artefact of dropped molecules.

## Known limitations, recorded before the result

- **Six targets is a small sample**, and the pooled CI is over six units.
- **Docking score is a weak proxy for binding**, and the Vina function correlates with size and
  lipophilicity; per-heavy-atom normalisation reduces but does not remove this.
- **CrossDocked pockets are diverse**, so this measures whether conditioning separates unrelated
  pockets — the easiest version of the question. Failure here would be a strong null; success
  would not establish the finer, within-family resolution the proposal ultimately needs. The
  kinase/KLIFS version is a planned follow-up, not a substitute.
- **Re-docking discards DrugFlow's generated pose**, so this tests the conditioning of the
  generated *molecule*, not of its geometry. A model that places the right atoms in the wrong
  arrangement would be credited here.
- No deduplication against the training set beyond the split's own held-out status.

## Scope

Public checkpoint, inference only. No finetuning, no preference alignment, no FlexFlow
side-chain sampling, no KLIFS data.
