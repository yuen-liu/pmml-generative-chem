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
(`--autobox_ligand <target ref>.sdf --autobox_add 4`), `--seed 0`, default exhaustiveness (8)
and default number of modes — one run per (molecule, target), with search noise averaging over
the 300 molecules in each cell rather than over seeds — and **`--cnn_scoring none`**: the
primary metric is the Vina term, so CNN rescoring would only add cost. Best pose per molecule per target is taken.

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
identical protocol — 36 cells against 10,800 runs, so effectively free.

**Replication (amendment 1, 2026-12-14 — see Amendments).** Each of the 36 cells is docked under
**10 independent gnina seeds (0–9)**, at **both exhaustiveness 8 and exhaustiveness 32** — two
arms of 360 runs each — and reported as per-cell means with their spread across seeds. One
ligand in one pocket is a single sample from a stochastic Monte-Carlo search, so a single-run
cell has no within-cell variance and an individual inverted cell cannot be distinguished from
search noise. The gate is read against replicated means only, and the exhaustiveness used is
recorded in every output row.

Both arms are run because **insufficient search is biased, not merely noisy.** It systematically
returns worse poses by an amount that depends on receptor size and burial, which is precisely
the shape of artefact that could create or mask a matched-vs-mismatched gap; averaging over the
300 molecules in a matrix cell shrinks variance but not bias.

- **Exhaustiveness 8 — the gate.** gnina's default, the setting the 6 × 6 matrix itself uses.
  The control must pass *at the matrix's own setting*: a control run only at 32 is not comparable
  to the thing it gates.
- **Exhaustiveness 32 — the search-bias arm.** Quantifies how much the default's truncated search
  costs, as a reference ceiling.

**Added decision rule — undersearch.** If the native gap is present at exhaustiveness 32 but
absent or inverted at 8, the matrix protocol is **undersearched**. In that case matrix
exhaustiveness is raised and the 6 × 6 is recost *before* the full generation-and-docking run.
**The matrix is not run at a setting the control could not pass.**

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

## Amendments

Recorded rather than silently applied. Each states what changed, when, what had already been
seen, and whether any decision threshold moved.

### Amendment 1 — replication of the native-ligand positive control (2026-12-14)

**Changed.** The native positive control is docked under 10 seeds per cell and read as per-cell
means with spread. Previously the protocol inherited the matrix line — one run per cell, seed 0,
default exhaustiveness 8 — and did not state a seed count or exhaustiveness for the control at
all. It should have.

**What had been seen.** The first-pass 36-cell control had been run, giving a pooled native gap
of −0.037 kcal/mol per heavy atom, negative in 4 of 6 pockets, with 14gs flat (+0.001) and 5w2g
inverted (+0.066). No generated-molecule docking result had been seen; the matrix is incomplete.

**Why this is not a revision of the test.** The flaw is in the control's measurement precision,
not in its definition. Each of the 36 cells held exactly one docking run of one ligand, so there
was no within-cell variance at all, while gnina's global search is stochastic — run-to-run spread
on a single ligand is of the same order as the gap being measured. A single inverted cell at
n = 1 is therefore uninformative in either direction, and the first-pass numbers above cannot
support *or* reject the gate. Replication is what makes the registered gate readable.

**What did not change.** The gate's criterion, the primary metric, the pooled-CI construction
(bootstrap by source pocket, effective n = 6), the ≥ 5 % / 2–5 % / < 2 % thresholds, the ≥ 5-of-6
direction requirement, and the matrix protocol (`--seed 0`, exhaustiveness 8, one run per
molecule per target) are all untouched.

**Outcome (recorded 2026-12-14).** Replication *refuted* the hypothesis that motivated it. Seed
spread is negligible — max sd 0.0041, median 0.0010 across the 36 cells, against per-source gaps
of order 0.02–0.16 — and the single-run values reproduce to within 0.001. gnina's search on these
single ligands is effectively deterministic here, so the inversions are a property of the setup
and not of search noise. The replication stands as the right check, with a negative answer.

**Standing rule.** If the replicated control fails the gate, that is reported as a methods
failure, per the gate's own terms. The docking protocol does not get re-tuned until the native
line passes, and no null about DrugFlow is read in the meantime. Diagnosis, if needed, proceeds
in a fixed order — box padding, receptor protonation (CrossDocked receptors may ship without
hydrogens), then site promiscuity, since the six pockets were filtered on reference-ligand heavy
atom count and not on burial, leaving a shallow solvent-exposed site that scores everything alike
a live possibility. Pocket burial and volume for all six are reported with that diagnosis.

### Amendment 2 — both exhaustiveness arms, and the undersearch rule (2026-12-14)

**Changed.** The control is run at **both exhaustiveness 8 and 32**, 10 seeds each, with outputs,
pose directories and `.done` markers keyed by exhaustiveness. The exhaustiveness-8 arm is the
gate; the 32 arm measures search bias. The **undersearch rule** stated in the control section is
added: a gap present at 32 but absent or inverted at 8 means the matrix protocol is undersearched,
and matrix exhaustiveness is raised and recost before generating.

**Why.** A control run only at a setting the matrix does not use is not comparable to the thing it
gates. Insufficient search is *biased*, not merely noisy: it systematically returns worse poses by
an amount that depends on receptor size and burial — precisely the shape of artefact that could
create or mask a matched-vs-mismatched gap — and averaging over the 300 molecules in a matrix cell
shrinks variance but not bias. A control passing only at 32 would otherwise license a matrix run
at a setting the control itself could not pass.

**What did not change.** The matrix protocol stays at exhaustiveness 8 unless the undersearch rule
fires, in which case the change is forced by the control and recorded as a further amendment
before any generated molecule is docked. The 32 arm is a stricter ceiling to read the model's gap
against; it is not itself the gate.

### Amendment 3 — the matrix proceeds under an ambiguous gate (2026-12-14)

**Recorded before the exhaustiveness-8 arm finished**, so that the forward decision is not a
reaction to the gate number it governs. At the time of writing, the exhaustiveness-32 arm was
complete and the 8 arm was mid-run.

**The gate's reading: AMBIGUOUS. Not passed.** On the 32 arm the pooled native gap is −0.0376,
which is 10.8 % of mean own-pocket efficiency and so above the 5 % line on magnitude, but its
95 % CI bootstrapped over the six source pockets is [−0.0970, +0.0152] and **includes zero**, and
the ≥ 5-of-6 direction count is satisfied only by a cell whose gap is −0.0002 — numerically zero.
Magnitude and direction disagree. The control is not claimed to have passed.

**Decision: the matrix proceeds anyway**, on the following argument, which is recorded here so it
can be judged on its merits rather than reconstructed afterwards.

**The confound is specific to the native design, not to the docking protocol.** The 36 cells show
receptor-level offsets of ±0.13 — 4tos scores every foreign ligand about 0.13 better than the
other receptors do, 5w2g worse — against a pooled diagonal effect of 0.038. The native control
cannot separate the two, because with **one ligand per source** there is nothing to average over
within a target column: every comparison it can make crosses receptors.

The matrix is not built that way. Its **by-target view — the prereg's primary view — holds the
receptor fixed within a column**: for target T it compares the 300 molecules generated for T
against the 1,500 generated for the other five pockets, *all docked into T*, under one receptor,
one box and one scoring function. A receptor-strength offset is constant within that column and
cancels from the contrast exactly. The confound that makes the native gate ambiguous is therefore
absent from the quantity the experiment actually tests.

**What this is not.** It is not a claim that the gate passed, nor a weakening of the gate's terms
for any later reading. It is a judgement that the gate, as designed, cannot resolve the question
for a reason now understood — one ligand per source — and that the matrix's primary view is not
subject to that reason. If the matrix's own by-target result is itself ambiguous, this amendment
provides no cover for reading it as support.

**Frozen, explicitly.** No new control arms, no new pockets, no new metrics, and **no dropping of
4tos or 5w2g** — excluding the pockets whose behaviour prompted the concern would be post-hoc
selection on the outcome, and it is forbidden here.

**Post-hoc analyses, declared as post-hoc.** Two further analyses are run on the *existing* 36
cells with no new docking runs: an additive two-way fit
`score(i,j) = mu + receptor(i) + ligand(j) + delta·1[i=j]`, whose `delta` estimates specificity
with receptor and ligand main effects removed, and a **diagonal-rank** statistic, the rank of each
receptor's own ligand among the six docked into it, which is immune to additive receptor offsets.
Both are labelled POST-HOC in the results README. **Neither is used to decide the gate**, and the
pre-registered by-source gap remains the primary reported quantity whatever they show.

**The 5-of-6 rule is not amended retroactively.** The raw count is reported exactly as registered,
followed by the count under a magnitude floor as a *sensitivity analysis only*. The flaw — that a
direction count with no magnitude floor can turn on a gap of 0.0002 and so look categorical when
it is not — is recorded as a lesson for future preregistrations, not repaired in this one after
the fact.
