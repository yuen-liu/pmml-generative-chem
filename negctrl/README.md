# Negative control — does DrugFlow use its pocket conditioning?

Experiment #1 of the generative-chemistry proposal. Inference only on the public DrugFlow
checkpoint: generate molecules for six CrossDocked test pockets, then re-dock every molecule
into all six and ask whether molecules dock better into the pocket they were generated for.

The prediction and the full protocol were registered in
[`../notes/negctrl_prereg.md`](../notes/negctrl_prereg.md) **before any generation run**.

## Setup

DrugFlow is not vendored here. It lives outside the repo, alongside its checkpoint and data:

```
/home/bridget/drugflow/
  repo/                 LPDI-EPFL/DrugFlow @ ed68416
  repo/checkpoints/     drugflow.ckpt (Zenodo 14919171, 161 MB)
  data/extracted/processed_crossdocked/test/   100 receptor PDB + reference ligand SDF pairs
```

```sh
conda env create -f /home/bridget/drugflow/repo/environment.yaml -n drugflow
conda activate drugflow
wget https://github.com/gnina/gnina/releases/download/v1.1/gnina -O $CONDA_PREFIX/bin/gnina
chmod +x $CONDA_PREFIX/bin/gnina
```

The dataset zip is 1.26 GB; only `test/` and `test.pt` are extracted, not the 2.5 GB `train.pt`.
Zenodo serves these to `wget` but answered `curl` with HTTP 403 ("unusual traffic") from this
host, so use `wget`.

## Four fixes the upstream instructions do not mention

All four are reproducibility-relevant: without the first two nothing runs at all.

1. **`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib` is mandatory on every run.** Otherwise
   matplotlib loads the system `libstdc++`, which lacks `CXXABI_1.3.15`, and every entry point
   dies during import — the traceback points at matplotlib and looks unrelated to DrugFlow.
2. **`pyarrow` is missing from `environment.yaml`.** `FullEvaluator` builds a ChEMBL ring-system
   lookup that reads parquet, so generation fails at startup with "Unable to find a usable
   engine" before sampling a single molecule. `conda install -c conda-forge pyarrow`.
3. **`setuptools<81`** — `prolif` 2.0.3 imports `pkg_resources`, removed in newer setuptools.
   Only needed for interaction metrics, but it breaks the import chain.
4. **CUDA 12.1 build on a CUDA 12.0 driver works.** This host runs driver 525.125 (CUDA 12.0)
   against `pytorch=2.2.1=*cuda12.1*`; CUDA minor-version compatibility covers it. Verified with
   a real GPU matmul, not just `torch.cuda.is_available()`. No driver upgrade needed.
5. **`export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `--batch-size 25` for
   generation on this 24 GB card.** At `--batch-size 100` generation OOMs partway through the
   six pockets: `dynamics_hetero._forward` builds a dense pairwise `edge_logits` tensor and
   symmetrises it with `edge_logits.transpose(0, 1)`, which allocates a second full copy — a
   6.92 GiB request that failed with 2.31 GiB free and ~6.87 GiB reserved-but-unallocated, i.e.
   as much fragmentation as shortfall. Pocket size drives the edge count, so the pocket that
   OOMs is not the first one tried: 14gs completed at batch 100 and 1umd (68 pocket residues
   against 14gs's 32) died. Both settings are applied by `run_all.sh`; they are recorded here
   because a rerun without them does not reproduce, it crashes.

A fifth, non-fatal note: conda reports dependency conflicts for `prody 2.4.0` (it pins
`biopython<=1.79` and `numpy<1.24` against the env's 1.83 / 1.26.4). This comes from upstream's
own spec and has not caused a failure in anything exercised so far.

**Do not create the conda environment as a background job.** Two attempts here were killed
mid-extraction, which left a corrupted `pytorch` package and a stale `libstdc++` in the conda
package cache; both surfaced later as confusing, misattributed errors. Build it in the
foreground.

## A reproducibility hazard, not just a fixed bug

`dock_natives.py` keys its output CSV, pose directory and `.done` markers by exhaustiveness
(`natives_replicated_exh08.csv`, `_natives_rep_exh08/`, ...). This is load-bearing, not tidiness.

The control runs two arms at different `--exhaustiveness` (8, the matrix's own setting and the
gate; 32, to measure search bias). An earlier version of the script wrote all arms to one
directory with filenames keyed only by `{source}__{target}__seed{N}.sdf`. Because every stage
here resumes by checking for a `.done` marker, launching the exhaustiveness-8 arm after the 32
arm would have found those markers, skipped every run, and **reported the exhaustiveness-32
poses as the exhaustiveness-8 gate result** -- silently, with no error and no missing file, and
with the correct value of 8 written into the CSV's own `exhaustiveness` column, because that
column records the argument rather than the setting the poses were produced under.

The general hazard: *checkpoint markers must be keyed by every parameter that changes the
output.* Any new run parameter needs the same treatment, or resumption quietly serves stale
results from a different configuration. Nothing else in this pipeline varies a docking parameter
across runs of the same stage, so this is currently the only place it bites.

## This machine

No Docker (not installed, no socket, no daemon, account not in a `docker` group), no
Singularity/Apptainer/podman, and `sbatch`/`squeue` are present but the Slurm controller is
unreachable. So `igashov/drugflow:0.0.3` was never an option and there is no cluster to submit
to: one workstation, one RTX 3090 (24 GB), 48 cores, 251 GB RAM.

Measured throughput: ~2.5 s per molecule on the GPU without docking, ~6 s with the bundled
serial evaluator. Generation and docking are therefore split — GPU for sampling, the 48 cores
for docking — and the all-in-one evaluator path is not used.

## Pockets

`select_pockets.py` reproduces the six-pocket table in the prereg and writes `pockets.csv`.

```sh
python negctrl/select_pockets.py
```

| PDB | Ref ligand heavy atoms | Pocket residues |
|---|---|---|
| 14gs | 22 | 32 |
| 1umd | 26 | 68 |
| 3kc1 | 21 | 37 |
| 4g3d | 27 | 63 |
| 4tos | 42 | 63 |
| 5w2g | 27 | 51 |
