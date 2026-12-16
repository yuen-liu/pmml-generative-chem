#!/usr/bin/env bash
# Full negative-control pipeline. Every stage is idempotent and checkpointed, so this can be
# re-run after an interruption and will pick up where it stopped.
#
#   tmux new -s negctrl -d 'bash negctrl/run_all.sh'
#   tmux attach -t negctrl
# No `set -u`: conda's own MKL activation script references unbound variables and would abort.
set -eo pipefail

source /home/bridget/miniconda3/etc/profile.d/conda.sh
conda activate drugflow
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"   # required: see negctrl/README.md
# Required on this 24 GB card, with --batch-size 25 below: generation OOMs at batch 100 on the
# larger pockets, and as much of the shortfall is fragmentation as is genuine demand.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$(dirname "$0")"
RUNS=/home/bridget/drugflow/runs/negctrl
LOG=$RUNS/run_all.log
mkdir -p "$RUNS"
POCKETS=(14gs 1umd 3kc1 4g3d 4tos 5w2g)

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

# Both arms of the control: exhaustiveness 8 is the gate (the setting stage 3 uses), 32 measures
# how much search bias the default carries. 360 runs each, against stage 3's 10,800.
say "=== stage 1a: native-ligand positive control, exhaustiveness 8 (the gate) ==="
python dock_natives.py --seeds 10 --exhaustiveness 8 --jobs 44 2>&1 | tee -a "$LOG"

say "=== stage 1b: native-ligand positive control, exhaustiveness 32 (search-bias arm) ==="
python dock_natives.py --seeds 10 --exhaustiveness 32 --jobs 44 2>&1 | tee -a "$LOG"

say "=== stage 2: generation, 300 molecules x 6 pockets ==="
python generate_all.py --n-samples 300 --batch-size 25 2>&1 | tee -a "$LOG"

say "=== stage 3: docking, full 6x6 matrix (10,800 runs) ==="
python dock.py --sources "${POCKETS[@]}" --targets "${POCKETS[@]}" \
  --jobs 44 --shard-size 25 \
  --out-csv "$RUNS/dock/docking_results.csv" 2>&1 | tee -a "$LOG"

say "=== done. results: $RUNS/dock/docking_results.csv and $RUNS/dock/natives.csv ==="
