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

cd "$(dirname "$0")"
RUNS=/home/bridget/drugflow/runs/negctrl
LOG=$RUNS/run_all.log
mkdir -p "$RUNS"
POCKETS=(14gs 1umd 3kc1 4g3d 4tos 5w2g)

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== stage 1: native-ligand positive control (36 runs) ==="
python dock_natives.py 2>&1 | tee -a "$LOG"

say "=== stage 2: generation, 300 molecules x 6 pockets ==="
python generate_all.py --n-samples 300 --batch-size 100 2>&1 | tee -a "$LOG"

say "=== stage 3: docking, full 6x6 matrix (10,800 runs) ==="
python dock.py --sources "${POCKETS[@]}" --targets "${POCKETS[@]}" \
  --jobs 44 --shard-size 25 \
  --out-csv "$RUNS/dock/docking_results.csv" 2>&1 | tee -a "$LOG"

say "=== done. results: $RUNS/dock/docking_results.csv and $RUNS/dock/natives.csv ==="
