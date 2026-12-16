#!/usr/bin/env bash
# One command, end to end: gates, sweep, figure. CPU only, a few minutes.
#   ./toy/run_toy.sh            (from the repository root)
# Set up once:
#   python -m venv toy/.venv
#   toy/.venv/bin/pip install -r toy/requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"

echo "== tests (exact pi, zero-reward recovery, metrics, reproducibility) =="
$PY -m pytest tests -q          # the zero-reward gate: no result is trusted until this passes

echo
echo "== budgeted sweep: 3 samplers x 6 configurations x 5 seeds, selected by mean reward =="
$PY -m toybench.runner "$@"

echo
echo "== figure =="
$PY -m toybench.plotting
