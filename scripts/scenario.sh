#!/usr/bin/env bash
set -eu
# The simulator client's Python (AirSim 1.8.1, CARLA client): SIM_PYTHON, or the carlaAir conda environment.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec env -u PYTHONHOME -u LD_LIBRARY_PATH \
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src" \
  "${SIM_PYTHON:-$HOME/miniconda3/envs/carlaAir/bin/python}" -B scripts/scenario.py "$@"
