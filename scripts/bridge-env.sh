#!/usr/bin/env bash
# The execution bridge's environment, .venv-execution: the system Python 3.10 with its NumPy, the AirSim
# client packages without their dependencies, and msgpack 1.0.8's C codec in a separate vendor folder
# that only the bridge's RPC sockets use.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
venv="$root/.venv-execution"
if [ ! -x "$venv/bin/python" ]; then
  /usr/bin/python3 -m venv --system-site-packages "$venv"
fi
"$venv/bin/python" -m pip install --no-deps -r "$root/configs/bridge-env.txt"
vendor="$venv/vendor/msgpack-c"
if [ ! -f "$vendor/msgpack/__init__.py" ]; then
  "$venv/bin/python" -m pip install --only-binary=:all: --no-deps --no-compile --target "$vendor" 'msgpack==1.0.8'
fi
PYTHONPATH="$root/src" PYTHONNOUSERSITE=1 "$venv/bin/python" -B -c \
  'from uav_nav.bridge import install_fast_rpc_codec; fast=install_fast_rpc_codec(); print("bridge RPC codec", fast.__version__, fast.Unpacker.__module__)'
