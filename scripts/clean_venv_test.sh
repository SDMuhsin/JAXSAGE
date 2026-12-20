#!/bin/bash
# Installs the wheel from dist/ into a fresh virtual environment and runs the repository tests with it,
# from a working directory outside the repository.
#
#   clean_venv_test.sh <workdir> cpu               # CPU only (CUDA hidden, JAX_PLATFORMS=cpu)
#   clean_venv_test.sh <workdir> gpu [gpu_index]   # CUDA device gpu_index (default 0), JAX_PLATFORMS=cuda
# The script sits in a directory one level below the repository root (scripts/) and uses dist/ and tests/
# of that root. It needs make_venv.sh from its own directory.
#
# Optional environment: PYTHON_BIN (interpreter used to create the venv, default python3), CORES (a taskset
# core list such as 0-3 to pin the run), KEEP_VENV=1 (reuse <workdir>/venv-<mode> if it exists).
# Output: <workdir>/venv-<mode>/ and the pytest result on stdout; the exit code is pytest's.
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)"
HERE="$(cd "$SELF/.." && pwd)"
WORK="${1:?usage: clean_venv_test.sh <workdir> cpu|gpu [gpu_index]}"
MODE="${2:?usage: clean_venv_test.sh <workdir> cpu|gpu [gpu_index]}"
IDX="${3:-0}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
VENV="$WORK/venv-$MODE"

if [ ! -x "$VENV/bin/python" ] || [ -z "${KEEP_VENV:-}" ]; then
    [ -d "$VENV" ] && rm -r "$VENV"
    if [ "$MODE" = gpu ]; then
        bash "$SELF/make_venv.sh" "$VENV" cuda
    else
        bash "$SELF/make_venv.sh" "$VENV"
    fi
fi

export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ "$MODE" = gpu ]; then
    export CUDA_VISIBLE_DEVICES="$IDX" JAX_PLATFORMS=cuda JAXSAGE_TEST_DEVICE=cuda
else
    export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
fi
PIN=()
[ -n "${CORES:-}" ] && PIN=(taskset -c "$CORES")
cd "$WORK"
"$VENV/bin/python" -c "import jax, torch, jaxsage; print('jaxsage', jaxsage.__version__, 'torch', torch.__version__, 'jax', jax.__version__, jax.devices())"
"${PIN[@]}" "$VENV/bin/python" -m pytest "$HERE/tests" -q -p no:cacheprovider
