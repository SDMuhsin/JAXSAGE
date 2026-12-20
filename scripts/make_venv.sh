#!/bin/bash
# Creates a fresh virtual environment and installs the jaxsage wheel into it.
#   make_venv.sh <venv_dir> [cuda]      "cuda" adds the JAX GPU plugins (extra [cuda])
# Uses the newest wheel in dist/. pip resolves torch, jax and numpy from the ranges in the wheel metadata.
# PYTHON_BIN picks the interpreter that creates the venv (default python3; the beta is tested on 3.10).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$1"
EXTRA="${2:-}"
"${PYTHON_BIN:-python3}" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
WHL="$(ls -t "$HERE"/dist/jaxsage-*.whl | head -1)"
if [ "$EXTRA" = "cuda" ]; then
    "$VENV/bin/python" -m pip install "${WHL}[cuda,test]"
else
    "$VENV/bin/python" -m pip install "${WHL}[test]"
fi
"$VENV/bin/python" -m pip list 2>/dev/null | grep -iE '^(jaxsage|torch|jax|jaxlib|numpy|jax-cuda12-plugin|jax-cuda12-pjrt|pytest) '
