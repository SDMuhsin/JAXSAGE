#!/bin/bash
# Runs every example and prints its report. Exit code: the number of examples that failed or did not
# accelerate.
#   examples/run_all.sh            CPU (JAX_PLATFORMS=cpu, CUDA hidden from torch)
#   GPU=0 examples/run_all.sh      every example on CUDA device 0, torch and JAX
# JAXSAGE_EXAMPLE_STEPS=20 shortens every run.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
if [ -n "$GPU" ]; then
    export CUDA_VISIBLE_DEVICES=$GPU JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false JAXSAGE_EXAMPLE_DEVICE=cuda
else
    export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
fi
fail=0
for f in 0*.py; do
    out=$($PY "$f" 2>&1); rc=$?
    echo "$out"
    if [ $rc -ne 0 ]; then echo "!! $f exit code $rc"; fail=$((fail + 1)); fi
    echo
done
echo "run_all: $fail example(s) failed or fell back"
exit $fail
