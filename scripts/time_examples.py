#!/usr/bin/env python3
"""Runs each example REPS times (default 200 steps) in separate processes and prints the steady-state speed-up
over torch and the first-call time: median and min-max over the repetitions.

usage: time_examples.py <reps> [cpu|cuda]          (run it with the python of the environment under test)
Timings depend on host load and on the other jobs on the machine; treat the output as a rough range."""
import glob
import os
import pathlib
import re
import statistics
import subprocess
import sys

reps = int(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
exdir = str(pathlib.Path(__file__).resolve().parent.parent / "examples")
env = dict(os.environ, JAXSAGE_EXAMPLE_DEVICE=dev, XLA_PYTHON_CLIENT_PREALLOCATE="false")
env.pop("JAXSAGE_EXAMPLE_STEPS", None)
res = {}
for f in sorted(glob.glob(os.path.join(exdir, "0*.py"))):
    name = os.path.basename(f)
    rows = []
    for r in range(reps):
        o = subprocess.run([sys.executable, f], capture_output=True, text=True, env=env, cwd=exdir).stdout
        sp = float(re.search(r"steady-state speedup ([0-9.]+)x", o).group(1))
        tt = float(re.search(r"torch ([0-9.]+) ms/step", o).group(1))
        tj = float(re.search(r"jaxsage ([0-9.]+) ms/step", o).group(1))
        fc = float(re.search(r"first call ([0-9.]+) s", o).group(1))
        rows.append((sp, tt, tj, fc, "accelerated = True" in o))
        print(name, r, rows[-1], flush=True)
    res[name] = rows
print(f"\nSUMMARY device={dev} reps={reps}")
print("example | speedup median [min-max] | torch ms/step | jaxsage ms/step | first call s median [min-max] | all accelerated")
for n, rows in res.items():
    c = lambda i: [x[i] for x in rows]
    print(f"{n} | {statistics.median(c(0)):.2f} [{min(c(0)):.2f}-{max(c(0)):.2f}] | {statistics.median(c(1)):.1f} | "
          f"{statistics.median(c(2)):.1f} | {statistics.median(c(3)):.1f} [{min(c(3)):.1f}-{max(c(3)):.1f}] | {all(c(4))}")
