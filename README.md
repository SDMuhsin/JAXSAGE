# jaxsage 0.2.0b1 (beta)

jaxsage speeds up PyTorch physics-informed neural network (PINN) training. You keep your torch model, your
torch loss function and your torch optimizer. jaxsage captures the loss, including the PDE derivatives taken
with `torch.autograd.grad(..., create_graph=True)`, and runs the training step (loss, parameter gradients,
optimizer update) as one compiled JAX program. The physics derivatives are computed by SAGE, a Taylor-mode
(jet) derivative engine. The speed-up grows with the derivative order of the PDE.

The first call of every compiled program is checked against torch autograd. A loss that jaxsage cannot
capture, lower or verify runs as the same plain torch step, and the step object records the reason. A
fallback costs speed and leaves results unchanged.

This is a beta for evaluation. Read `docs/LIMITATIONS.md` before relying on it. License: see `LICENSE`
(evaluation use only).

## Install

Requirements: Python 3.10 (the version the beta was tested on), torch 2.10.x, jax and jaxlib 0.6.x,
numpy 2.0 to 2.2. pip installs them from the ranges declared in the wheel.

The library is delivered as a built wheel in `dist/`. Install from the repository root:

```text
pip install dist/jaxsage-0.2.0b1-py3-none-any.whl
pip install "dist/jaxsage-0.2.0b1-py3-none-any.whl[test]"           # adds pytest, needed for tests/
pip install "dist/jaxsage-0.2.0b1-py3-none-any.whl[test,cuda]"      # also adds the JAX CUDA 12 plugins for GPU runs
```

To keep your existing torch and JAX builds untouched, add `--no-deps` and install pytest yourself.
`dist/SHA256SUMS` holds the checksum of the wheel: `cd dist && sha256sum -c SHA256SUMS`.

`python -c "import jaxsage; print(jaxsage.__version__)"` confirms which build is installed (0.2.0b1).

## Run the tests and examples

The wheel holds only the library. `tests/` and `examples/` are in this repository and run against the
installed wheel. Run them from the repository root (or give the path; any working directory works):

```text
python -m pytest tests -q                                           # about 2 minutes on CPU
JAXSAGE_TEST_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python -m pytest tests -q   # GPU
python examples/01_poisson.py                                       # one example
bash examples/run_all.sh                                            # all five
```

`tests/` holds three files: `test_smoke.py` (an install check on a tiny Poisson PINN), `test_readme_usage.py`
(executes the code blocks of this README and of `docs/USAGE.md`) and `test_examples.py` (runs the five examples
at 20 steps).

To test in a fresh virtual environment, run the helper from the repository root. It creates the environment
under the work directory you name, installs the wheel from `dist/` with the test extra, and runs `tests/`
from that directory:

```text
bash scripts/clean_venv_test.sh /path/to/workdir cpu                # CPU; torch, jax and numpy come from PyPI
bash scripts/clean_venv_test.sh /path/to/workdir gpu 0              # CUDA device 0
```

Environment variables: `PYTHON_BIN` (interpreter that creates the environment, default `python3`, 3.10
recommended), `CORES` (a `taskset` core list), `KEEP_VENV=1` (reuse an existing environment).
`python scripts/time_examples.py 5 cpu` repeats the example timings with the Python of the active environment.

## Quickstart

```python
import torch, torch.nn as nn, jaxsage

model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def loss_fn(model, x):                                   # ordinary torch loss; first argument is the model
    x = x.clone().requires_grad_(True)
    g = torch.autograd.grad(model(x).sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(g[:, 0].sum(), x, create_graph=True)[0][:, 0]
    u_yy = torch.autograd.grad(g[:, 1].sum(), x, create_graph=True)[0][:, 1]
    return ((u_xx + u_yy + 1.0) ** 2).mean()

step = jaxsage.compile(model, loss_fn, opt)              # replaces zero_grad / backward / opt.step
for i in range(5):
    loss = step(torch.rand(256, 2))                      # fresh points each step are fine (same shape)
print(step.accelerated, repr(step.fallback_reason), float(loss))
```

`model` and `opt` stay ordinary torch objects. Parameters and optimizer state are updated in place, so
`state_dict()`, checkpoints and evaluation code keep working.

## What is accelerated

- Losses written with `torch.autograd.grad(..., create_graph=True)` derivatives of any order (the examples go
  up to third order), with MLPs, residual nets, Fourier-feature nets, branch/trunk nets and other modules built
  from ATen ops.
- The optimizer update for Adam, AdamW, SGD and RMSprop runs inside the compiled step. Other optimizers
  (L-BFGS, custom) use the compiled gradients and their own `step()`.
- Trainable PDE coefficients, inside or outside the model, and frozen parameters and buffers.
- float32 and float64, CPU and CUDA.
- Three entry points: `jaxsage.compile` (whole step), `jaxsage.value_and_grad` (loss and gradient dict) and
  `@jaxsage.physics` (a drop-in loss for an existing torch loop). See `docs/USAGE.md`.

Speed depends on derivative order, network size, batch size and device. First-order and small losses on CPU
gain little or run slightly slower than torch. Measured figures are in `docs/LIMITATIONS.md`.

## How to tell whether a step was accelerated

- `step.accelerated`: True when the last call ran the compiled program. The same attribute exists on
  `jaxsage.value_and_grad(...)` objects and on `@jaxsage.physics` functions.
- `step.fallback_reason`: an empty string while accelerated, otherwise the reason it switched to torch. A
  fallback is permanent for that object. (On a `@physics` function the reason is `fn.reason`.)
- `jaxsage.LOG`: a list of `(event, detail)` tuples. A `("fallback", reason)` event marks the switch to
  torch. Other events are diagnostics.

```python
import torch, torch.nn as nn, jaxsage

model = nn.Linear(1, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def loss_fn(model, x):
    return (torch.rand(()) * model(x)).mean()            # random numbers inside the loss: not captured

step = jaxsage.compile(model, loss_fn, opt)              # expect: fallback
step(torch.ones(4, 1))
print(step.accelerated)                                  # False
print(step.fallback_reason)                              # stochastic op ... in the loss
print([d for ev, d in jaxsage.LOG if ev == "fallback"])
```

Check these after the first call. If `step.accelerated` is False you are running plain torch.

## Examples

`examples/` has five runnable PINNs. Each trains with plain torch and with jaxsage and prints both losses, ms
per step and whether the step was accelerated. `examples/run_all.sh` runs all of them
(`JAXSAGE_EXAMPLE_STEPS=20` shortens the runs; `GPU=0 examples/run_all.sh` uses a CUDA device).

## Reporting problems

Please send, for each problem:

1. `jaxsage.__version__`, torch and jax versions, device, and `step.fallback_reason` (or `fn.reason`).
2. The full `jaxsage.LOG` after the first call.
3. A small script that reproduces it (a model, a loss and a batch with random weights is enough; no data
   or checkpoints needed).
4. For a wrong result while `accelerated` is True: the loss and gradient from `jaxsage.value_and_grad` next
   to the same from a plain torch `loss.backward()` on the same batch, in float64 if you can.

## Repository contents

```text
README.md  CHANGELOG.md  LICENSE
dist/        the wheel and SHA256SUMS
docs/        USAGE.md (guide), LIMITATIONS.md (measured results and known limits)
examples/    five runnable PINNs and run_all.sh
tests/       pytest checks that run against the installed wheel
scripts/     clean_venv_test.sh, make_venv.sh, time_examples.py
```
