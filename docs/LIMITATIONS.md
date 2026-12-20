# Limitations and validation status (0.2.0b1)

This is a beta. The library has been checked on internal test suites and on the examples in this repository.
It has not been run on your models. The first-call gate is the main protection: when it cannot verify a
program against torch, the step runs torch and says why. The gate cannot prove a program correct (items 14 and 15).

## Speed of the examples

Measured on the final wheel with `scripts/time_examples.py 3 <device>`: each example ran for 200 steps, 3
times in separate processes, in a fresh virtual environment, on a shared server (CPU: 4 cores, one thread
per process; GPU: one NVIDIA A40, device 0). Each cell is the median over the 3 runs of the steady-state
speed-up over torch (first 10 steps excluded), with the minimum and maximum in brackets. Timings vary with
host load. Read the numbers as rough orders of magnitude for small models.

| example | CPU speed-up | GPU speed-up |
|---|---|---|
| 01 Poisson 2D, fp32 | 1.02x [1.01 to 1.10] | 4.48x [4.48 to 4.49] |
| 02 Burgers inverse, fp32 | 2.38x [2.22 to 2.42] | 3.13x [3.09 to 3.25] |
| 03 wave, Fourier features, fp32 | 2.84x [2.52 to 2.85] | 8.10x [8.02 to 8.14] |
| 04 KdV, third order, fp64 | 4.33x [4.08 to 6.15] | 2.43x [2.41 to 2.44] |
| 05 heat, fresh points, fp32 | 2.09x [1.38 to 2.26] | 3.79x [3.79 to 3.81] |

On CPU the Poisson example runs at the speed of torch (9.5 ms against 9.7 ms per step), and the heat example
had one slow run (1.38x). The first call (capture, compile and gate) took 1.4 to 4.2 s on CPU and 1.8 to 5.7
s on GPU for these examples (medians per example). All 30 runs (5 examples, 3 runs, 2 devices) were
accelerated.

The speed-up depends on derivative order, network size, batch size and device. A first-order loss or a very
small network can run at about the speed of torch or slower. Measure your own model: `step.accelerated` and
the steady-state time per step are the two numbers to look at. `scripts/time_examples.py` repeats this
measurement.

## Known fallbacks and limits

Every item either falls back to plain torch with a reason (`step.fallback_reason`) or is a performance limit.

1. **Random numbers inside the loss.** `torch.rand`, `torch.randn`, dropout in train mode and other random
   ops inside `loss_fn` are not captured. The step falls back with `stochastic op ... in the loss`. Draw
   collocation points in the training loop and pass them in.
2. **`nn.LayerNorm` second and higher derivatives (torch 2.10).** torch's own `nn.LayerNorm` returns wrong
   second derivatives with respect to inputs and parameters: 0.45 relative error against a hand-written
   LayerNorm in float64, while finite differences agree with jaxsage and the hand-written version to 10
   digits. The first-call gate therefore sees a disagreement.
   - float64: finite differences referee in favor of jaxsage, and the step accelerates.
   - float32: the step falls back, and the reason states that finite differences side with jaxsage. The
     fallback then runs torch's wrong derivative. A hand-written LayerNorm avoids both problems.
3. **GPU float64 gate and torch CUDA kernels.** The gate's float64 reference runs on the same device as the
   model. torch's CUDA `weight_norm` is off by up to 7e-8 in float64, so the gate disagrees with it and those
   cases fall back by default. `JAXSAGE_GATE_CPU_REF=1` adds a CPU float64 reference and accepts them when
   jaxsage matches it.
4. **Other GPU-only fallbacks seen in testing.** A targeted GPU set of 23 cases ended with 0 wrong results
   and these remaining fallbacks: dropout in float32 (item 1), `torch.func.hessian` producing a meta constant
   (2 cases) and float32 gate disagreements (2 cases).
5. **Complex parameters.** Supported with torch's conjugate convention, but the Adam, SGD and RMSprop
   mirrors do not cover them. They take the hybrid path (compiled gradients, torch `optimizer.step()`),
   which is slower than the fused step.
6. **Warm-up.** The first call captures, compiles and runs the gate. The first-call times of the examples are
   in the paragraph after that table. Larger models take longer: one large 3D RANS model took 251 s on an earlier build and 260 s on
   this one (first step of a production-size run). Every new batch shape or Python value repeats the capture once.
7. **Data-dependent shapes** (boolean-mask rows, `nonzero`) are padded to a power of two. More than 8
   compiled variants per batch signature fall back.
8. **Ops without a JAX lowering fall back** with `no JAX lowering for <op>`. Coverage follows torch's core
   ATen opset, including pooling, grid sampling, embedding bags and transposed convolutions.
9. **Python control flow on tensor values**, `.item()` inside the loss, user `torch.autograd.Function`s and
   in-place buffer updates (BatchNorm in train mode) fall back.
10. **Process-wide JAX settings.** Importing jaxsage sets `jax_enable_x64=True` and
    `jax_default_matmul_precision="highest"` for the whole process.
11. **Versions.** Validated with torch 2.10.0, jax 0.6.2 and Python 3.10 only. jaxsage relies on torch
    internals that change between torch releases.
12. **Large production models.** The history of one large 3D RANS model used in internal testing, in order:
    - On an earlier version at production size the step fell back: the float64 reference of the gate ran out
      of memory, and with fresh points every step it re-captured 8 times and fell back with "8 variants, 0
      reuses". Its 15x speed-up over torch was measured with a fixed batch and the gate off.
    - After the gate was made chunked and data-dependent shapes were bucketed, a later version ran 200
      fresh-point steps with every step accelerated, after a 251 s warm-up. The 152.7 ms per step below belongs
      to that run.
    - On this build, with the program-comparison fix and the sin/cos argument widening described in the
      changelog, the same model (a production-size Fourier-feature RANS PINN: 55 input features, a 6x384 MLP)
      ran 200 fresh-point steps on one NVIDIA A40, run alone on the GPU, with 200 of 200 steps accelerated
      at 136.7 ms per step (median over steps 10 to 199), against 1015.5 ms per step for torch on the same
      GPU (7.4x). The first step took 260 s (capture, compile and gate). A run on the preceding build gave
      143.9 ms against 1011.7 ms. The final loss was 0.4401 for the library and 0.8769 for torch; torch with
      a 1e-7 perturbation of the start reached 0.6753, so the loss gap lies within torch's own run-to-run
      spread and is no evidence of equivalence. On the preceding build the first-call gate accepted 7 of 7
      draws (seeds 0 to 3 on batch 0 and seeds 0 to 2 on batch 5), and a start perturbed by 1e-7 relative
      fell back (relative gate difference 1.15e-3). The draws were not repeated on this build. Item 15
      states what the gate promises for this kind of model.
    - A hand-tuned JAX-SAGE trainer for the same network was faster than the library. With the same batch
      size of 4096 points it took 34.1 ms per step in true float32 and 26.4 ms in TF32. In that comparison,
      which used an earlier build and a fixed batch, the library ran at 0.51 and 0.39 of those speeds (the
      hand-tuned run used 4096 boundary points against 2052 in the library's suite case, and its physics
      code differs). Those ratios and the fresh-point step times of the later builds (152.7 ms, and 136.7
      ms on this build) are different measurements and cannot be divided into each other. The bf16 precision policy and one-pass jet kernels in `jaxsage.precision` and
      `jaxsage.kernels` are not wired into `compile`.
13. **Float32 accuracy on kinked problems.** For that RANS model, the float32 gradient error against the
    float64 reference was of the same size for the library and for torch at steps 0, 2, 100 and 199 (relative
    L2 error 1.7e-2 against 1.4e-2 at step 0, 6.2e-5 against 5.5e-5 at step 199). One batch (parameters 0, batch 2) was an
    outlier: the float32 library gradient was 119 off the float64 reference while torch's float32 gradient
    was 0.41 off. The cause was an `acos` clamp in the physics (1505 of 4092 points sat on the clamp, float32
    rounding error 4.6e-5 against a margin of 1e-7). The library's float64 result matched torch float64 to
    3e-9. If your loss has clamps that many points sit on, compare float32 results against float64.
14. **The finite-difference referee is not a guarantee.** When torch and jaxsage disagree in float64, a
    finite-difference check decides which one is right. An internal audit built a gradient that dropped a
    `detach`; the referee accepted it (relative error 4.8). A condition was added afterwards: the referee may
    side with jaxsage only if the captured graph has no stop-gradient on a parameter-dependent value. The
    audit's fabricated case is rejected now. Other cases that fool the referee may exist.
15. **The float32 gate contract, and models with large Fourier frequencies.** For models with large Fourier
    frequencies, float32 gradients of both torch and this library can be far from float64. The table lists the
    relative error of the first-layer weight gradient against float64 for the library, for torch's native
    float32 run, and for the worst of several torch runs with parameters perturbed by 1e-7. Each row is one
    draw (parameter seed and batch) of the production-size Fourier-feature model of item 12; each entry is the
    maximum over that draw's 7 row chunks. The float64 gradient norm ranges from 0.56 to 1.3e3.

    | draw | library | torch native | torch perturbed, max |
    |---|---|---|---|
    | seed 0, batch 0 | 4.6e-3 | 2.1e-2 | 3.1e-2 |
    | seed 0, batch 5 | 2.8e-3 | 2.9e-3 | 4.1e-3 |
    | seed 1, batch 0 | 1.1e-3 | 8.8e-4 | 6.9e-3 |
    | seed 1, batch 5 | 4.6e-6 | 5.9e-5 | 6.6e-5 |
    | seed 2, batch 0 | 4.4e-2 | 1.9e-1 | 1.9e-1 |
    | seed 2, batch 5 | 5.5e-2 | 7.5e-2 | 5.8e-2 |
    | seed 3, batch 0 | 7.1e-3 | 8.4e-3 | 8.6e-3 |

    In float32 the gate's contract is relative to torch's own float32 error (tolerance 3x that error). It
    does not refer to the true gradient. When torch's float32 gradient is itself far off, the gate admits an equally inaccurate
    library gradient: the first-layer weight was accepted at 4.4e-2 (seed 2 batch 0) and 5.5e-2 (seed 2 batch
    5) relative to float64, and 1e-2-level errors are common. A passing gate says nothing about absolute
    accuracy for such models. The tested remedy is to run in float64. `JAXSAGE_GATE_CPU_REF` adds a CPU
    float64 reference to the gate; it was not tested on this model. The residual error is float32 storage of the encoding's derivative arrays;
    float64 evaluation of those and XLA flags did not help.

    Against torch on the same data: over 7 draws (49 chunk-draws, 882 tensors with a nonzero torch error), the
    ratio of library error to torch error had median 0.55 and geometric mean 0.45. One of the 49 chunk-draws
    failed the 3x rule (seed 1, step 0: library 1.9e-4 against torch 8.0e-6). Torch's single native error is a
    noisy yardstick: its perturbed runs vary by up to 7x.
16. **Chaotic float32 cases.** Four generated tier-1 cases (098, 133, 207, 210) differ from torch in float32.
    They are ill-conditioned. For case 098 (strong-Wolfe L-BFGS with mish and softplus; it passes in
    float64), the step-4 loss differs from the float64 value by 1.87e-3 for the library
    (limit 1.1e-3), 1.1e-4 for unperturbed torch, and 5.1e-3, 1.5e-3, 2.6e-3 and 3.1e-3 for torch with
    parameters perturbed by 1e-7 relative. An earlier library version passed this case (2.26e-4). The shift
    traces to rounding when mish is routed through torch's own derivative formulas: the step-0 gradient error
    against float64 is 1.40e-6 routed and 4.9e-7 bypassed, and over 16 draws the geometric-mean gradient error
    is 7.5e-7 routed, 7.0e-7 bypassed and 5.7e-7 for torch. The routed path is worse in 44% of those draws.
    No fix was made. For case 098 the gate sees matching gradients at step 0. A loss that is chaotic in
    float32 can drift from a torch run while both runs are valid.
17. **Programs compiled after the first call.** A new batch size or Python value after the first call can
    produce a program that was not traced during the first call. If it cannot be certified as the same
    program as a checked one, that call runs in torch with a reason. The step reports a fallback, and the
    only cost is speed. Examples seen in testing: derivative kernels of softplus and max for a new batch size,
    and a specialised `ne - 1` in an element-assembly loss.

## What was validated

All figures come from internal test runs. The tree and date of each run differ, as stated.

- **CPU suites, last run before the soundness work:** tier-1, 3206 generated PINN cases: 3196 accelerated, 7
  fell back and 3 differ from torch (cases 133, 207, 210). Earlier runs of the same suite gave 3195
  accelerated, 8 fell back and the same 3 differing. An independent audit attributed the three to
  chaotic dynamics: library gradients matched torch to 8e-12 or better at every reference step and the
  divergence grew by about 10x per step; torch with 1e-15 parameter noise drifted as much or more. Cases 207
  and 210 are chaotic only under the harness's float32 default dtype. In the same last run: state-mutation
  suite 80/80, complex-parameter suite 9/9 accelerated (an earlier run had 8 of 9 accelerated),
  data-dependent-shape suite 15 accelerated and 2 fallbacks with 0 wrong.
- **GPU suite (A40), earlier snapshot:** tier-1, 414 cases: 397 accelerated, 17 fallbacks, 0 wrong. This
  predates the later fixes (gate over every row, certificates for later programs, torch derivative formulas).
  The same suite was rerun on the final build; see the section on the final build below.
- **15 unseen models:** 15/15 accelerated, float64 gradients within 3.6e-15 of torch; float32 faster than
  torch on 11 of 15. The slow four were millisecond steps dominated by host overhead.
- **14 from-scratch user scripts written from the docstrings:** 12 accelerated, 2 fell back with reasons.
  One silent wrong result (a learnable coefficient held outside the model was frozen) was found and fixed.
- **Large 3D RANS model accuracy:** float64 gradient relative L2 error against torch float64
  was 9.8e-12 at step 0 and 2.3e-14 at step 199 (steps 0, 2, 100 and 199 were measured); see item 13 for
  float32.
- **CPU generated suites after the soundness work (before the compile-time change; the final build
  reproduced these counts where the section below says so):**
  - Architecture-variation cases: 320 of 320 accelerated (the earlier build: 241, with 79 fallbacks that
    reported `sub got incompatible shapes`).
  - Activation-combination cases: 320 of 320 accelerated, 0 labelled accelerated while running torch kernels
    (the earlier build: 315 and 2 mislabelled).
  - Other tier-1 groups (272 cases): 261 accelerated, 11 fallbacks, 0 wrong.
  - Cross-product cases (294): 290 accelerated, 4 differ from torch (098, 133, 207, 210; item 16).
  - Residual-form cases: see the section on the final build below.
  - Audit scripts: 129 result lines, 0 silent wrong results, 0 crashes.
  - Six cases differ from their expected accelerated or fallback label: five fell back although labelled
    as expected to accelerate, and one accelerated although labelled as expected to fall back. The 4
    additional fallbacks against the earlier build are the by-design fallbacks after the first call (item 17).

## First-call compile time of high-order softplus programs

A softplus loss at derivative order 3 or higher compiled about 12 times slower in an intermediate build than
in earlier ones, because JAX re-traced the same torch backward graphs many times. This build caches the
traced backward graphs and their transposes (one trace per input signature and per settled or unsettled
state) and leaves rules, graphs and the gate unchanged. The first call of the cached form gives bitwise equal
first-call loss and gradient on the three cases below.

Measured first call on CPU, float64, one worker, residual-form cases 0065, 0069 and 0103:

| case | before | after |
|---|---|---|
| 0065 | 39.5 s | 19.1 s |
| 0069 | 224.7 s | 68.9 s |
| 0103 | 82.5 s | 31.3 s |

These were measured on the build that was merged into this one, not repeated on the final wheel. Under
the load of a full suite the old times were 88 s, above 900 s and above 900 s. The cache keys on the settled
state, so a call after the first call cannot reuse a program traced before that state.

## Validation on the final build

All runs below used the library tree that the wheel in `dist/` was built from, without edits between the
runs. "Accelerated"
means the step ran the compiled program; "fallback" means it ran torch with a reason; "wrong" means the result
differs from torch beyond the case's tolerance.

| item | result |
|---|---|
| Internal unit tests of the library (3 files, not shipped; the shipped tests are the 11 in `tests/`, see the last row) | all pass |
| CPU tier-1, architecture variations | 320 of 320 accelerated |
| CPU tier-1, activation combinations | 320 of 320 accelerated |
| CPU tier-1, cross-product (294) | 290 accelerated, 4 differ from torch (098, 133, 207, 210; item 16), same as before |
| CPU residual-form cases, ids 1100 to 1249 | 150 of 150 accelerated |
| CPU residual-form cases, ids 1250 to 1409 | 160 of 160 accelerated |
| CPU audit scripts | 129 result lines, 0 silent wrong, 0 crashes |
| GPU tier-1 (A40, 414 cases) | 397 accelerated, 17 fallbacks, 14 differ from the expected label, 0 wrong; same outcome per case as in the previous build |
| GPU state suite (80) | 74 accelerated, 6 fallbacks |
| GPU data-dependent shapes (17) | 11 accelerated, 6 fallbacks |
| GPU complex parameters (9) | 9 accelerated |
| Production-size Fourier-feature model, 200 steps, A40, run alone | 200 of 200 accelerated; 136.7 ms per step against 1015.5 ms for torch (7.4x); first step 260 s |
| First-call compile time, softplus order 3 and higher | see the table in the previous section (measured on the merged build) |
| Clean-environment install of the wheel and the shipped `tests/` | CPU: 11 passed in 67 s. GPU (A40, device 0): 11 passed in 426 s. Both from a fresh virtual environment with Python 3.10, torch 2.10.0, jax 0.6.2, numpy 2.2.6 |

What did not run on the final build:

- The residual-form generated cases with ids 0 to 1099 ran on the build that was merged into this one
  (1100 of 1100 accelerated, 0 wrong). They were not repeated on the final wheel. Ids 1410 to 1999 did not run.
- The 272 other CPU tier-1 cases ran on the merged build (261 accelerated, 11 fallbacks, 0 wrong, the same
  six label mismatches as before) and not on the final wheel.
- The first-call times of the three softplus cases were not repeated on the final wheel.
- The 7-draw gate acceptance of the production-size model (item 12) and the float32 error table (item 15)
  come from the preceding build.
- The four float32 cases that differ from torch (item 16) and the 17 GPU fallbacks are the same sets as in
  the previous build; no case changed class.

## Open issues

- **Soundness work in this version.** An audit found three ways the previous version could return a wrong
  result while reporting acceleration: a gate that compared only a subsample of rows above 2048 rows
  (missing wrong derivatives at ties of `fmax` and at zero for `copysign`), programs compiled after the first
  call that were not checked against torch, and replay reusing a program when the loss returned a different
  tensor under an unchanged tape. This version changes all three: the gate compares every row in chunks,
  later programs run in JAX only when certified as the same program as a checked one (otherwise that call
  runs in torch), and the returned value is part of the replay template. Torch's own derivative formulas
  now serve every op whose derivative is piecewise. The final-build results above cover most suites but not
  all (see what did not run).
- If a step reports `accelerated` and you see a result that disagrees with torch, that is the most useful
  bug report you can send. See the README for what to include.
