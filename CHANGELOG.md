# Changelog

## 0.2.0b1 (first beta)

Changes since the first internal build of this beta:

GPU and large models:
- The first-call gate and the later-program certificates compared the text of lowered JAX programs after
  collapsing whitespace. The JAX printer wraps lines by width, and the width depends on the digits of the
  sizes, so identical programs for different chunk sizes compared as different. The comparison text no
  longer depends on line width, and the log names the part of the certificate that differs. Without this fix
  a production-size model had its gate chunks refused, the full 12300-row float64 reference ran at once, and
  the GPU ran out of memory.
- float32 `sin` and `cos` of an arithmetic chain (such as `x * f * 2 * pi` in a Fourier-feature encoding)
  are evaluated with the argument recomputed in float64 from the float32 leaves, reduced modulo 2 pi, then
  rounded to float32 for the `sin` or `cos`. In float32 the argument reaches about 150 for large frequencies
  and its rounding dominated both the library's and torch's gradient error. In the unit test the value
  error falls from 9.1e-7 to 3.4e-7 and the second derivative error from 9.2e-7 to 3.0e-7 (torch: 9.4e-7);
  float64 models are bit-identical, signed zeros and non-finite values pass through. `JAXSAGE_TRIG_WIDE=0`
  turns the rewrite off.
- Production-size Fourier-feature RANS PINN (55 input features, 6x384 MLP), one A40, 200 fresh-point steps:
  200 of 200 accelerated at 136.7 ms per step against 1015.5 ms for torch (7.4x), first step 260 s. On the
  preceding build the first-call gate accepted 7 of 7 draws and a start perturbed by 1e-7 relative fell back
  (see LIMITATIONS, items 12 and 15).
- Documented limit: in float32 the gate compares against torch's own float32 error, so for models with large
  Fourier frequencies it can admit a first-layer gradient error of 4.4e-2 or 5.5e-2 against float64. The
  tested remedy is float64; `JAXSAGE_GATE_CPU_REF` was not tested on that model (LIMITATIONS, item 15).

Shapes and soundness after the first call:
- `zeros_like`, `empty_like`, `ones_like`, `full_like` and `fill` take their shape from the argument at run
  time. The torch backward graph of some activations (mish) contains them and is reused for chunks of other
  sizes; the trace-time size had been kept, which produced `sub got incompatible shapes` fallbacks. The
  same rule covers `new_zeros`, `new_empty`, `new_ones` and `new_full` when the size follows the tensor.
  Architecture-variation suite: 320 of 320 accelerated (earlier build 241).
- After the first call, derivative rules can no longer dispatch a torch kernel that the first call did not
  trace. JAX runs those rules after the forward trace ends, so the "settled" state is now captured and entered
  again in the jvp and in the transposed backward graph, and read live from the owner. A call that would need
  a new kernel runs in torch and is labelled as a fallback. Activation-combination suite: 320 of 320
  accelerated, 0 mislabelled (earlier build: 2 mislabelled).
- A decomposition that branches on Python numbers (the softplus `beta` and `threshold`) is also stored under
  a key that includes those numbers.

Compile time:
- Softplus at derivative order 3 or higher took about 12 times longer to compile since the soundness
  changes, because JAX re-traced the same torch backward graphs. The traced backward graphs and their
  transposes are now cached, keyed on input signature and on the settled or unsettled state, so a call after
  the first call cannot reuse a program traced earlier. First call, CPU float64, one worker, on three
  residual-form cases: 39.5 s to 19.1 s, 224.7 s to 68.9 s and 82.5 s to 31.3 s. First-call loss and
  gradient are bitwise equal to the build without the cache on those cases.

Validation on the final build: see LIMITATIONS, section "Validation on the final build".

Correctness:
- A tensor held by the optimizer but kept outside the model (a learnable PDE coefficient in a closure, global,
  attribute or list) is now trained. In 0.1.0 it was frozen without a warning. The optimizer's param groups
  decide what `compile` trains; `value_and_grad` and `@physics` train every `requires_grad` leaf the loss
  reads, as `loss.backward()` does.
- The first-call gate checks the gradient and the optimizer update of every trained tensor against torch.
- The gate compares every row of a large batch, in chunks. Earlier versions compared a subsample.
- Programs compiled after the first call run in JAX only when certified as the same program as one that
  passed the gate; otherwise that call runs in torch, with a reason.
- The value returned by the loss is part of the replay template, so Python-side selection of the output
  cannot reuse a wrong program.
- Ops whose derivative is piecewise (comparisons, `fmax`, `copysign`, `floor` and similar) use torch's own
  derivative formulas.
- Decomposition base is torch's core ATen decompositions; hand-written op lists were replaced by ATen tags.
  Added lowerings for pooling, grid sampling, embedding bags, batch norm family, upsampling, transposed
  convolution. Complex parameters are supported.

Usability:
- Docstrings on the package, `compile`, `value_and_grad` and `physics`.
- `step.accelerated` and `step.fallback_reason` (also on `value_and_grad` objects; `@physics` functions have
  `.accelerated`, `.mode` and `.reason`).
- The float32 LayerNorm fallback message states that finite differences side with jaxsage.
- A float32 constant captured by closure no longer logs a confusing `gate-ref64-failed` entry.
- No CUDA traceback on import on CPU-only machines that have the JAX CUDA plugin installed.

Packaging:
- Wheel with all subpackages (`sage`, `kernels`, `precision`); dependency ranges for torch 2.10, JAX 0.6 and
  numpy 2.x; optional `cuda` extra.
- README, usage guide, limitations, five examples, tests that execute the docs and the examples.

## 0.1.0 (development snapshots)

- Capture of PyTorch PINN losses with `torch.autograd.grad` derivatives into one JAX program; SAGE
  Taylor-mode engine for the physics derivatives; `compile`, `value_and_grad`, `@physics`.
- Fused Adam, AdamW, SGD and RMSprop updates inside the compiled step; hybrid path for other optimizers.
- First-call correctness gate against torch float64 autograd, with a finite-difference referee.
- Live reads of module attributes, globals, buffers and `.data` writes between steps.
- Data-dependent control flow (boolean-mask rows, `nonzero`) through power-of-two bucketing.
- GPU path through DLPack.
