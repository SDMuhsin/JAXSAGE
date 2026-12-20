# Using jaxsage

Every `python` block in this file is executed by `tests/test_readme_usage.py`, in order and in one namespace
per file, so later blocks may use names defined earlier. Blocks containing the comment `# expect: fallback`
must end in a fallback, all others must end accelerated. Blocks in other fences (`text`, `bash`) are not executed.

All three entry points take the same loss, `loss_fn(system, *batch)`, where `system` is your
`torch.nn.Module` and the function returns a real scalar tensor. Inside it, write ordinary torch, including
`torch.autograd.grad(..., create_graph=True)` for PDE derivatives.

```python
import torch, torch.nn as nn
import jaxsage

def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))

def poisson_loss(model, x):
    x = x.clone().requires_grad_(True)               # make the coordinates differentiable inside the loss
    u = model(x)
    g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(g[:, 0].sum(), x, create_graph=True)[0][:, 0]
    u_yy = torch.autograd.grad(g[:, 1].sum(), x, create_graph=True)[0][:, 1]
    return ((u_xx + u_yy + 1.0) ** 2).mean()

x = torch.rand(256, 2)
```

## 1. Three entry points

| entry point | call | use it when |
|---|---|---|
| `step = jaxsage.compile(system, loss_fn, optimizer, dtype=None, lr_scheduler=None)` | `loss = step(*batch)` does loss, gradients and `optimizer.step()` | the default for training. The optimizer update runs inside the compiled program for Adam, AdamW, SGD and RMSprop. |
| `vg = jaxsage.value_and_grad(system, loss_fn, dtype=None)` | `loss, grads = vg(*batch)`; `grads` is `{name: tensor}` over `system.named_parameters()` | you need the gradients themselves: custom update rules, clipping, gradient-norm loss balancing, logging. Nothing is written to `.grad`. |
| `@jaxsage.physics` on `loss_fn` | `loss = loss_fn(system, *batch); loss.backward(); opt.step()` | you want to keep an existing training loop. `backward()` deposits the compiled gradients into `.grad`. For losses that are differentiated once (no `create_graph` through the returned loss). |

`compile` returns a detached 0-d loss tensor. `value_and_grad` returns the loss and a dict. `@physics`
returns a loss whose `backward()` works as torch's would.

### compile

```python
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
step = jaxsage.compile(model, poisson_loss, opt)
for _ in range(3):
    loss = step(x)
print(step.accelerated, float(loss))
```

### value_and_grad

```python
model = make_model()
vg = jaxsage.value_and_grad(model, poisson_loss)
loss, grads = vg(x)
print(vg.accelerated, sorted(grads)[:2])

model.zero_grad()
poisson_loss(model, x).backward()                    # the same gradient from plain torch
err = max(float((grads[n] - (p.grad if p.grad is not None else 0)).abs().max())   # torch leaves unused
          for n, p in model.named_parameters())                                     # params at None, jaxsage at 0
assert err < 1e-5, err
```

### @jaxsage.physics

```python
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

@jaxsage.physics
def loss_fn(model, x):
    return poisson_loss(model, x)

for _ in range(3):
    opt.zero_grad()
    loss = loss_fn(model, x)
    loss.backward()
    opt.step()
print(loss_fn.accelerated, loss_fn.mode)
```

On a `@physics` function, `fn.accelerated` is the answer for the last call, `fn.mode` is `"accelerated"` or
`"fallback"`, and `fn.reason` says why. On fallback the original function runs unchanged.

## 2. What gets trained

- **compile:** the optimizer decides. Every tensor in `optimizer.param_groups` is trained wherever the loss
  reads it from: a parameter of `system`, or a tensor outside it (a closure variable, a global, an attribute
  of another object, a list element). A learnable PDE coefficient held outside the model is trained.
- **value_and_grad and @physics:** like `loss.backward()`, every `requires_grad` parameter of `system` plus
  every `requires_grad` leaf tensor the loss reads outside the system. Gradients of the outside tensors are
  in `vg.extern_grads` as `(tensor, grad)` pairs and, for `@physics`, in their `.grad`.
- A `requires_grad` tensor that the optimizer does not hold is read fresh on every call and not updated.
  Frozen parameters (`requires_grad=False`), buffers, module attributes and globals are read fresh on every
  call too, so changing them between steps works.
- Parameters and optimizer state are written back in place into the same torch tensors, so `state_dict()`,
  checkpoints and evaluation code see the trained values after every call.
- If a tensor the optimizer holds would get a gradient in torch but the compiled program cannot reach it,
  the step falls back with a reason.

A learnable coefficient outside the model:

```python
model = make_model()
log_k = nn.Parameter(torch.tensor(0.0))                # lives outside the model
opt = torch.optim.Adam(list(model.parameters()) + [log_k], lr=1e-2)

def loss_fn(model, x):
    x = x.clone().requires_grad_(True)
    u = model(x)
    g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    u_xx = torch.autograd.grad(g[:, 0].sum(), x, create_graph=True)[0][:, 0]
    return ((torch.exp(log_k) * u_xx - 1.0) ** 2).mean()  # log_k is read through the closure

step = jaxsage.compile(model, loss_fn, opt)
for _ in range(5):
    step(x)
print(step.accelerated, float(log_k))
assert float(log_k) != 0.0                             # it was trained
```

## 3. Batch and argument conventions

- `step(*batch)` passes `batch` to `loss_fn(system, *batch)` unchanged. Arguments may be tensors, nested
  lists, tuples or dicts of tensors, and Python numbers.
- Tensors are inputs of the compiled program: new values with the same shape and dtype reuse it.
- A new shape, dtype or Python value triggers a new capture and compile (seconds). It is cached, so
  alternating between a few shapes is fine. For a scalar that changes every step (a loss weight, a time
  value), pass a 0-d tensor.
- Make the coordinates differentiable inside the loss: `x = x.clone().requires_grad_(True)`. Passing a
  tensor that already has `requires_grad=True` also works.
- The loss must not draw random numbers, call `.backward()`, call `.item()` or `float()` on a tensor, or
  branch in Python on tensor values. Each of those makes the step fall back (see Troubleshooting).
- Data-dependent shapes inside the loss (boolean-mask rows, `nonzero`) are supported in common forms. They
  are padded to a power of two with a mask. More than 8 distinct compiled variants for one batch signature
  make the step fall back (`JAXSAGE_DF_MAX_VARIANTS`).

Fresh collocation points each step: draw them in the training loop and pass them in.

```python
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
step = jaxsage.compile(model, poisson_loss, opt)
for i in range(5):
    step(torch.rand(256, 2))                            # same shape every step: no re-capture
print(step.accelerated)
```

Drawing the points inside `loss_fn` makes the step fall back with `stochastic op aten.rand in the loss`:

```python
# expect: fallback
model = make_model()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

def loss_in_loss_sampling(model):
    return poisson_loss(model, torch.rand(256, 2))

step = jaxsage.compile(model, loss_in_loss_sampling, opt)
step()
print(step.accelerated, step.fallback_reason)
assert "stochastic" in step.fallback_reason
```

## 4. dtype and matmul precision

- jaxsage computes in the dtype of your parameters. For float64 use `model.double()` or
  `torch.set_default_dtype(torch.float64)` before building the model, and float64 data.
- `compile(dtype=...)` must be None or equal to the system's dtype, otherwise the step runs plain torch.
  `value_and_grad(dtype=torch.float64)` computes in float64 and returns results in the parameters' dtype.
- Importing jaxsage sets `jax_enable_x64=True` and `jax_default_matmul_precision="highest"`. float32 means
  true float32, with no TF32 or bf16 passes on GPU matmuls. Both are process-wide JAX settings: other JAX
  code in the same process sees them too.
- In float64, jaxsage matches torch to about 1e-15 relative. In float32 the two differ at the level of
  float32 rounding, and long trajectories drift apart as any two float32 runs do.

```python
model = make_model().double()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
step = jaxsage.compile(model, poisson_loss, opt)
loss = step(x.double())
print(step.accelerated, loss.dtype)
```

## 5. GPU

- Put the model and the batch on the GPU as you would for torch. jaxsage runs on the JAX GPU device with the
  same index and exchanges tensors through DLPack.
- JAX needs its CUDA plugin: install the `cuda` extra (`jax-cuda12-plugin` and `jax-cuda12-pjrt`, 0.6.x).
  Set `JAX_PLATFORMS=cuda` so that a missing GPU raises an error and does not silently run on CPU.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing jaxsage. JAX otherwise reserves 75% of GPU
  memory at start-up, and torch shares the card.
- `CUDA_VISIBLE_DEVICES` selects the card for both torch and JAX; use `cuda:0` in torch for the first
  visible card.
- On a CPU-only run on a machine that has the CUDA plugin installed, set `JAX_PLATFORMS=cpu`.

```text
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false python train.py
```

## 6. Optimizers and schedulers

- **Inside the compiled step:** `torch.optim.Adam`, `AdamW`, `SGD` (momentum, Nesterov, weight decay) and
  `RMSprop`. Several param groups with their own hyper-parameters are fine. Not mirrored: the `capturable`,
  `differentiable` and `fused` flags, tensor-valued betas, optimizers with step hooks, sparse gradients and
  complex parameters.
- **Everything else** (L-BFGS, Adagrad, custom optimizers) uses the hybrid path: compiled gradients go into
  `.grad` and the optimizer's own `step()` runs. For L-BFGS jaxsage passes the closure. The loss is still
  computed by the compiled program; `step.hybrid_reason` says why the update is not fused.
- **Schedulers:** hyper-parameters are read from `optimizer.param_groups` on every call, so a scheduler you
  step yourself works. Or pass `lr_scheduler=sched` to `compile`, which steps it after every call
  (`ReduceLROnPlateau` receives the loss).

```python
model = make_model()
opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
step = jaxsage.compile(model, poisson_loss, opt, lr_scheduler=sched)
for _ in range(4):
    step(x)
print(step.accelerated, opt.param_groups[0]["lr"])
assert abs(opt.param_groups[0]["lr"] - 2.5e-3) < 1e-12
```

```python
model = make_model()
opt = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=3)
step = jaxsage.compile(model, poisson_loss, opt)
for _ in range(2):
    step(x)
print(step.accelerated, step.hybrid_reason)
```

## 7. The first-call correctness gate

The first call of every compiled program is checked against torch before its result is used:

- torch autograd recomputes the loss and the gradient of every trained tensor in float64 on the same batch;
- for `compile`, the optimizer update of every trained tensor is compared with torch's own `step()`, run on
  a copy of the optimizer;
- if torch and jaxsage disagree, finite differences referee. A float64 program is accepted when they side
  with jaxsage, provided the captured graph has no stop-gradient (`detach`) on a value that depends on a
  parameter. A float32 program falls back, and the reason says which side the finite differences took.

The finite-difference referee is a tie-break and gives no guarantee. An internal audit fed it a fabricated gradient
that dropped a `detach` (relative error 4.8) and it sided with jaxsage; the stop-gradient condition above was
added in response. The referee exists for cases where torch's own derivative is wrong, such as float64
`nn.LayerNorm` (see LIMITATIONS). A float64 program accepted after a disagreement leaves a `gate-fd-lib` event in
`jaxsage.LOG`; compare against plain torch on a few steps before trusting it.

Programs compiled after the first call (a new batch shape, a new branch) are used only when they can be
shown to be the same program as one already checked, up to array sizes. Otherwise that call runs in torch,
with a reason in `jaxsage.LOG`.

Above `JAXSAGE_GATE_ROWS` rows (default 2048) the gate compares the whole batch in chunks of at most that
many rows.

Cost: one float64 torch forward and backward pass on the first call and after each new capture, plus the JAX
compile. The float64 torch reference needs memory for a float64 torch graph of the batch next to the compiled
program.

`JAXSAGE_GATE=0` turns the gate off. Do not do this in evaluation runs: the gate is what turns a capture or
lowering error into a fallback with a reason.

## 8. Troubleshooting

Look at `step.fallback_reason` after the first call, or `[d for ev, d in jaxsage.LOG if ev == "fallback"]`.

| reason contains | cause | what to do |
|---|---|---|
| `stochastic op aten.rand` (or `randn`, `bernoulli`, `native_dropout`) | random numbers drawn inside the loss, or dropout in train mode | draw points in the loop and pass them as arguments; `model.eval()` or remove dropout |
| `data-dependent value` | Python reads a tensor value inside the loss (`if loss > 1:`, `x.item()`) | use tensor ops (`torch.where`, `torch.clamp`); move scalar logic out of the loss |
| `loss_fn calls backward() itself` | the loss calls `.backward()` | return the loss |
| `mutates module buffers or inputs in place` | BatchNorm in train mode, in-place writes to inputs | `model.eval()` for norm layers, or write out of place |
| `custom torch.autograd.Function` | a user autograd.Function in the loss | write it with torch ops, or accept the fallback |
| `no JAX lowering for` | an op jaxsage cannot translate | report it with the op name; the step runs torch |
| `gate: compiled gradient disagrees with torch autograd` | the compiled gradient and torch differ beyond tolerance | with float32 `nn.LayerNorm` this is torch's own error (see LIMITATIONS); otherwise report it with the reason text |
| `receives a gradient in torch but the captured program does not read it` | a trained tensor reaches the loss through a path the capture cannot follow | read the parameter itself inside the loss |
| `reads a tensor computed outside loss_fn that carries an autograd graph` | a tensor computed from parameters before the call (a view, a product) | compute it inside `loss_fn`, or `.detach()` it if it should not train |
| `batch-dependent shapes/values change too often` | more than 8 data-dependent shape variants | keep batch shapes fixed; raise `JAXSAGE_DF_MAX_VARIANTS` |
| `captured graph too large` / `derivative graph too large` | very large unrolled loss | raise `JAXSAGE_MAX_NODES` or `JAXSAGE_MAX_TRACE_COST` and expect a long compile |
| `loss_fn changes Python state` | the loss mutates Python state it also reads (a counter) | move side effects out of the loss |
| `compile with a dtype different` | `compile(dtype=...)` differs from the model | cast the model with `.double()` or `.float()` |
| `execution error` | a runtime error in the compiled program | report it |

The reason text is the library's own and may change between betas; match on the leading words.

If the step is accelerated but not faster:

- First-order and small losses on CPU can run at about the speed of torch or slightly slower (see the
  measured examples in LIMITATIONS). The gain grows with derivative order, network size and batch size.
- Time the steady state: skip the first call and time at least 20 steps.
- A shape or Python value that changes every step re-captures every step, and each step then costs as much
  as a first call. Keep shapes fixed and pass changing scalars as 0-d tensors.
- On steps of a few milliseconds, per-call host overhead dominates and torch can be as fast.

## 9. Environment variables

| variable | default | effect |
|---|---|---|
| `JAXSAGE_GATE` | 1 | 0 disables the first-call correctness gate (not recommended) |
| `JAXSAGE_GATE_ROWS` | 2048 | rows per gate chunk; larger batches are compared in several chunks |
| `JAXSAGE_GATE_CPU_REF` | 0 | 1 adds a CPU float64 torch reference on GPU (accepts cases where torch's CUDA kernel is less accurate, e.g. `weight_norm`) |
| `JAXSAGE_TRIG_WIDE` | 1 | 0 turns off the float32 `sin` and `cos` argument widening (the argument is recomputed in float64 from the float32 leaves, reduced modulo 2 pi, then rounded); float64 models are unaffected |
| `JAXSAGE_DF_MAX_VARIANTS` | 8 | compiled data-dependent variants per batch signature before falling back |
| `JAXSAGE_MAX_NODES` | 25000 | captured graph size limit |
| `JAXSAGE_SAGE` | 1 | 0 disables the SAGE derivative engine (debugging) |
| `JAXSAGE_BUCKET` | 1 | 0 disables power-of-two padding of data-dependent shapes |
