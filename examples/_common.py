"""Shared bookkeeping for the examples: the plain torch loop, the timer and the printed report.
The physics and every jaxsage call live in the example scripts themselves."""
import os
import statistics
import time

import torch

# 200 steps by default; JAXSAGE_EXAMPLE_STEPS=20 gives a quick check
STEPS = int(os.environ.get("JAXSAGE_EXAMPLE_STEPS", "200"))
# every example runs on this torch device (cpu by default); JAXSAGE_EXAMPLE_DEVICE=cuda uses the GPU
DEV = torch.device(os.environ.get("JAXSAGE_EXAMPLE_DEVICE", "cpu"))


def torch_loop(model, loss_fn, opt, batch, sched=None):
    """The reference: the ordinary torch training step that jaxsage replaces."""
    def one(i):
        opt.zero_grad()
        loss = loss_fn(model, *batch(i))
        loss.backward()
        opt.step()
        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(loss.item())
        elif sched is not None:
            sched.step()
        return loss.detach()
    return one


def timed(one, steps=STEPS):
    """Runs one(i) for i in range(steps). float(loss) waits for the device, so times are wall clock."""
    losses, times = [], []
    for i in range(steps):
        t0 = time.perf_counter()
        losses.append(float(one(i)))
        times.append(time.perf_counter() - t0)
    return losses, times


def report(name, torch_run, jax_run, obj):
    """Prints losses and times of both runs and whether jaxsage accelerated.
    obj: the jaxsage object (compile step, value_and_grad or @physics function).
    Returns the process exit code: 0 when the last call was accelerated, 1 otherwise."""
    import jaxsage

    (lt, tt), (lj, tj) = torch_run, jax_run
    steady = lambda t: statistics.median(t[10:]) if len(t) > 20 else statistics.median(t)
    k = min(10, len(lt))
    diff = max(abs(a - b) / max(abs(a), 1e-30) for a, b in zip(lt[:k], lj[:k]))
    print(f"== {name}  ({len(lt)} steps)")
    print(f"  loss    torch {lt[0]:.6e} -> {lt[-1]:.6e}   jaxsage {lj[0]:.6e} -> {lj[-1]:.6e}")
    print(f"  max relative loss difference over the first {k} steps: {diff:.2e}")
    print(f"  time    torch {1e3 * steady(tt):.2f} ms/step, total {sum(tt):.2f} s")
    print(f"          jaxsage {1e3 * steady(tj):.2f} ms/step, total {sum(tj):.2f} s "
          f"(first call {tj[0]:.2f} s: capture, compile and correctness gate)")
    print(f"  steady-state speedup {steady(tt) / steady(tj):.2f}x")
    reason = getattr(obj, "fallback_reason", None)
    if reason is None:                      # @physics functions expose .mode/.reason
        reason = obj.reason if getattr(obj, "mode", "") == "fallback" else ""
    print(f"  accelerated = {obj.accelerated}")
    if not obj.accelerated:
        print(f"  fallback_reason = {reason}")
        print(f"  fallback events in jaxsage.LOG: {[d for ev, d in jaxsage.LOG if ev == 'fallback']}")
    return 0 if obj.accelerated else 1
