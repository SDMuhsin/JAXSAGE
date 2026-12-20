"""Install check: tiny 1D Poisson PINN (u'' = f), 5 Adam steps in float64 with plain torch and with
jaxsage.compile. Asserts that every call was accelerated, that losses and final parameters agree with torch
to 1e-9 relative, and that value_and_grad matches torch autograd. JAXSAGE_TEST_DEVICE=cuda runs it on CUDA."""
import math
import os

import torch
import torch.nn as nn

import jaxsage

DEV = torch.device(os.environ.get("JAXSAGE_TEST_DEVICE", "cpu"))


def make():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))
    model = model.to(DEV, torch.float64)
    return model, torch.optim.Adam(model.parameters(), lr=1e-2)


def loss_fn(model, x):
    x = x.clone().requires_grad_(True)
    u = model(x)
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    f = -(math.pi ** 2) * torch.sin(math.pi * x)
    bc = model(torch.tensor([[0.0], [1.0]], dtype=x.dtype, device=x.device))
    return ((u_xx - f) ** 2).mean() + (bc ** 2).mean()


def test_version():
    assert jaxsage.__version__ == "0.2.0b1"


def test_compile_matches_torch_and_value_and_grad():
    x = torch.linspace(0, 1, 256, dtype=torch.float64, device=DEV).unsqueeze(1)
    model_t, opt_t = make()
    loss_t = []
    for _ in range(5):
        opt_t.zero_grad()
        loss = loss_fn(model_t, x)
        loss.backward()
        opt_t.step()
        loss_t.append(loss.item())

    n_before = len(jaxsage.LOG)
    model_j, opt_j = make()
    step = jaxsage.compile(model_j, loss_fn, opt_j)
    loss_j, acc = [], []
    for _ in range(5):
        loss_j.append(float(step(x)))
        acc.append(step.accelerated)
    assert all(acc), (acc, step.fallback_reason)
    assert step.fallback_reason == ""
    assert not [d for ev, d in jaxsage.LOG[n_before:] if ev == "fallback"]
    assert max(abs(a - b) / abs(a) for a, b in zip(loss_t, loss_j)) < 1e-9
    dp = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(model_t.parameters(), model_j.parameters()))
    assert dp < 1e-9, dp

    vg = jaxsage.value_and_grad(model_j, loss_fn)
    _, grads = vg(x)
    model_j.zero_grad()
    loss_fn(model_j, x).backward()
    dg = max(float((grads[n] - p.grad).abs().max() / p.grad.abs().max()) for n, p in model_j.named_parameters())
    assert vg.accelerated and dg < 1e-9, (vg.accelerated, dg)
