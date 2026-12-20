"""Inverse viscous Burgers u_t + u u_x = nu u_xx: learn nu from 200 data points plus the physics residual.
True nu = 0.05, initial guess 0.2. ResNet-style tanh MLP, Adam, float32.

The learnable log_nu is a plain nn.Parameter held OUTSIDE the model and read by the loss through a closure.
jaxsage trains every tensor the optimizer holds, wherever it lives, so log_nu is learned: with the default
200 steps nu goes from 0.2 to about 0.055 (true 0.05), the same value the torch run reaches. log_nu sits in its own
param group with a larger learning rate than the network."""
import math
import sys

import torch
import torch.nn as nn

import jaxsage
from _common import DEV, STEPS, report, timed, torch_loop

NU_TRUE = 0.05
LR_NU = 5e-2                      # learning rate of log_nu (the network uses 2e-3)


def exact(x, t):
    return 0.5 - 0.5 * torch.tanh((x - 0.5 * t) / (4 * NU_TRUE))


class ResBlock(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.l1, self.l2 = nn.Linear(w, w), nn.Linear(w, w)

    def forward(self, h):
        return h + torch.tanh(self.l2(torch.tanh(self.l1(h))))


class ResMLP(nn.Module):
    def __init__(self, w=40, blocks=3):
        super().__init__()
        self.inp = nn.Linear(2, w)
        self.blocks = nn.Sequential(*[ResBlock(w) for _ in range(blocks)])
        self.out = nn.Linear(w, 1)

    def forward(self, x, t):
        return self.out(self.blocks(torch.tanh(self.inp(torch.cat([x, t], -1)))))


def make():
    torch.manual_seed(1)
    model = ResMLP().to(DEV)
    log_nu = nn.Parameter(torch.tensor([math.log(0.2)], device=DEV))       # outside the model

    def loss_fn(model, xc, tc, xd, td, ud):
        xc = xc.clone().requires_grad_(True)
        tc = tc.clone().requires_grad_(True)
        u = model(xc, tc)
        u_x, u_t = torch.autograd.grad(u, [xc, tc], torch.ones_like(u), create_graph=True)
        u_xx = torch.autograd.grad(u_x, xc, torch.ones_like(u_x), create_graph=True)[0]
        f = u_t + u * u_x - torch.exp(log_nu) * u_xx           # log_nu read through the closure
        return torch.mean((model(xd, td) - ud) ** 2) + torch.mean(f ** 2)

    opt = torch.optim.Adam([{"params": model.parameters(), "lr": 2e-3}, {"params": [log_nu], "lr": LR_NU}])
    return model, opt, loss_fn, log_nu


torch.manual_seed(0)
xc, tc = torch.rand(2000, 1) * 2 - 1, torch.rand(2000, 1)
xd, td = torch.rand(200, 1) * 2 - 1, torch.rand(200, 1)
ud = exact(xd, td)
xc, tc, xd, td, ud = (a.to(DEV) for a in (xc, tc, xd, td, ud))
batch = lambda i: (xc, tc, xd, td, ud)

model, opt, loss_fn, log_nu_t = make()
torch_run = timed(torch_loop(model, loss_fn, opt, batch))

model, opt, loss_fn, log_nu_j = make()
step = jaxsage.compile(model, loss_fn, opt)
jax_run = timed(lambda i: step(*batch(i)))

code = report("02 Burgers inverse, learnable nu outside the model (compile, Adam, fp32)", torch_run, jax_run, step)
nu_t, nu_j = math.exp(log_nu_t.item()), math.exp(log_nu_j.item())
print(f"  nu after {STEPS} steps: torch {nu_t:.5f}, jaxsage {nu_j:.5f} (start 0.2, true {NU_TRUE})")
if abs(nu_j - 0.2) < 1e-6:
    print("  ERROR: nu did not move under jaxsage")
    code = 1
sys.exit(code)
