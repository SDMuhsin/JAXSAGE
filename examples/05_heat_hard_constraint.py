"""1D heat u_t = k u_xx with a hard constraint: u(x,t) = sin(pi x) + t x (1 - x) N(x, t) satisfies the initial
and boundary conditions exactly. sin-activation MLP, SGD with momentum, StepLR scheduler, float32.

Shows lr_scheduler=: jaxsage.compile steps the scheduler after every call, as the torch loop does.
New collocation points are drawn in the training loop every step (same shape, so no re-capture)."""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import jaxsage
from _common import DEV, STEPS, report, timed, torch_loop

K = 0.1


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class HeatNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, width), Sine(), nn.Linear(width, width), Sine(),
                                  nn.Linear(width, width), Sine(), nn.Linear(width, 1))

    def forward(self, x, t):
        return torch.sin(math.pi * x) + t * x * (1 - x) * self.body(torch.cat([x, t], dim=1))


def loss_fn(model, x, t):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    u_t, u_x = torch.autograd.grad(u.sum(), (t, x), create_graph=True)
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    return F.mse_loss(u_t, K * u_xx)


torch.manual_seed(0)


def batch(i):
    g = torch.Generator().manual_seed(100 + i)          # the same points for the torch and the jaxsage run
    return torch.rand(2000, 1, generator=g).to(DEV), torch.rand(2000, 1, generator=g).to(DEV)


def make():
    torch.manual_seed(1)
    model = HeatNet().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=2e-3, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)
    return model, opt, sched


model, opt, sched = make()
torch_run = timed(torch_loop(model, loss_fn, opt, batch, sched))

model, opt, sched = make()
step = jaxsage.compile(model, loss_fn, opt, lr_scheduler=sched)
jax_run = timed(lambda i: step(*batch(i)))

code = report("05 heat, hard constraint, fresh points each step (compile, SGD + StepLR, fp32)", torch_run, jax_run, step)
print(f"  learning rate after {STEPS} steps: {opt.param_groups[0]['lr']:.3e}")
sys.exit(code)
