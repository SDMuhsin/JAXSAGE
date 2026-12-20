"""KdV u_t + 6 u u_x + u_xxx = 0 (third derivative), single soliton on x in [-8, 8], t in [0, 2].
GELU MLP, Adam, float64.

float64 is chosen the torch way (torch.set_default_dtype, or model.double()); jaxsage computes in the
parameters' dtype. In float64 the two runs agree to about 1e-15."""
import math
import sys

import torch
import torch.nn as nn

import jaxsage
from _common import DEV, STEPS, report, timed, torch_loop

torch.set_default_dtype(torch.float64)
CS, X0 = 1.5, -2.0


def exact(x, t):
    return 0.5 * CS / torch.cosh(0.5 * math.sqrt(CS) * (x - CS * t - X0)) ** 2


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2, 40), nn.GELU(), nn.Linear(40, 40), nn.GELU(),
                               nn.Linear(40, 40), nn.GELU(), nn.Linear(40, 1))

    def forward(self, x, t):
        return self.f(torch.cat([x / 8.0, t / 2.0], dim=1))


def loss_fn(model, xr, tr, x0, u0, tb):
    x = xr.detach().requires_grad_(True)
    t = tr.detach().requires_grad_(True)
    u = model(x, t)
    ones = torch.ones_like(u)
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, ones, create_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx, x, ones, create_graph=True)[0]
    l_r = torch.mean((u_t + 6 * u * u_x + u_xxx) ** 2)
    l_ic = torch.mean((model(x0, torch.zeros_like(x0)) - u0) ** 2)
    xb = torch.cat([-8 * torch.ones_like(tb), 8 * torch.ones_like(tb)])
    tb2 = torch.cat([tb, tb])
    l_bc = torch.mean((model(xb, tb2) - exact(xb, tb2)) ** 2)
    return l_r + 10 * l_ic + l_bc


torch.manual_seed(0)
xr, tr = torch.rand(1000, 1) * 16 - 8, torch.rand(1000, 1) * 2
x0 = torch.linspace(-8, 8, 200).unsqueeze(1)
u0 = exact(x0, torch.zeros_like(x0))
tb = torch.rand(100, 1) * 2
xr, tr, x0, u0, tb = (a.to(DEV) for a in (xr, tr, x0, u0, tb))
batch = lambda i: (xr, tr, x0, u0, tb)

torch.manual_seed(1)
model = Net().to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
torch_run = timed(torch_loop(model, loss_fn, opt, batch))

torch.manual_seed(1)
model = Net().to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
step = jaxsage.compile(model, loss_fn, opt)
jax_run = timed(lambda i: step(*batch(i)))

sys.exit(report("04 KdV, third derivative (compile, Adam, fp64)", torch_run, jax_run, step))
