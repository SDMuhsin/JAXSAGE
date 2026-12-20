"""2D Poisson -lap u = f on [0,1]^2 with u = 0 on the boundary (penalty). tanh MLP, Adam, float32.

Shows the main entry point, jaxsage.compile, and at the end value_and_grad for a one-off gradient."""
import math
import sys

import torch
import torch.nn as nn

import jaxsage
from _common import DEV, STEPS, report, timed, torch_loop


class MLP(nn.Module):
    def __init__(self, layers=(2, 40, 40, 40, 1)):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(a, b) for a, b in zip(layers[:-1], layers[1:])])

    def forward(self, x):
        for lin in self.linears[:-1]:
            x = torch.tanh(lin(x))
        return self.linears[-1](x)


def source(x):
    return 2 * math.pi ** 2 * torch.sin(math.pi * x[:, :1]) * torch.sin(math.pi * x[:, 1:])


def loss_fn(model, x_int, x_bc):
    # an ordinary torch PINN loss: derivatives come from torch.autograd.grad(create_graph=True)
    x = x_int.clone().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(du[:, :1], x, torch.ones_like(u), create_graph=True)[0][:, :1]
    u_yy = torch.autograd.grad(du[:, 1:], x, torch.ones_like(u), create_graph=True)[0][:, 1:]
    res = -(u_xx + u_yy) - source(x)
    return torch.mean(res ** 2) + 10 * torch.mean(model(x_bc) ** 2)


torch.manual_seed(0)
x_int = torch.rand(1500, 2)
s = torch.rand(100, 1)
z, o = torch.zeros_like(s), torch.ones_like(s)
x_bc = torch.cat([torch.cat([s, z], 1), torch.cat([s, o], 1), torch.cat([z, s], 1), torch.cat([o, s], 1)])
x_int, x_bc = x_int.to(DEV), x_bc.to(DEV)
batch = lambda i: (x_int, x_bc)          # fixed collocation points

# torch reference
torch.manual_seed(1)
model = MLP().to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
torch_run = timed(torch_loop(model, loss_fn, opt, batch))

# jaxsage: same model and optimizer, one line changes. step(*batch) = loss, gradients, opt.step()
torch.manual_seed(1)
model = MLP().to(DEV)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
step = jaxsage.compile(model, loss_fn, opt)
jax_run = timed(lambda i: step(*batch(i)))

code = report("01 Poisson (compile, Adam, fp32)", torch_run, jax_run, step)

# value_and_grad: loss and a {name: gradient} dict, nothing written to .grad
vg = jaxsage.value_and_grad(model, loss_fn)
loss, grads = vg(x_int, x_bc)
model.zero_grad()
loss_fn(model, x_int, x_bc).backward()
num = sum(float(((grads[n] - p.grad) ** 2).sum()) for n, p in model.named_parameters())
den = sum(float((p.grad ** 2).sum()) for p in model.parameters())
print(f"  value_and_grad: accelerated = {vg.accelerated}, gradient relative L2 difference vs torch {(num / den) ** 0.5:.1e}")
sys.exit(code or (0 if vg.accelerated else 1))
