"""1D wave u_tt = c^2 u_xx on x in [0, 1], t in [0, 1], u(x, 0) = sin(pi x), u_t(x, 0) = 0, u(0, t) = u(1, t) = 0.
Fourier-feature network, Adam, float32. The wave speed c is a frozen buffer (not trained).

Shows the decorator entry point: @jaxsage.physics keeps the ordinary torch loop
(zero_grad, loss.backward(), opt.step()) and only replaces how the loss and its gradients are computed."""
import math
import sys

import torch
import torch.nn as nn

import jaxsage
from _common import DEV, STEPS, report, timed, torch_loop


class FourierNet(nn.Module):
    def __init__(self, n_feat=32, width=48, c=1.0, seed=3):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", 2.0 * torch.randn(2, n_feat, generator=g))     # fixed random Fourier matrix
        self.register_buffer("c", torch.tensor(c))                                # frozen physics parameter
        self.body = nn.Sequential(nn.Linear(2 * n_feat, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                  nn.Linear(width, 1))

    def forward(self, x, t):
        z = torch.cat([x, t], dim=1) @ self.B
        return self.body(torch.cat([torch.sin(z), torch.cos(z)], dim=1))


def loss_fn(model, x, t, x_ic, t_bc):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    u_x, u_t = torch.autograd.grad(u.sum(), (x, t), create_graph=True)
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t.sum(), t, create_graph=True)[0]
    pde = torch.mean((u_tt - model.c ** 2 * u_xx) ** 2)
    xi = x_ic.clone().requires_grad_(True)
    ti = torch.zeros_like(xi).requires_grad_(True)
    ui = model(xi, ti)
    ut0 = torch.autograd.grad(ui.sum(), ti, create_graph=True)[0]
    ic = torch.mean((ui - torch.sin(math.pi * xi)) ** 2) + torch.mean(ut0 ** 2)
    bc = torch.mean(model(torch.zeros_like(t_bc), t_bc) ** 2) + torch.mean(model(torch.ones_like(t_bc), t_bc) ** 2)
    return pde + 10 * ic + 10 * bc


torch.manual_seed(0)
x_c, t_c = torch.rand(2000, 1, device=DEV), torch.rand(2000, 1, device=DEV)
x_ic, t_bc = torch.rand(200, 1, device=DEV), torch.rand(200, 1, device=DEV)
batch = lambda i: (x_c, t_c, x_ic, t_bc)


def make():
    torch.manual_seed(1)
    model = FourierNet().to(DEV)
    return model, torch.optim.Adam(model.parameters(), lr=1e-3)


fast_loss = jaxsage.physics(loss_fn)

model, opt = make()
torch_run = timed(torch_loop(model, loss_fn, opt, batch))

model, opt = make()


def one(i):
    opt.zero_grad()
    loss = fast_loss(model, *batch(i))      # the compiled loss; backward() fills .grad as torch would
    loss.backward()
    opt.step()
    return loss.detach()


jax_run = timed(one)
sys.exit(report("03 wave, Fourier features, frozen c (@jaxsage.physics, Adam, fp32)", torch_run, jax_run, fast_loss))
