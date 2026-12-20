"""Largest-magnitude Hessian eigenvalue of the training loss (power iteration with Hessian-vector products), for E4.

Plain gradient descent with step lr is stable on a quadratic only if lr < 2 / lambda_max; heavy-ball momentum beta
moves the bound to 2 (1 + beta) / lambda_max.

The estimate runs until the Rayleigh quotient changes by less than `tol` (relative) over 5 iterations, or `iters`
iterations. The result reports whether it converged, how symmetric the Hessian-vector products are numerically
(|v.Hu - u.Hv| / |v.Hu| for two random vectors; large values mean the curvature is noise-dominated), the gradient
norm, and the loss on the same batch (so the loss before and after training can be compared on identical inputs).
"""
import math
import random

import torch
import torch.nn.functional as F

from . import data


def curvature_batch(task, batch, seed, sizes=None):
    rng = random.Random(seed)
    sizes = sizes or data.SIZES[task]["check"]
    return [data.make_example(task, rng.choice(sizes), rng) for _ in range(batch)]


def top_eigenvalue(net, task, batch=256, iters=200, tol=1e-4, seed=0, sizes=None):
    """Returns a dict: lam (signed Rayleigh quotient of the converged vector), converged, iters, sym, gnorm, loss."""
    dev = next(net.parameters()).device
    tok, L, y = data.collate(curvature_batch(task, batch, seed, sizes), dev)
    params = [p for p in net.parameters()]
    loss = F.cross_entropy(net(tok, L), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    gnorm = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)))
    gen = torch.Generator().manual_seed(seed)

    def rand():
        v = [torch.randn(p.shape, generator=gen, dtype=p.dtype).to(dev) for p in params]
        n = torch.sqrt(sum((x * x).sum() for x in v))
        return [x / n for x in v]

    def hvp(v):
        return torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)

    dot = lambda a, b: float(sum((x * z).sum() for x, z in zip(a, b)))
    u, w = rand(), rand()
    vhu, uhv = dot(w, hvp(u)), dot(u, hvp(w))
    sym = abs(vhu - uhv) / max(abs(vhu), 1e-300)
    v, hist, converged, it = u, [], False, 0
    for it in range(1, iters + 1):
        hv = hvp(v)
        lam = dot(hv, v)
        n = math.sqrt(max(dot(hv, hv), 0.0))
        if not math.isfinite(lam) or not math.isfinite(n) or n == 0:
            return {"lam": float("nan"), "converged": False, "iters": it, "sym": sym, "gnorm": gnorm,
                    "loss": float(loss.detach())}
        v = [x / n for x in hv]
        hist.append(lam)
        if len(hist) > 5 and abs(hist[-1] - hist[-6]) <= tol * abs(hist[-1]):
            converged = True
            break
    return {"lam": hist[-1], "converged": converged, "iters": it, "sym": sym, "gnorm": gnorm,
            "loss": float(loss.detach())}


@torch.no_grad()
def batch_loss(net, task, batch=256, seed=0):
    """Loss on the same fixed batch top_eigenvalue uses (no curvature), for before/after comparisons."""
    dev = next(net.parameters()).device
    tok, L, y = data.collate(curvature_batch(task, batch, seed), dev)
    return float(F.cross_entropy(net(tok, L), y))
