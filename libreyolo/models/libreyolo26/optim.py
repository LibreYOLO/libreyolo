"""Muon for the hidden weights and AdamW for everything else.

From LibreYOLO26 (Apache-2.0). The orthogonalized update is adapted from Muon,
https://github.com/KellerJordan/Muon, Copyright (c) 2024 Keller Jordan, MIT. Its size is
scaled as in Moonlight (arXiv 2502.16982), so both parts share one learning rate.
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch import Tensor
from torch.optim.adamw import adamw

NEWTON_STEPS = 5
MOMENTUM = 0.95


def orthogonalize(matrices: Tensor) -> Tensor:
    """Nearly orthogonal matrices [K, rows, cols] with rows <= cols, by Newton-Schulz steps."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrices / (matrices.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(NEWTON_STEPS):
        square = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(square, square, square, beta=b, alpha=c), x, beta=a)
    return x


class MuAdamW(torch.optim.Optimizer):
    """Groups with ``use_muon=True`` hold weights with two or more dimensions."""

    def __init__(self, params, lr=4e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, use_muon=False))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                (self._muon if group["use_muon"] else self._adamw)(params, group)
        return loss

    def _muon(self, params, group):
        # Weights of the same shape run together, which is much faster
        shapes = defaultdict(list)
        for p in params:
            state = self.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p)
            state["momentum_buffer"].lerp_(p.grad, 1 - MOMENTUM)
            update = p.grad.lerp(state["momentum_buffer"], MOMENTUM).flatten(1)
            wide = update.shape[0] <= update.shape[1]
            update = update if wide else update.T
            shapes[update.shape].append((p, wide, update))
        for shape, items in shapes.items():
            updates = orthogonalize(torch.stack([u for _, _, u in items]).float())
            size = group["lr"] * 0.2 * math.sqrt(max(shape))
            for (p, wide, _), update in zip(items, updates):
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_((update if wide else update.T).reshape_as(p), alpha=-size)

    def _adamw(self, params, group):
        for p in params:
            state = self.state[p]
            if not state:
                state["step"] = torch.zeros(())
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
        states = [self.state[p] for p in params]
        adamw(
            params,
            [p.grad for p in params],
            [s["exp_avg"] for s in states],
            [s["exp_avg_sq"] for s in states],
            [],
            [s["step"] for s in states],
            foreach=params[0].is_cuda,
            amsgrad=False,
            beta1=group["betas"][0],
            beta2=group["betas"][1],
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=False,
        )


# Outputs and connections that start at zero stay with AdamW
_NOT_MUON = (
    "_preds.",
    "ctx_s",
    ".box_to_",
    ".p2_to_box.",
    ".kpt_pose_projs.",
    ".proto.out_proj.",
    ".out.",
    "head.dcc.",
    "head.fc.",
)


def uses_muon(name: str, param: Tensor) -> bool:
    if param.ndim < 2 or min(param.shape[:2]) <= 1 or any(part in name for part in _NOT_MUON):
        return False
    return not (".box_towers." in name and param.shape[-2:] == (1, 1))


def parameter_groups(model, lr: float, weight_decay: float, multipliers: dict[str, float], muon: bool) -> list[dict]:
    """Groups by learning rate, optimizer and weight decay.

    ``multipliers`` maps the start of a parameter name to its learning rate factor.
    """
    groups = defaultdict(list)
    for name, param in model.named_parameters():
        if param.requires_grad:
            factor = next((m for start, m in multipliers.items() if name.startswith(start)), 1.0)
            decay = param.ndim > 1 and not name.endswith(".bias")
            groups[factor, muon and uses_muon(name, param), decay].append(param)
    return [
        {"params": params, "lr": lr * factor, "lr_mult": factor, "use_muon": use_muon,
         "weight_decay": weight_decay if decay else 0.0}
        for (factor, use_muon, decay), params in groups.items()
    ]
