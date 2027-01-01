"""Muon for the hidden weights and AdamW for everything else.

From LibreYOLO26 (Apache-2.0). The orthogonalized update is adapted from Muon,
https://github.com/KellerJordan/Muon, Copyright (c) 2024 Keller Jordan, MIT. Its size is
scaled as in Moonlight (arXiv 2502.16982), so both parts share one learning rate.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

import torch
from torch import Tensor
from torch.optim.adamw import adamw

from ...training.distributed import get_world_size

logger = logging.getLogger(__name__)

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


def orthogonalize_all(updates: list[Tensor]) -> list[Tensor]:
    """Orthogonalize every update as a matrix. Those of the same shape run together, which is much faster."""
    shapes = defaultdict(list)
    for i, update in enumerate(updates):
        matrix = update.flatten(1)
        wide = matrix.shape[0] <= matrix.shape[1]
        matrix = matrix if wide else matrix.T
        shapes[matrix.shape, matrix.device].append((i, wide, matrix))
    results = list(updates)
    for items in shapes.values():
        matrices = orthogonalize(torch.stack([matrix for *_, matrix in items]).float())
        for (i, wide, _), matrix in zip(items, matrices):
            results[i] = (matrix if wide else matrix.T).reshape_as(updates[i])
    return results


class MuAdamW(torch.optim.Optimizer):
    """Groups with ``use_muon=True`` hold weights with two or more dimensions."""

    _recorded = None
    _can_record = True

    def __init__(self, params, lr=4e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, use_muon=False))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        muon = []
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params and group["use_muon"]:
                muon.append((params, group))
            elif params:
                self._adamw(params, group)
        if muon:
            self._muon(muon)
        return loss

    def _muon(self, groups):
        weights, updates, decays, sizes = [], [], [], []
        for params, group in groups:
            for p in params:
                if not self.state[p]:
                    self.state[p]["momentum_buffer"] = torch.zeros_like(p)
            grads = [p.grad for p in params]
            buffers = [self.state[p]["momentum_buffer"] for p in params]
            torch._foreach_lerp_(buffers, grads, 1 - MOMENTUM)
            updates += torch._foreach_lerp(grads, buffers, MOMENTUM)
            weights += params
            decays += [1 - group["lr"] * group["weight_decay"]] * len(params)
            sizes += [-group["lr"] * 0.2 * math.sqrt(max(len(p), p[0].numel())) for p in params]
        updates = self._orthogonalize(updates)
        torch._foreach_mul_(weights, decays)
        torch._foreach_add_(weights, torch._foreach_mul(updates, sizes))

    def _orthogonalize(self, updates):
        """Hundreds of small GPU calls take longer than their maths, so they are recorded once and replayed as one.

        Only on a single NVIDIA GPU. Several GPUs and AMD are not tested.
        """
        device = updates[0].device
        one_gpu = device.type == "cuda" and all(update.device == device for update in updates) and get_world_size() == 1
        if not (one_gpu and torch.version.cuda and self._can_record):
            self._recorded = None
            return orthogonalize_all(updates)
        key = [(device, update.shape, update.dtype) for update in updates]
        if self._recorded is None or self._recorded[0] != key:
            self._recorded = None
            try:
                self._recorded = key, *self._record(updates)
            except Exception as error:  # such as too little memory for the copies
                self._can_record = False
                logger.warning("The optimizer runs without a CUDA graph, which is slower: %s", repr(error))
        if self._recorded is None:  # after the except block, which keeps the failed recording in memory
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            return orthogonalize_all(updates)
        _, graph, inputs, outputs = self._recorded
        torch._foreach_copy_(inputs, updates)
        graph.replay()
        return outputs

    @staticmethod
    def _record(updates):
        with torch.cuda.device(updates[0].device):
            inputs = [torch.zeros_like(update) for update in updates]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                orthogonalize_all(inputs)  # CUDA needs one normal run on this stream before it can record
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            # The outer stream block restores the stream when recording fails.
            # thread_local, because the dataloader may pin memory in another thread.
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                outputs = orthogonalize_all(inputs)
        return graph, inputs, outputs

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
