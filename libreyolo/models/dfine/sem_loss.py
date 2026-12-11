"""Semantic segmentation loss of D-FINE-seg.

Port of ``SemSegCriterion`` from ArgoHA/D-FINE-seg (Apache-2.0, commit
87169a0, ``dfine_seg/model/sem_seg_criterion.py``) with the weights of its
``SemSegCriterion.weight_dict`` (``dfine_seg/model/configs.py``):

    loss = 1.0 * CE(logits) + 1.0 * soft Dice(logits) + 0.4 * CE(aux logits)

Pixels equal to ``ignore_index`` are left out of every term, and a batch whose
pixels are all ignored contributes an exact, still connected zero. Upstream's
optional per-class CE weights, label smoothing and channel-wise distillation
are off in its recipe and are not ported.

The one-hot target is built with ``scatter_`` instead of ``F.one_hot``: the
values are the same exact zeros and ones, so the result is bitwise equal, but
no ``int64`` tensor of shape ``[B, H, W, C]`` is allocated.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

IGNORE_INDEX = 255

# Upstream ``models[...]["SemSegCriterion"]["weight_dict"]``.
LOSS_WEIGHTS: dict[str, float] = {"loss_ce": 1.0, "loss_dice": 1.0, "loss_aux": 0.4}


def soft_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Multi-class soft Dice over the batch, ignored pixels masked out.

    Probabilities and one-hot targets are summed over batch and space per
    class; a class absent from both gets Dice 1 (zero loss) through the +1
    smoothing, and the loss is one minus the mean Dice over classes.
    """
    prob = logits.softmax(1)
    one_hot = torch.zeros_like(prob).scatter_(
        1, torch.where(valid, target, 0).unsqueeze(1), 1.0
    )
    weight = valid.unsqueeze(1).to(prob.dtype)
    prob, one_hot = prob * weight, one_hot * weight
    inter = (prob * one_hot).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
    dice = (2 * inter + 1.0) / (denom + 1.0)
    return 1.0 - dice.mean()


class DFINESemLoss(nn.Module):
    """CE + soft Dice on the main logits, plus aux CE when the aux head ran.

    ``outputs`` is the dict the semantic network returns: ``semantic_logits``
    and, in training mode, ``semantic_logits_aux``, both ``[B, C, H, W]`` at
    the target resolution. Every term is computed in float32. Returns the
    weighted terms and their sum as ``total_loss``.
    """

    def __init__(
        self,
        ignore_index: int = IGNORE_INDEX,
        weights: Mapping[str, float] | None = None,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.weights = dict(LOSS_WEIGHTS if weights is None else weights)

    def forward(
        self, outputs: Mapping[str, torch.Tensor], target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        logits = outputs["semantic_logits"].float()
        aux = outputs.get("semantic_logits_aux")
        valid = target != self.ignore_index
        if not bool(valid.any()):
            zero = logits.sum() * 0.0
            losses = {"loss_ce": zero, "loss_dice": zero}
            if aux is not None:
                losses["loss_aux"] = aux.float().sum() * 0.0
        else:
            losses = {
                "loss_ce": F.cross_entropy(
                    logits, target, ignore_index=self.ignore_index
                ),
                "loss_dice": soft_dice_loss(logits, target, valid),
            }
            if aux is not None:
                losses["loss_aux"] = F.cross_entropy(
                    aux.float(), target, ignore_index=self.ignore_index
                )
        losses = {key: value * self.weights[key] for key, value in losses.items()}
        # Upstream's training step sums the weighted terms in this order.
        losses["total_loss"] = sum(losses.values())
        return losses

    def pixel_loss(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Validation loss on aligned logits: the CE + Dice part of training.

        Eval mode runs no aux head, so this is comparable to the training
        ``loss_ce + loss_dice`` components rather than to the total. The Dice
        sums run over the validation batch, as in training.
        """
        return self({"semantic_logits": logits}, mask)["total_loss"]


__all__ = ["IGNORE_INDEX", "LOSS_WEIGHTS", "DFINESemLoss", "soft_dice_loss"]
