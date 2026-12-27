"""The training loss on validation images, for ``val_loss=True``."""

from __future__ import annotations

import torch
from torch import Tensor

from ..base.validation_loss import check_padded_targets, valid_target_mask
from .boxes import cell_centers, distances_from_boxes
from .loss import DetectionLoss, Targets


class DetectionValidationLoss:
    """Turns the final boxes and scores back into what the training loss takes."""

    def __init__(self, strides, num_classes: int, max_labels: int):
        self.loss = DetectionLoss(strides)
        self.num_classes = num_classes
        self.max_labels = max_labels

    @torch.no_grad()
    def __call__(self, predictions, targets: Tensor, *, image_size: tuple[int, int]) -> dict:
        boxes, scores = predictions[:2]
        sizes = [(image_size[0] // stride, image_size[1] // stride) for stride in self.loss.strides]
        cells = [height * width for height, width in sizes]
        centers, strides = cell_centers(sizes, self.loss.strides, boxes.device)

        def maps(x: Tensor) -> list[Tensor]:
            return [part.transpose(1, 2).unflatten(2, size) for part, size in zip(x.split(cells, dim=1), sizes)]

        raw = {
            "boxes": maps(distances_from_boxes(boxes / strides, centers)),
            "scores": maps(scores.clamp(1e-30, 1 - 6e-8).logit()),
        }
        parts = self.loss(raw, self.targets(targets.to(boxes.device)))
        return {"loss": sum(parts.values()), **{f"loss/{name}": value for name, value in parts.items()}}

    def targets(self, rows: Tensor) -> Targets:
        """From rows of x1, y1, x2, y2 in pixels and class."""
        check_padded_targets(rows, family="LibreYOLO26")
        rows = rows[:, : self.max_labels]
        valid = valid_target_mask(rows)
        used = valid.any(dim=0).nonzero()
        rows, valid = (x[:, : int(used[-1]) + 1 if len(used) else 1] for x in (rows, valid))
        classes = rows[..., 4].long() * valid
        if (classes < 0).any() or (classes >= self.num_classes).any():
            raise ValueError(f"A label has a class outside of 0 to {self.num_classes - 1}.")
        return Targets(classes, rows[..., :4].float(), valid)
