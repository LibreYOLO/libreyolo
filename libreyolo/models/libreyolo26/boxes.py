"""Boxes on a grid of cells: from distances to boxes and back.

Positions are in cells: x to the right, y down, the middle of the first cell is
(0.5, 0.5). The distances of a box go from the middle of its cell to the left, top,
right and bottom side, and may be negative.

From LibreYOLO26 (Apache-2.0). Parts are adapted from MMDetection and MMRotate,
Copyright (c) OpenMMLab, Apache-2.0. The functions say which.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

MIN_SIDE = 0.001  # shortest side of a turned box, in cells


def cell_centers(sizes: Sequence, strides: Sequence[int], device=None) -> tuple[Tensor, Tensor]:
    """Middle [N, 2] and stride [N, 1] of every cell, grid by grid and row by row.

    Adapted from ``PointGenerator`` in MMDetection (Apache-2.0).
    """
    centers, cell_strides = [], []
    for (height, width), stride in zip(sizes, strides):
        columns = torch.arange(width, device=device, dtype=torch.float32) + 0.5
        rows = torch.arange(height, device=device, dtype=torch.float32) + 0.5
        x = columns.repeat(height)
        y = rows.unsqueeze(1).repeat(1, width).reshape(-1)
        centers.append(torch.stack([x, y], dim=1))
        cell_strides.append(torch.full_like(x, stride).unsqueeze(1))
    return torch.cat(centers), torch.cat(cell_strides)


def boxes_from_distances(distances: Tensor, centers: Tensor, scale: Tensor | float = 1.0) -> Tensor:
    """Corners [..., 4] from distances [..., 4], multiplied by ``scale``.

    Adapted from ``distance2bbox`` in MMDetection (Apache-2.0).
    """
    top_left = (centers - distances[..., :2]) * scale
    bottom_right = (centers + distances[..., 2:]) * scale
    return torch.cat([top_left, bottom_right], dim=-1)


def distances_from_boxes(boxes: Tensor, centers: Tensor) -> Tensor:
    """The way back from ``boxes_from_distances``, without scale.

    Adapted from ``bbox2distance`` in MMDetection (Apache-2.0).
    """
    return torch.cat([centers - boxes[..., :2], boxes[..., 2:] - centers], dim=-1)


def rotated_boxes_from_distances(
    distances: Tensor, direction: Tensor, centers: Tensor, strides: Tensor, eps: float = 1e-4
) -> tuple[Tensor, ...]:
    """Turned boxes from distances along their own sides and a direction vector.

    Returns x, y, width and height in pixels, and the cosine and sine, each [..., 1].
    """
    u, v = direction.split(1, dim=-1)
    inverse_length = torch.rsqrt(u * u + v * v + eps)
    cos, sin = u * inverse_length, v * inverse_length
    left, top, right, bottom = distances.split(1, dim=-1)
    cell_x, cell_y = centers.split(1, dim=-1)

    along = 0.5 * (right - left)
    across = 0.5 * (bottom - top)
    x = (cell_x + along * cos - across * sin) * strides
    y = (cell_y + along * sin + across * cos) * strides
    width = (left + right).clamp(min=MIN_SIDE) * strides
    height = (top + bottom).clamp(min=MIN_SIDE) * strides
    return x, y, width, height, cos, sin


def angle_from_direction(cos: Tensor, sin: Tensor) -> Tensor:
    """Angle in (-pi/2, pi/2) with one arctangent, whose input FP16 can hold."""
    safe = torch.where(cos >= 0.0, cos.clamp(min=1e-4), cos.clamp(max=-1e-4))
    return torch.atan(sin / safe)


def aligned_iou(pred: Tensor, target: Tensor, complete: bool = False, eps: float = 1e-7) -> Tensor:
    """IoU of boxes [..., 4] whose leading dimensions match or broadcast.

    With ``complete`` it is CIoU (Zheng et al., "Distance-IoU Loss", AAAI 2020).
    """
    pred_min, pred_max = pred.float().split(2, dim=-1)
    target_min, target_max = target.float().split(2, dim=-1)
    pred_w, pred_h = (pred_max - pred_min).clamp(min=eps).unbind(-1)
    target_w, target_h = (target_max - target_min).clamp(min=eps).unbind(-1)

    shared = torch.minimum(pred_max, target_max) - torch.maximum(pred_min, target_min)
    overlap = shared.clamp(min=0).prod(dim=-1)
    iou = overlap / (pred_w * pred_h + target_w * target_h - overlap + eps)
    if not complete:
        return iou

    around = torch.maximum(pred_max, target_max) - torch.minimum(pred_min, target_min)
    between = (pred_min + pred_max - target_min - target_max) / 2
    distance = between.square().sum(-1) / (around.square().sum(-1) + eps)
    v = 4 / math.pi**2 * (torch.atan(target_w / target_h) - torch.atan(pred_w / pred_h)).square()
    a = (v / (1 - iou + v + eps)).detach()
    return iou - distance - a * v
