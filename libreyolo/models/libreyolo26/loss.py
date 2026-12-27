"""LibreYOLO26 losses for detection and segmentation, and the label assignment.

From LibreYOLO26 (https://github.com/LibreYOLO/libreyolo26, Apache-2.0).
Label assignment: TOOD (Feng et al., ICCV 2021), with the handling of tiny objects from
the YOLO26 paper (arXiv 2606.03748). Predicted mask quality: Mask Scoring R-CNN.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .boxes import aligned_iou, boxes_from_distances, cell_centers, distances_from_boxes

TOP_K = 10
ALPHA, BETA = 0.5, 6.0
TINY = 8.0  # pixels
MIN_TINY_WEIGHT = 0.05
BOX_WEIGHT, CLASS_WEIGHT, L1_WEIGHT = 7.5, 0.5, 0.75
# Objects times images that are assigned at once. Keeps memory in check, same result.
MAX_ASSIGNED = 768


@dataclass
class Targets:
    """Padded labels of a batch: classes [B, M], boxes [B, M, 4] in pixels, valid [B, M]."""

    classes: Tensor
    boxes: Tensor
    valid: Tensor

    @classmethod
    def from_batch(cls, targets: Tensor, height: int, width: int) -> "Targets":
        """From rows of class, x1, y1, x2, y2 in [0, 1]. Class -1 is an empty row."""
        valid = targets[..., 0] >= 0
        most = max(1, int(valid.sum(dim=1).max()))
        targets, valid = targets[:, :most], valid[:, :most]
        boxes = targets[..., 1:5].float() * targets.new_tensor([width, height, width, height])
        return cls(targets[..., 0].long().clamp(min=0), boxes, valid)


@dataclass
class Assignment:
    """For every cell: is it positive, which object, its class, box and weight."""

    positive: Tensor  # [B, N]
    index: Tensor  # [B, N]
    classes: Tensor  # [B, N]
    boxes: Tensor  # [B, N, 4]
    quality: Tensor  # [B, N], target of the class score
    weight: Tensor  # [B, N], weight in the other losses


def flat(outputs: list[Tensor]) -> Tensor:
    return torch.cat([x.flatten(2) for x in outputs], dim=2).float().transpose(1, 2)


@torch.no_grad()
def assign(logits, boxes, points, strides, targets: Targets, *, small_first=False, prior=None, rerank=None) -> Assignment:
    """Give every object its best cells.

    ``small_first`` gives a contested cell of the finest level to the smallest object.
    ``prior(points, batch)`` returns a factor [B, M, N] for the ranking. ``rerank``
    changes the ranking only, not the class target.
    """
    count = max(4, MAX_ASSIGNED // targets.valid.shape[1])
    parts = []
    for start in range(0, len(logits), count):
        part = slice(start, start + count)
        parts.append(
            _assign(logits[part], boxes[part], points, strides, targets, part, small_first, prior, rerank)
        )
    return Assignment(*(torch.cat(x) for x in zip(*parts)))


def _assign(logits, pred_boxes, points, strides, targets, part, small_first, prior, rerank):
    gt_boxes, gt_classes, valid = targets.boxes[part], targets.classes[part], targets.valid[part]
    low, high = gt_boxes[..., None, :2], gt_boxes[..., None, 2:]
    size, middle = (high - low).clamp(min=0), (low + high) / 2
    finest = strides[:, 0] <= strides.min()

    # Cells inside each object. Tiny ones only use the finest level, with a wider reach
    # and, if nothing else is left, the nearest cell.
    tiny = (size < TINY).any(dim=-1)
    inside = ((points > low + 1e-9) & (points < high - 1e-9)).all(dim=-1) & (~tiny | finest)
    reach = torch.where(size < TINY, TINY, size / 2)
    near = ((points - middle).abs() < reach).all(dim=-1) & tiny & finest
    distance = (points - middle).square().sum(dim=-1).masked_fill(~finest, torch.inf)
    nearest = F.one_hot(distance.argmin(dim=-1), len(points)).bool() & ~(inside | near).any(dim=-1, keepdim=True)
    rescued = (near | nearest) & ~inside
    candidates = (inside | rescued) & valid[..., None]
    lenient = candidates & rescued.any(dim=-1, keepdim=True)

    ious = aligned_iou(gt_boxes[:, :, None], pred_boxes[:, None]).clamp(min=0)
    scores = logits.transpose(1, 2).gather(1, gt_classes[..., None].expand(-1, -1, len(points))).sigmoid()
    fair_ious = torch.where(lenient, ious.clamp(min=0.05), ious)
    fair_scores = torch.where(lenient, scores.clamp(min=1e-3), scores)
    metric = fair_scores**ALPHA * fair_ious**BETA * candidates
    if prior is not None:
        metric = metric * prior(points, part)
    ranking = metric if rerank is None else rerank(metric, fair_ious, part)

    best, index = ranking.topk(min(TOP_K, len(points)), dim=-1)
    positive = torch.zeros_like(candidates).scatter_(-1, index, best > 0) & candidates

    # A cell belongs to one object: the best overlap, or the smallest
    claim = ious
    if small_first:
        area = size.prod(dim=-1).clamp(min=1.0)
        claim = torch.where(finest, 1e6 / area + ious, ious)
    owner = claim.masked_fill(~positive, -1.0).argmax(dim=1)
    positive &= F.one_hot(owner, positive.shape[1]).transpose(1, 2).bool()

    taken = positive.any(dim=1)
    metric = metric * positive
    most = metric.amax(dim=-1, keepdim=True)
    share = torch.where(most > 0, metric / most.clamp(min=torch.finfo(metric.dtype).tiny), 0.0)
    quality = (share * (ious * positive).amax(dim=-1, keepdim=True)).amax(dim=1)
    helped = (lenient & positive).any(dim=1)
    weight = torch.where(helped, quality.clamp(min=MIN_TINY_WEIGHT), quality) * taken
    owner = owner * taken
    boxes = gt_boxes.gather(1, owner[..., None].expand(-1, -1, 4))
    return taken, owner, gt_classes.gather(1, owner), boxes, quality, weight


class DetectionLoss(nn.Module):
    """Class scores (BCE), overlap (CIoU) and distances (L1)."""

    small_first = False

    def __init__(self, strides):
        super().__init__()
        self.strides = strides

    def grid(self, raw: dict) -> tuple[Tensor, Tensor]:
        maps = raw["boxes"]
        return cell_centers([m.shape[-2:] for m in maps], self.strides, maps[0].device)

    def detection(self, raw: dict, targets: Targets, **rules) -> tuple[Assignment, dict, Tensor]:
        centers, strides = self.grid(raw)
        distances, logits = flat(raw["boxes"]), flat(raw["scores"])
        boxes = boxes_from_distances(distances, centers)
        points = centers * strides
        match = assign(
            logits.detach(), boxes.detach() * strides, points, strides, targets, small_first=self.small_first, **rules
        )
        # The same as BCE against a target that is zero except for the assigned class
        own = logits.gather(2, match.classes[..., None])[..., 0]
        cls = (F.softplus(logits).sum() - (match.quality * own).sum()) / match.quality.sum().clamp(min=1.0)

        weight, total = match.weight, match.weight.sum().clamp(min=1.0)
        gt_boxes = match.boxes / strides
        box = ((1 - aligned_iou(boxes, gt_boxes, complete=True)) * weight).sum() / total
        l1 = ((distances - distances_from_boxes(gt_boxes, centers)).abs().mean(dim=-1) * weight).sum() / total
        parts = {"box": BOX_WEIGHT * box, "cls": CLASS_WEIGHT * cls, "l1": L1_WEIGHT * l1}
        return match, parts, boxes * strides

    def forward(self, raw: dict, targets: Targets) -> dict:
        with torch.autocast(raw["boxes"][0].device.type, enabled=False):
            return self.detection(raw, targets)[1]


class SegmentationLoss(DetectionLoss):
    """Adds masks at stride 4, a close-up of each object, their quality and a class map.

    ``masks`` [B, M, H, W] are 0 or 1 at stride 2 or finer.
    """

    small_first = True
    mask_weight = 7.5
    dice_weight = 0.5
    closeup_weight = 0.8
    edge_weight = 1.5
    quality_weight = 1.0
    semantic_weight = 0.5
    prior_weight = 0.15
    closeup_size = 64
    closeup_margin = 1.125

    def forward(self, raw: dict, targets: Targets, masks: Tensor) -> dict:
        with torch.autocast(raw["boxes"][0].device.type, enabled=False):
            return self.segmentation(raw, targets, masks)

    def segmentation(self, raw, targets, masks):
        protos = raw["protos"].float()
        size = protos.shape[-2:]
        masks = F.pad(masks, (0, 0, 0, 0, 0, max(0, targets.valid.shape[1] - masks.shape[1])))
        masks = masks[:, : targets.valid.shape[1]]
        soft = torch.cat([F.interpolate(m[None].float(), size=size, mode="area") for m in masks])
        scale = size[1] / (raw["boxes"][0].shape[-1] * self.strides[0])  # pixels to prototypes

        def inside_mask(points, part):
            """Prefer cells whose middle is on the object and not only in its box."""
            x, y = (points * scale).long().unbind(-1)
            on = soft[part][:, :, y.clamp(max=size[0] - 1), x.clamp(max=size[1] - 1)]
            has_mask = soft[part].amax(dim=(2, 3)) > 0.05
            return torch.where(has_mask[..., None], 1 - self.prior_weight * (1 - on), 1.0)

        match, parts, _ = self.detection(raw, targets, prior=inside_mask)
        coefficients, quality = flat(raw["masks"]), flat(raw["quality"])[..., 0]
        zero = coefficients.sum() * 0.0 + protos.sum() * 0.0 + quality.sum() * 0.0
        mask, mask_total, scored = zero, 0.0, zero
        closeup, closeup_total = zero, 0.0
        for i, positive in enumerate(match.positive):
            if not positive.any():
                continue
            objects, weight = match.index[i][positive], match.weight[i][positive]
            c = coefficients[i][positive]
            logits = torch.einsum("km,mhw->khw", c, protos[i])
            window = _windows(match.boxes[i][positive] * scale, size)
            target = soft[i][objects] * window
            weight_here = weight * (target.sum(dim=(1, 2)) > 0.01)
            error = F.binary_cross_entropy_with_logits(logits, soft[i][objects], reduction="none") * window
            error = error.sum(dim=(1, 2)) / window.sum(dim=(1, 2)).clamp(min=1.0)
            error = error + self.dice_weight * _dice(logits.sigmoid() * window, target)
            mask = mask + (error * weight_here).sum()
            mask_total = mask_total + weight_here.sum()

            with torch.no_grad():
                a, b = (logits > 0) & (window > 0), target > 0.5
                overlap = (a & b).sum(dim=(1, 2)) / (a | b).sum(dim=(1, 2)).clamp(min=1)
            error = F.binary_cross_entropy_with_logits(quality[i][positive], overlap, reduction="none")
            scored = scored + (error * weight_here).sum()

            error, total = self.closeup(c, weight, objects, protos[i], masks[i], targets.boxes[i], scale)
            closeup, closeup_total = closeup + error, closeup_total + total

        mask_total = max(1.0, float(mask_total))
        mask = mask / mask_total + self.closeup_weight * closeup / max(1.0, float(closeup_total))
        parts["mask"] = self.mask_weight * mask
        parts["quality"] = self.quality_weight * scored / mask_total
        parts["semantic"] = self.semantic_weight * self.semantic(raw["semantic"].float(), soft, targets)
        return parts

    def closeup(self, coefficients, weight, objects, protos, masks, boxes, scale):
        """The masks again, in a square around each object, with more weight on the edges."""
        ids, group = objects.unique(return_inverse=True)
        order = group.argsort()
        counts = group.bincount().tolist()
        coefficients, weight = (
            nn.utils.rnn.pad_sequence(x[order].split(counts), batch_first=True) for x in (coefficients, weight)
        )
        middle = (boxes[ids, :2] + boxes[ids, 2:]) / 2
        side = ((boxes[ids, 2:] - boxes[ids, :2]) * self.closeup_margin).clamp(min=1.0)
        steps = (torch.arange(self.closeup_size, device=boxes.device) + 0.5) / self.closeup_size - 0.5
        grid = torch.stack(torch.meshgrid(steps, steps, indexing="xy"), dim=-1)
        grid = middle[:, None, None] + grid * side[:, None, None]
        whole = boxes.new_tensor([protos.shape[-1], protos.shape[-2]]) / scale
        grid = grid / whole * 2 - 1
        features = F.grid_sample(protos[None], grid.flatten(0, 1)[None], align_corners=False)[0]
        features = features.unflatten(1, (len(ids), -1))
        target = F.grid_sample(masks[ids][:, None].float(), grid, align_corners=False)
        logits = torch.einsum("gkm,mghw->gkhw", coefficients, features)
        with torch.no_grad():
            edges = F.max_pool2d(target, 3, 1, 1) + F.max_pool2d(-target, 3, 1, 1)
            focus = 1 + self.edge_weight * edges
            focus = focus / focus.sum(dim=(2, 3), keepdim=True)
        target = target.expand_as(logits)
        error = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * focus).sum(dim=(2, 3))
        error = error + self.dice_weight * _dice(logits.sigmoid(), target)
        weight = weight * (target[:, :1].sum(dim=(2, 3)) > 0.25)
        return (error * weight).sum(), weight.sum()

    def semantic(self, logits, masks, targets):
        """Class of every pixel, a helper only for training (arXiv 2606.03748, 3.4.1)."""
        with torch.no_grad():
            small = F.adaptive_max_pool2d(masks, logits.shape[-2:]) * targets.valid[..., None, None]
            index = targets.classes[..., None, None].expand_as(small)
            target = torch.zeros_like(logits).scatter_reduce_(1, index, small, reduce="amax")
        error = F.binary_cross_entropy_with_logits(logits, target)
        dims = (0, 2, 3)
        probs = logits.sigmoid()
        dice = 1 - (2 * (probs * target).sum(dims) + 1) / (probs.sum(dims) + target.sum(dims) + 1)
        present = target.sum(dims) > 0.5
        return 0.5 * error + 0.5 * (dice * present).sum() / present.sum().clamp(min=1)


def _windows(boxes: Tensor, size) -> Tensor:
    """1 inside each box and 0 outside, [K, H, W]."""
    x = torch.arange(size[1], device=boxes.device) + 0.5
    y = torch.arange(size[0], device=boxes.device) + 0.5
    x1, y1 = boxes[:, :2, None, None].floor().unbind(1)
    x2, y2 = boxes[:, 2:, None, None].ceil().unbind(1)
    return ((x >= x1) & (x <= x2) & (y[:, None] >= y1) & (y[:, None] <= y2)).float()


def _dice(probs: Tensor, target: Tensor) -> Tensor:
    dims = (-2, -1)
    return 1 - (2 * (probs * target).sum(dims) + 1) / (probs.sum(dims) + target.sum(dims) + 1)
