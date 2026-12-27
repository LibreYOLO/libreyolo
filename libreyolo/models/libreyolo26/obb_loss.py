"""LibreYOLO26 loss for oriented boxes.

From LibreYOLO26 (https://github.com/LibreYOLO/libreyolo26, Apache-2.0).
Label assignment: TOOD (arXiv 2108.07755). Overlap: ProbIoU (arXiv 2106.06072). Angle
term: YOLO26 paper (arXiv 2606.03748), equations 14 and 15.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .boxes import cell_centers, rotated_boxes_from_distances
from .loss import ALPHA, BETA, BOX_WEIGHT, CLASS_WEIGHT, MIN_TINY_WEIGHT, TOP_K, flat

ANGLE_WEIGHT = 0.15
LENGTH_WEIGHT = 0.005
QUALITY_WEIGHT = 1.0
RETRY_REACH = 1.5  # cells


class OBBLoss(nn.Module):
    def __init__(self, strides):
        super().__init__()
        self.strides = strides

    def forward(self, raw: dict, targets: Tensor) -> dict:
        """``targets`` [B, M, 6] are class, x, y, width, height in pixels and angle. Class -1 is empty."""
        with torch.autocast(raw["boxes"][0].device.type, enabled=False):
            return self.loss(raw, targets.float())

    def loss(self, raw, targets):
        maps = raw["boxes"]
        centers, strides = cell_centers([m.shape[-2:] for m in maps], self.strides, maps[0].device)
        logits, directions, quality = flat(raw["scores"]), flat(raw["angles"]), flat(raw["quality"])[..., 0]
        boxes = torch.cat(rotated_boxes_from_distances(flat(maps), directions, centers, strides, eps=1e-8), dim=-1)
        found = [
            assign_rotated(p, b, centers * strides, strides, t[t[:, 0] >= 0])
            for p, b, t in zip(logits.detach().sigmoid(), boxes.detach(), targets)
        ]
        image = torch.cat([torch.full_like(f[0], i) for i, f in enumerate(found)])
        cell, classes, true, score, weight, overlap = (torch.cat(x) for x in zip(*found))

        total = score.sum().clamp(min=1.0)
        cls = (F.softplus(logits).sum() - (score * logits[image, cell, classes]).sum()) / total
        parts = {"cls": CLASS_WEIGHT * cls}
        if not len(cell):
            unused = (boxes.sum() + directions.sum() + quality.sum()) * 0.0
            return parts | {"box": unused, "quality": unused}

        pred = boxes[image, cell]
        apart = pred[:, 4] * true[:, 5] - pred[:, 5] * true[:, 4]
        along = pred[:, 4] * true[:, 4] + pred[:, 5] * true[:, 5]
        # The angle matters less for long boxes
        shape = torch.exp(-(true[:, 2] / true[:, 3]).log().square() / 9.0)
        length = directions[image, cell].square().sum(dim=-1).add(1e-8).sqrt()
        error = (
            1
            - prob_iou(pred, true)
            + ANGLE_WEIGHT * shape * 4 * (along * apart).square()
            + LENGTH_WEIGHT * (length - 1).square()
        )
        total = weight.sum().clamp(min=1.0)
        parts["box"] = BOX_WEIGHT * (error * weight).sum() / total
        error = F.binary_cross_entropy_with_logits(quality[image, cell], overlap, reduction="none")
        parts["quality"] = QUALITY_WEIGHT * (error * weight).sum() / total
        return parts


@torch.no_grad()
def assign_rotated(scores: Tensor, pred: Tensor, points: Tensor, strides: Tensor, targets: Tensor):
    """Best cells for the objects of one image.

    Returns for every positive cell: its number, class, box, class target, weight in the
    other losses and real overlap. Boxes are x, y, width, height, cosine and sine.
    """
    classes = targets[:, 0].long()
    size = targets[:, 3:5].clamp(min=1e-3)
    boxes = torch.cat((targets[:, 1:3], size, targets[:, 5:].cos(), targets[:, 5:].sin()), dim=1)
    area = size.prod(dim=1)
    finest = strides[:, 0] <= strides.min()
    step = strides.min()

    offset = points - boxes[:, None, :2]
    cos, sin = boxes[:, 4:5], boxes[:, 5:6]
    along = offset[..., 0] * cos + offset[..., 1] * sin
    across = offset[..., 1] * cos - offset[..., 0] * sin
    inside = (along.abs() <= size[:, :1] / 2) & (across.abs() <= size[:, 1:] / 2)
    # Small objects belong to the finest level. Without any cell they get the nearest one
    inside &= ~((size.amax(dim=1) < 2 * step) & ~(inside & finest).any(dim=1))[:, None]
    distance = offset.square().sum(dim=-1).masked_fill(~finest, torch.inf)
    rescued = ~inside.any(dim=1)
    if len(boxes):
        inside |= F.one_hot(distance.argmin(dim=1), len(points)).bool() & rescued[:, None]

    ranks, overlaps, metric, exact = (torch.zeros_like(offset[..., 0]) for _ in range(4))

    def measure(g, n):
        """Overlaps are only needed for candidates, which saves most of the memory."""
        p, e = prob_iou(boxes[g], pred[n]), exact_iou(boxes[g], pred[n])
        ranks[g, n] = (p + e) / 2
        overlaps[g, n] = 0.25 * p + 0.75 * e
        exact[g, n] = e
        metric[g, n] = scores[n, classes[g]] ** ALPHA * ranks[g, n] ** BETA

    measure(*inside.nonzero(as_tuple=True))
    best, index = metric.topk(min(TOP_K, len(points)), dim=1)
    positive = torch.zeros_like(inside).scatter_(1, index, best > 0)
    missed = (~positive.any(dim=1)).nonzero()[:, 0]
    if len(missed):
        positive[missed, (ranks + 2.0 * inside)[missed].argmax(dim=1)] = True

    # A contested cell goes to the smallest object on the finest level, else to the best
    contested = (positive.sum(dim=0) > 1).nonzero()[:, 0]
    if len(contested):
        claims = positive[:, contested]
        claim = torch.where(finest[contested], -area[:, None], overlaps[:, contested])
        owner = claim.masked_fill(~claims, -torch.inf).argmax(dim=0)
        positive[:, contested] = F.one_hot(owner, len(boxes)).T.bool()

    # Who lost everything may take a free cell nearby, the smallest object first
    lost = (~positive.any(dim=1)).nonzero()[:, 0]
    if len(lost):
        lost = lost[area[lost].argsort()]
        far = distance[lost].masked_fill(positive.any(dim=0), torch.inf)
        far[far > (RETRY_REACH * step) ** 2] = torch.inf
        near, options = far.topk(min(16, far.shape[1]), dim=1, largest=False)
        taken, pairs = set(), []
        for g, distances, cells in zip(lost.tolist(), near.tolist(), options.tolist()):
            free = next((n for d, n in zip(distances, cells) if d < float("inf") and n not in taken), None)
            if free is not None:
                taken.add(free)
                pairs.append((g, free))
        if pairs:
            g, n = torch.tensor(pairs, device=points.device).T
            positive[g, n] = True
            rescued[g] = True
            measure(g, n)

    owner, cell = positive.nonzero(as_tuple=True)
    most = (metric * positive).amax(dim=1).clamp(min=1e-9)
    score = metric[owner, cell] / most[owner] * (overlaps * positive).amax(dim=1)[owner]
    score = score.clamp(0.0, 1.0)
    weight = torch.where(rescued[owner], score.clamp(min=MIN_TINY_WEIGHT), score)
    return cell, classes[owner], boxes[owner], score, weight, exact[owner, cell]


def prob_iou(a: Tensor, b: Tensor, eps: float = 1e-7) -> Tensor:
    """ProbIoU of boxes [K, 6]: how much their Gaussians have in common."""
    va, vb = (x[:, 2:4].clamp(min=1e-3).square() / 12 for x in (a, b))
    (ca, sa), (cb, sb) = a[:, 4:6].unbind(1), b[:, 4:6].unbind(1)
    xx = va[:, 0] * ca**2 + va[:, 1] * sa**2 + vb[:, 0] * cb**2 + vb[:, 1] * sb**2
    yy = va[:, 0] * sa**2 + va[:, 1] * ca**2 + vb[:, 0] * sb**2 + vb[:, 1] * cb**2
    xy = (va[:, 0] - va[:, 1]) * sa * ca + (vb[:, 0] - vb[:, 1]) * sb * cb
    dx, dy = (a[:, :2] - b[:, :2]).unbind(1)
    # Determinant of the sum from positive terms, accurate for very long boxes too
    same, turned = (ca * cb + sa * sb).square(), (sa * cb - ca * sb).square()
    both = (
        va.prod(1)
        + vb.prod(1)
        + (va[:, 0] * vb[:, 1] + va[:, 1] * vb[:, 0]) * same
        + (va[:, 0] * vb[:, 0] + va[:, 1] * vb[:, 1]) * turned
    ).clamp(min=eps)
    moved = 0.25 * (yy * dx**2 + xx * dy**2 - 2 * xy * dx * dy) / both
    alone = (va.prod(1) * vb.prod(1)).sqrt().clamp(min=eps)
    distance = moved + 0.5 * (0.25 * both / alone).clamp(min=1.0).log()
    return 1 - (1 - torch.exp(-distance.clamp(0.0, 100.0))).clamp(min=eps).sqrt()


def exact_iou(a: Tensor, b: Tensor) -> Tensor:
    """Real overlap of turned boxes [K, 6]. Not for gradients.

    The shared area is a polygon. Its corners are corners of one box inside the other, or
    points where two sides cross.
    """
    shift = b[:, :2] - a[:, :2]
    corners_a, corners_b = _corners(a), _corners(b) + shift[:, None]
    in_b, in_a = _contains(b, corners_a - shift[:, None]), _contains(a, corners_b)

    start_a, start_b = corners_a[:, :, None], corners_b[:, None]
    side_a = corners_a.roll(-1, 1)[:, :, None] - start_a
    side_b = corners_b.roll(-1, 1)[:, None] - start_b
    cross = _cross(side_a, side_b)
    safe = torch.where(cross.abs() > 1e-7, cross, 1.0)
    t = _cross(start_b - start_a, side_b) / safe
    u = _cross(start_b - start_a, side_a) / safe
    meet = (cross.abs() > 1e-7) & (t > -1e-5) & (t < 1 + 1e-5) & (u > -1e-5) & (u < 1 + 1e-5)
    crossings = start_a + t.clamp(0, 1)[..., None] * side_a

    points = torch.cat((corners_a, corners_b, crossings.flatten(1, 2)), dim=1)
    used = torch.cat((in_b, in_a, meet.flatten(1)), dim=1)
    count = used.sum(dim=1)
    middle = (points * used[..., None]).sum(dim=1) / count.clamp(min=1)[:, None]
    away = points - middle[:, None]
    order = torch.atan2(away[..., 1], away[..., 0]).masked_fill(~used, 10.0).argsort(dim=1)
    points = points.gather(1, order[..., None].expand(-1, -1, 2))
    points = torch.where(used.gather(1, order)[..., None], points, points[:, :1])
    shared = _cross(points, points.roll(-1, 1)).sum(dim=1).abs() / 2 * (count >= 3)
    return (shared / (a[:, 2:4].prod(1) + b[:, 2:4].prod(1) - shared).clamp(min=1e-7)).clamp(0.0, 1.0)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _corners(boxes: Tensor) -> Tensor:
    """Corners [K, 4, 2] around the middle of the box."""
    w, h, cos, sin = (boxes[:, i, None] for i in (2, 3, 4, 5))
    x = w / 2 * boxes.new_tensor([-1, 1, 1, -1])
    y = h / 2 * boxes.new_tensor([-1, -1, 1, 1])
    return torch.stack((x * cos - y * sin, x * sin + y * cos), dim=-1)


def _contains(boxes: Tensor, points: Tensor) -> Tensor:
    w, h, cos, sin = (boxes[:, i, None] for i in (2, 3, 4, 5))
    x, y = points.unbind(-1)
    return ((x * cos + y * sin).abs() <= w / 2 + 1e-4) & ((y * cos - x * sin).abs() <= h / 2 + 1e-4)
