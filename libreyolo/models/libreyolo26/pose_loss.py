"""LibreYOLO26 pose loss.

From LibreYOLO26 (https://github.com/LibreYOLO/libreyolo26, Apache-2.0).
``likelihood`` is adapted from ``MLECCLoss`` (RTMO) and ``heatmap`` from
``FocalHeatmapLoss`` in OpenMMLab MMPose, Copyright (c) OpenMMLab, Apache-2.0.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .keypoints import CoordinateClassifier
from .loss import BETA, TOP_K, DetectionLoss, Targets, flat

# Labels in YOLO format have no outline. Same factor as the other pose families here.
AREA_OF_BOX = 0.53
HEATMAP_RADIUS = 7


@dataclass
class PoseTargets(Targets):
    points: Tensor  # [B, M, K, 2] in pixels
    visible: Tensor  # [B, M, K]
    areas: Tensor  # [B, M]

    @classmethod
    def from_batch(cls, targets: Tensor, height: int = 0, width: int = 0) -> "PoseTargets":
        """From rows of class, x, y, width, height and (x, y, visibility) per keypoint, in pixels."""
        targets = targets.float()
        middle, size = targets[..., 1:3], targets[..., 3:5]
        valid = (size > 0).all(dim=-1)
        most = max(1, int(valid.sum(dim=1).max()))
        keypoints = targets[..., 5:].unflatten(-1, (-1, 3))
        fields = (
            targets[..., 0].long(),
            torch.cat((middle - size / 2, middle + size / 2), dim=-1),
            valid,
            keypoints[..., :2],
            keypoints[..., 2] > 0,
            (size.prod(dim=-1) * AREA_OF_BOX).clamp(min=1.0),
        )
        return cls(*(f[:, :most] for f in fields))


def oks(pred: Tensor, target: Tensor, visible: Tensor, areas: Tensor, sigmas: Tensor) -> Tensor:
    """Object keypoint similarity, as COCO defines it. 0 without visible keypoints."""
    error = (pred - target).square().sum(dim=-1) / (2 * (2 * sigmas).square() * areas[..., None])
    return (torch.exp(-error.clamp(max=80.0)) * visible).sum(dim=-1) / visible.sum(dim=-1).clamp(min=1)


class PoseLoss(DetectionLoss):
    small_first = True
    rank_weight = 0.5
    proxy_weight = 16.0
    oks_weight = 8.0
    likelihood_weight = 5.0
    visible_weight = 2.0
    quality_weight = 1.5
    heatmap_weight = 2.0

    def __init__(self, strides, sigmas):
        super().__init__(strides)
        self.register_buffer("sigmas", torch.tensor(sigmas), persistent=False)

    def forward(self, raw: dict, targets: PoseTargets, dcc: CoordinateClassifier) -> dict:
        with torch.autocast(raw["boxes"][0].device.type, enabled=False):
            return self.pose(raw, targets, dcc)

    def pose(self, raw, targets, dcc):
        centers, strides = self.grid(raw)
        points = centers * strides
        proxy = flat(raw["proxy"]).unflatten(-1, (-1, 2))
        proxy = (proxy * 2 + centers[:, None]) * strides[:, None]  # [B, N, K, 2]
        labelled = targets.visible.any(dim=-1)

        def by_pose(metric, ious, part):
            """Rank the best candidates of labelled people by box and pose together."""
            best, index = metric.topk(min(3 * TOP_K, metric.shape[-1]), dim=-1)
            people = torch.arange(len(metric), device=metric.device)[:, None, None]
            similar = oks(
                proxy.detach()[part][people, index],
                targets.points[part][:, :, None],
                targets.visible[part][:, :, None],
                targets.areas[part][:, :, None],
                self.sigmas,
            )
            iou = ious.gather(2, index).clamp(min=1e-4)
            both = iou ** (1 - self.rank_weight) * similar.clamp(min=1e-4) ** self.rank_weight
            best = best * (both / iou).pow(BETA).clamp(1e-4, 16.0)
            ranked = torch.zeros_like(metric).scatter_(2, index, best)
            return torch.where(labelled[part][..., None], ranked, metric)

        match, parts, boxes = self.detection(raw, targets, rerank=by_pose)
        image, cell = (match.positive & labelled.gather(1, match.index)).nonzero(as_tuple=True)
        person = match.index[image, cell]
        weight = match.weight[image, cell]
        total = weight.sum().clamp(min=1.0)
        true, visible, areas = (x[image, person] for x in (targets.points, targets.visible, targets.areas))

        def mean(error):
            return (error * weight).sum() / total

        poses, seen, quality = flat(raw["poses"]), flat(raw["visible"]), flat(raw["quality"])[..., 0]
        # Keeps every layer in the graph when no person is labelled, as DDP needs
        unused = sum(x.sum() for x in (proxy, poses, seen, quality, *dcc.parameters())) * 0.0
        parts["heatmap"] = self.heatmap_weight * self.heatmap(raw["heatmap"].float(), targets) + unused
        if len(image):
            found, x, y, spread = dcc(poses[image, cell], boxes.detach()[image, cell], points[cell], with_probs=True)
            similar = oks(found, true, visible, areas, self.sigmas)
            parts["pose"] = (
                self.proxy_weight * mean(1 - oks(proxy[image, cell], true, visible, areas, self.sigmas))
                + self.oks_weight * mean(1 - similar)
                + self.likelihood_weight * mean(likelihood(x, y, spread, true, visible, areas))
            )
            error = F.binary_cross_entropy_with_logits(seen[image, cell], visible.float(), reduction="none")
            parts["visible"] = self.visible_weight * mean(error.mean(dim=-1))
            error = F.binary_cross_entropy_with_logits(quality[image, cell], similar.detach(), reduction="none")
            parts["quality"] = self.quality_weight * mean(error)
        else:
            parts.update(dict.fromkeys(("pose", "visible", "quality"), unused))
        return parts

    def heatmap(self, logits: Tensor, targets: PoseTargets, stride: int = 8) -> Tensor:
        """Focal loss against a small bump at every visible joint."""
        batch, _, height, width = logits.shape
        target = torch.zeros_like(logits)
        image, person, joint = (targets.visible & targets.valid[..., None]).nonzero(as_tuple=True)
        if len(image):
            place = targets.points[image, person, joint] / stride - 0.5
            limits = place.new_tensor([width - 1, height - 1])
            peak = place.round().clamp(min=place.new_zeros(2), max=limits)
            offsets = torch.arange(-HEATMAP_RADIUS, HEATMAP_RADIUS + 1, device=logits.device)
            offsets = torch.stack(torch.meshgrid(offsets, offsets, indexing="xy"), dim=-1).flatten(0, 1)
            cells = peak[:, None] + offsets
            spread = (0.03 * targets.areas[image, person].sqrt() / stride).clamp(1.0, 3.5)
            bump = torch.exp(-(cells - place[:, None]).square().sum(dim=-1) / (2 * spread[:, None] ** 2))
            bump = torch.where((offsets == 0).all(dim=-1), 1.0, bump)
            ok = ((cells >= 0) & (cells <= limits)).all(dim=-1)
            index = ((image * logits.shape[1] + joint)[:, None] * height + cells[..., 1].long()) * width + cells[..., 0].long()
            target.view(-1).scatter_reduce_(0, index[ok], bump[ok], reduce="amax")
        probs = logits.sigmoid().clamp(1e-6, 1 - 1e-6)
        peaks = target >= 0.999
        loss = torch.where(
            peaks, -probs.log() * (1 - probs) ** 2, -(1 - probs).log() * probs**2 * (1 - target) ** 4
        ).sum()
        return loss / (max(batch, int(peaks.sum())) if peaks.any() else batch * logits.shape[1])


def likelihood(x, y, spread, true, visible, areas):
    """How improbable the true keypoints are under the predicted distribution."""
    size = areas.sqrt().clamp(min=8.0)[:, None, None]
    spread = spread[..., None]

    def expected(axis, probs, bins):
        distance = (true[..., axis, None] - bins[:, None]).abs() / size / spread
        return (probs * torch.exp(-0.5 * distance.clamp(max=80.0)) / spread).sum(dim=-1)

    error = -torch.log(expected(0, *x) * expected(1, *y) + 1e-4)
    return (error * visible).sum(dim=-1) / visible.sum(dim=-1).clamp(min=1)
