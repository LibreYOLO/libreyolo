"""YOLOv9 pose (keypoint) training loss.

LibreYOLO-original design layered on the YOLOv9 detection loss. The box, DFL
and classification terms reuse the detect machinery unchanged (``Vec2Box``
plus Task Aligned Assignment on boxes, from :mod:`.loss`); two keypoint terms
are added on the anchors the assigner matched:

- an OKS-based keypoint regression loss: ``1 - exp(-e)`` with the COCO OKS
  per-keypoint sigmas and the box-area ``0.53`` scale factor of the standard
  OKS definition (as used by COCO ``COCOeval(iouType='keypoints')`` and the
  Apache-2.0 MMPose OKS loss), plus a scale-invariant SmoothL1 distance term
  that keeps the gradient alive while the predicted keypoints are still far
  from the targets (the pure OKS form underflows to zero gradient there);
- a BCE visibility loss on the per-keypoint visibility logits
  (``keypoint_dim == 3`` heads only).

The keypoint targets ride on the padded pose slab ``(B, max_labels,
5 + 3K)`` rows ``[cls, cx, cy, w, h, kx1, ky1, v1, ...]`` in letterboxed
pixel coordinates (the shared YOLO-format pose pipeline layout); the matcher
is fed the box columns only, with padding rows masked to ``cls = -1`` (the
pose collate zero-pads, unlike the detection collate's ``-1``).
"""

from typing import List, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from .loss import YOLO9Loss

# Standard OKS area convention: the annotated-box area is scaled by this
# factor before entering the OKS exponent (COCO toolkit derivation).
OKS_AREA_FACTOR = 0.53


class YOLO9PoseLoss(YOLO9Loss):
    """YOLOv9 detection terms + OKS keypoint regression + visibility BCE."""

    def __init__(
        self,
        num_keypoints: int,
        keypoint_dim: int = 3,
        num_classes: int = 1,
        oks_sigmas: Optional[Sequence[float]] = None,
        pose_reg_loss_weight: float = 10.0,
        pose_vis_loss_weight: float = 1.0,
        rescale_pose_loss_with_assigned_score: bool = True,
        **kwargs,
    ):
        super().__init__(num_classes=num_classes, **kwargs)
        if int(keypoint_dim) not in (2, 3):
            raise ValueError(f"keypoint_dim must be 2 or 3, got {keypoint_dim}")
        self.num_keypoints = int(num_keypoints)
        self.keypoint_dim = int(keypoint_dim)
        self.pose_reg_loss_weight = float(pose_reg_loss_weight)
        self.pose_vis_loss_weight = float(pose_vis_loss_weight)
        self.rescale_pose_loss_with_assigned_score = bool(
            rescale_pose_loss_with_assigned_score
        )
        if oks_sigmas is None:
            from ...data import default_oks_sigmas

            oks_sigmas = default_oks_sigmas(self.num_keypoints)
        if len(oks_sigmas) != self.num_keypoints:
            raise ValueError(
                f"oks_sigmas has {len(oks_sigmas)} entries but the head "
                f"predicts {self.num_keypoints} keypoints"
            )
        self.oks_sigmas = torch.as_tensor(oks_sigmas, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Target unpacking
    # ------------------------------------------------------------------

    def _unpack_targets(self, targets: Tensor) -> tuple[Tensor, Tensor]:
        """Split the pose slab into matcher-ready box and keypoint targets.

        The pose collate delivers ``(B, max_labels, 5 + 3K)`` rows
        ``[cls, cx, cy, w, h, kx1, ky1, v1, ...]`` already in letterboxed
        pixel coordinates (shared with the YOLO-NAS pose pipeline), so no
        rescaling happens here — only the cxcywh→xyxy conversion the YOLO9
        box losses and matcher expect, and the padding mask: the pose slab
        zero-pads (unlike the detection collate's ``cls = -1``).

        Returns ``(box_targets, kpt_targets)`` where ``box_targets`` is
        ``(B, M, 5)`` ``[cls, x1, y1, x2, y2]`` pixels with padding rows
        masked to ``cls = -1``, and ``kpt_targets`` is ``(B, M, K, 3)``.
        """
        B, M = targets.shape[0], targets.shape[1]
        valid_row = (targets[..., 3] > 0) & (targets[..., 4] > 0)

        box_targets = targets[..., :5].clone()
        if self.num_classes == 1:
            # Single-class pose is class-agnostic: every GT trains class 0,
            # so a raw non-zero label id must never reach the assigner's
            # class gather (it would collide with the background index).
            cls_col = torch.zeros_like(box_targets[..., 0])
        else:
            cls_col = box_targets[..., 0]
        box_targets[..., 0] = torch.where(
            valid_row, cls_col, torch.full_like(cls_col, -1.0)
        )
        # Clone the columns first: the assignment targets are views into
        # box_targets.
        cx = box_targets[..., 1].clone()
        cy = box_targets[..., 2].clone()
        w = box_targets[..., 3].clone()
        h = box_targets[..., 4].clone()
        box_targets[..., 1] = cx - w / 2
        box_targets[..., 2] = cy - h / 2
        box_targets[..., 3] = cx + w / 2
        box_targets[..., 4] = cy + h / 2

        kpt_targets = targets[..., 5:].reshape(B, M, self.num_keypoints, 3)
        return box_targets, kpt_targets

    def _decode_kpt_predictions(self, kpt_maps: Sequence[Tensor]) -> tuple[Tensor, Optional[Tensor]]:
        """Raw keypoint maps -> ``(pred_coords, vis_logits)``.

        ``pred_coords`` is ``(B, N, K, 2)`` image pixels, decoded exactly like
        the head's eval-time decode: ``anchor + offset * stride`` at the cell
        centres. ``vis_logits`` is ``(B, N, K)`` or ``None`` for xy-only heads.
        """
        per = 2 + (1 if self.keypoint_dim == 3 else 0)
        B = kpt_maps[0].shape[0]
        K = self.num_keypoints
        kpt_flat = torch.cat([level.flatten(2) for level in kpt_maps], dim=2)
        N = kpt_flat.shape[2]
        vals = kpt_flat.reshape(B, K, per, N)
        offsets = vals[:, :, :2, :].permute(0, 3, 1, 2)  # (B, N, K, 2)
        anchors = self.vec2box.anchor_grid.view(1, N, 1, 2).to(offsets.dtype)
        scaler = self.vec2box.scaler.view(1, N, 1, 1).to(offsets.dtype)
        pred_coords = anchors + offsets * scaler
        if per == 3:
            vis_logits = vals[:, :, 2, :].permute(0, 2, 1)  # (B, N, K)
        else:
            vis_logits = None
        return pred_coords, vis_logits

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def __call__(
        self,
        predictions: List[Tensor],
        kpt_maps: Sequence[Tensor],
        targets: Tensor,
    ) -> dict:
        """Compute the pose loss.

        Args:
            predictions: per-level raw maps ``[P3, P4, P5]``, each
                ``(B, 4 * reg_max + nc, H, W)``, box channels first.
            kpt_maps: per-level keypoint maps, each ``(B, K * fields, H, W)``.
            targets: ``(B, max_labels, 5 + 3K)`` pose slab, normalized
                coordinates (the dataset's own units).

        Returns:
            Dict with ``total_loss``, the weighted components (``box_loss``,
            ``dfl_loss``, ``cls_loss``, ``pose_reg_loss``, ``pose_vis_loss``)
            and detached logging scalars.
        """
        if self.vec2box is None:
            raise RuntimeError("Vec2Box not initialized. Call update_anchors() first.")

        preds_cls, preds_anc, preds_box = self.vec2box(predictions)
        box_targets, kpt_targets = self._unpack_targets(targets)
        B = targets.shape[0]
        K = self.num_keypoints

        # Task Aligned Assignment on the boxes, in fp32 (same autocast guard
        # as the detection loss, issue #927). gt_idx maps each anchor to its
        # assigned ground-truth row (per-image index into the front-packed
        # valid rows).
        align_targets, valid_masks, gt_idx = self.matcher(
            box_targets,
            (preds_cls.detach().float(), preds_box.detach().float()),
            return_indices=True,
        )

        # --- Detection terms (identical to YOLO9Loss.__call__) -----------
        targets_cls, targets_bbox = torch.split(
            align_targets, (self.num_classes, 4), dim=-1
        )
        preds_box_norm = preds_box / self.vec2box.scaler[None, :, None]
        targets_bbox_norm = targets_bbox / self.vec2box.scaler[None, :, None]
        cls_norm = self._global_cls_norm(targets_cls)
        box_norm = targets_cls.sum(-1)[valid_masks]

        loss_cls = self.cls_loss(preds_cls, targets_cls, cls_norm)
        if valid_masks.any():
            loss_box = self.box_loss(
                preds_box_norm, targets_bbox_norm, valid_masks, box_norm, cls_norm
            )
            anchors_norm = (
                self.vec2box.anchor_grid / self.vec2box.scaler[:, None]
            )[None]
            loss_dfl = self.dfl_loss(
                preds_anc,
                targets_bbox_norm,
                anchors_norm,
                valid_masks,
                box_norm,
                cls_norm,
            )
        else:
            loss_box = preds_box_norm.sum() * 0.0
            loss_dfl = preds_anc.sum() * 0.0

        # --- Keypoint terms ----------------------------------------------
        pred_kpts, vis_logits = self._decode_kpt_predictions(kpt_maps)
        if valid_masks.any():
            loss_pose_reg, loss_pose_vis = self._keypoint_terms(
                pred_kpts, vis_logits, kpt_targets, gt_idx,
                targets_bbox, targets_cls, valid_masks, cls_norm,
            )
        else:
            loss_pose_reg = pred_kpts.sum() * 0.0
            loss_pose_vis = loss_pose_reg

        # --- Weights and dict ---------------------------------------------
        loss_box_weighted = self.box_weight * loss_box
        loss_dfl_weighted = self.dfl_weight * loss_dfl
        loss_cls_weighted = self.cls_weight * loss_cls
        loss_pose_reg_weighted = self.pose_reg_loss_weight * loss_pose_reg
        loss_pose_vis_weighted = self.pose_vis_loss_weight * loss_pose_vis

        total_loss = (
            loss_box_weighted
            + loss_dfl_weighted
            + loss_cls_weighted
            + loss_pose_reg_weighted
            + loss_pose_vis_weighted
        )

        return {
            "total_loss": total_loss,
            # Weighted component tensors (kept for backward/aux composition).
            "box_loss": loss_box_weighted,
            "dfl_loss": loss_dfl_weighted,
            "cls_loss": loss_cls_weighted,
            "pose_reg_loss": loss_pose_reg_weighted,
            "pose_vis_loss": loss_pose_vis_weighted,
            # Logging values, detached 0-dim tensors (issue #763 contract).
            "box": loss_box_weighted.detach(),
            "dfl": loss_dfl_weighted.detach(),
            "cls": loss_cls_weighted.detach(),
            "pose_reg": loss_pose_reg_weighted.detach(),
            "pose_vis": loss_pose_vis_weighted.detach(),
            "num_fg": valid_masks.sum().detach() / max(B, 1),
        }

    def _keypoint_terms(
        self,
        pred_kpts: Tensor,
        vis_logits: Optional[Tensor],
        kpt_targets: Tensor,
        gt_idx: Tensor,
        targets_bbox: Tensor,
        targets_cls: Tensor,
        valid_masks: Tensor,
        cls_norm: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """OKS keypoint regression + visibility BCE on the matched anchors."""
        K = self.num_keypoints

        # Gather the assigned GT keypoints for every anchor: gt_idx is the
        # per-image target row index (padding rows sit at the back of the
        # slab, matched anchors always point at a valid front row).
        B, N = pred_kpts.shape[0], pred_kpts.shape[1]
        flat_targets = kpt_targets.reshape(B, -1, K * 3)
        gather_idx = gt_idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, K * 3)
        assigned_kpts = flat_targets.gather(1, gather_idx).reshape(
            B, N, K, 3
        )

        picked_pred = pred_kpts[valid_masks]  # (P, K, 2)
        picked_tgt = assigned_kpts[valid_masks]  # (P, K, 3)
        picked_scores = targets_cls.sum(-1)[valid_masks]  # (P,)

        sigmas = self.oks_sigmas.to(picked_pred.device).view(1, 1, K)
        wh = targets_bbox[..., 2:4] - targets_bbox[..., :2]
        area = (wh[..., 0] * wh[..., 1] * OKS_AREA_FACTOR)[
            valid_masks
        ].view(-1, 1)  # (P, 1)
        # Object scale for the distance term: the GT box side scale keeps the
        # keypoint regression gradient scale-invariant and alive at any error
        # magnitude (the pure OKS form 1 - exp(-e) underflows to a zero
        # gradient once the squared error exceeds ~100x the sigma scale, so a
        # fresh head whose keypoints sit tens of pixels away would never
        # train).

        visible = (picked_tgt[..., 2] > 0).float()  # (P, K)
        d = ((picked_pred - picked_tgt[..., :2]) ** 2).sum(dim=-1)  # (P, K)
        e = d / (2 * sigmas) ** 2 / (area + 1e-9) / 2
        oks_loss = (1.0 - torch.exp(-e)) * visible  # (P, K)

        # Distance term: SmoothL1 on the pixel error in object-scale units.
        dist = d.clamp_min(0).sqrt() / area.clamp_min(1.0).sqrt()  # (P, K)
        smooth_l1 = F.smooth_l1_loss(
            dist, torch.zeros_like(dist), reduction="none", beta=1.0
        ) * visible  # (P, K)

        # Mean over the visible keypoints of each assigned instance.
        per_anchor = (oks_loss + smooth_l1).sum(dim=-1) / visible.sum(
            dim=-1
        ).clamp_min(1.0)
        if self.rescale_pose_loss_with_assigned_score:
            per_anchor = per_anchor * picked_scores
        loss_pose_reg = per_anchor.sum() / cls_norm

        if vis_logits is not None and self.keypoint_dim == 3:
            picked_logits = vis_logits[valid_masks]  # (P, K)
            vis_bce = F.binary_cross_entropy_with_logits(
                picked_logits, (picked_tgt[..., 2] > 0).float(), reduction="none"
            ).sum(dim=-1)  # (P,)
            # One BCE term per (matched anchor, keypoint); normalized by the
            # global matched-anchor count times K (DDP-reduced like cls_norm).
            vis_norm = self._global_cls_norm(valid_masks.float() * K)
            loss_pose_vis = vis_bce.sum() / vis_norm
        else:
            loss_pose_vis = loss_pose_reg * 0.0

        return loss_pose_reg, loss_pose_vis
