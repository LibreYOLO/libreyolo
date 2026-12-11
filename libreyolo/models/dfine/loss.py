"""DFINECriterion — VFL + L1 + GIoU + FGL + DDF, with GO-LSD match union.

Ported from D-FINE (https://github.com/Peterande/D-FINE).
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR).
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
Keypoint losses (``loss_kpts`` and the keypoint decoder / keypoint
denoising terms in ``forward``) adapted from D-FINE-seg
(https://github.com/ArgoHA/D-FINE-seg, Apache-2.0, commit 87169a0,
``dfine_seg/model/dfine_criterion.py``).
Copyright (c) 2026 The D-FINE-seg Authors. All Rights Reserved.

Differences from upstream:
- ``@register()`` / ``__share__`` / ``__inject__`` stripped — ctor takes
  matcher + weight_dict + losses as plain kwargs.
- ``misc.dist_utils.{is_dist_available_and_initialized, get_world_size}``
  inlined as small helpers (LibreYOLO is single-GPU from this module's POV).
- ``_get_go_indices`` batches its GPU->CPU transfer (one ``tolist`` per image
  instead of upstream's two ``.item()`` device syncs per unique pair); the
  output is identical.
"""

from __future__ import annotations

import copy

import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from .fdr import bbox2distance
from .matcher import BOX_AREA_FACTOR, kpt_oks


def _is_dist_available_and_initialized() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _get_world_size() -> int:
    return (
        torch.distributed.get_world_size()
        if _is_dist_available_and_initialized()
        else 1
    )


class DFINECriterion(nn.Module):
    """Loss for D-FINE training.

    Computes (per-layer + global-optimal-matched aux variants):
      - VFL (varifocal) for classification
      - L1 + GIoU for boxes
      - FGL (fine-grained localization) on the per-edge distribution
      - DDF (decoupled distillation focal) — GO-LSD KL between layers

    Returns a dict of named scalar losses. Caller should sum
    ``{k: v * weight_dict[k] for k, v in losses.items()}`` for the optimization
    target — this class already applies weights internally.
    """

    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
        distributed_normalize=True,
        kpt_sigmas=None,
        kpt_visibility=True,
        kpt_aspect=1.0,
    ):
        """``kpt_sigmas`` are the per-point OKS sigmas of the ``"kpts"`` loss;
        ``kpt_visibility`` says the labels carry visibility flags (else no
        ``loss_kpt_visible``); ``kpt_aspect`` is the input W / H, so
        ``loss_kpt_oks`` is the pixel-space OKS."""
        super().__init__()
        self.distributed_normalize = distributed_normalize
        self.kpt_sigmas = kpt_sigmas
        self.kpt_visibility = kpt_visibility
        self.kpt_aspect = kpt_aspect
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.boxes_weight_format = boxes_weight_format
        self.share_matched_indices = share_matched_indices
        self.alpha = alpha
        self.gamma = gamma
        self.fgl_targets = None
        self.fgl_targets_dn = None
        self.own_targets = None
        self.own_targets_dn = None
        self.reg_max = reg_max
        self.num_pos = None
        self.num_neg = None

    def loss_labels_focal(self, outputs, targets, indices, num_boxes):
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]
        loss = torchvision.ops.sigmoid_focal_loss(
            src_logits, target, self.alpha, self.gamma, reduction="none"
        )
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_focal": loss}

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        if values is None:
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat(
                [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
            )
            ious, _ = box_iou(
                box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)
            )
            ious = torch.diag(ious).detach()
        else:
            ious = values

        src_logits = outputs["pred_logits"]
        target_classes_o = torch.cat(
            [t["labels"][J] for t, (_, J) in zip(targets, indices)]
        )
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(
            src_logits, target_score, weight=weight, reduction="none"
        )
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_vfl": loss}

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        losses = {}
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        losses["loss_bbox"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(
            generalized_box_iou(
                box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)
            )
        )
        loss_giou = loss_giou if boxes_weight is None else loss_giou * boxes_weight
        losses["loss_giou"] = loss_giou.sum() / num_boxes
        return losses

    def loss_local(self, outputs, targets, indices, num_boxes, T=5):
        """FGL (Fine-Grained Localization) + DDF (Decoupled Distillation Focal)."""
        losses = {}
        if "pred_corners" not in outputs:
            return losses

        idx = self._get_src_permutation_idx(indices)
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )

        pred_corners = outputs["pred_corners"][idx].reshape(-1, (self.reg_max + 1))
        ref_points = outputs["ref_points"][idx].detach()
        with torch.no_grad():
            if self.fgl_targets_dn is None and "is_dn" in outputs:
                self.fgl_targets_dn = bbox2distance(
                    ref_points,
                    box_cxcywh_to_xyxy(target_boxes),
                    self.reg_max,
                    outputs["reg_scale"],
                    outputs["up"],
                )
            if self.fgl_targets is None and "is_dn" not in outputs:
                self.fgl_targets = bbox2distance(
                    ref_points,
                    box_cxcywh_to_xyxy(target_boxes),
                    self.reg_max,
                    outputs["reg_scale"],
                    outputs["up"],
                )

        target_corners, weight_right, weight_left = (
            self.fgl_targets_dn if "is_dn" in outputs else self.fgl_targets
        )

        ious = torch.diag(
            box_iou(
                box_cxcywh_to_xyxy(outputs["pred_boxes"][idx]),
                box_cxcywh_to_xyxy(target_boxes),
            )[0]
        )
        weight_targets = ious.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

        losses["loss_fgl"] = self.unimodal_distribution_focal_loss(
            pred_corners,
            target_corners,
            weight_right,
            weight_left,
            weight_targets,
            avg_factor=num_boxes,
        )

        if "teacher_corners" in outputs:
            pred_corners = outputs["pred_corners"].reshape(-1, (self.reg_max + 1))
            target_corners = outputs["teacher_corners"].reshape(-1, (self.reg_max + 1))
            if torch.equal(pred_corners, target_corners):
                losses["loss_ddf"] = pred_corners.sum() * 0
            else:
                weight_targets_local = (
                    outputs["teacher_logits"].sigmoid().max(dim=-1)[0]
                )

                mask = torch.zeros_like(weight_targets_local, dtype=torch.bool)
                mask[idx] = True
                mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)

                weight_targets_local[idx] = ious.reshape_as(
                    weight_targets_local[idx]
                ).to(weight_targets_local.dtype)
                weight_targets_local = (
                    weight_targets_local.unsqueeze(-1)
                    .repeat(1, 1, 4)
                    .reshape(-1)
                    .detach()
                )

                loss_match_local = (
                    weight_targets_local
                    * (T**2)
                    * (
                        nn.KLDivLoss(reduction="none")(
                            F.log_softmax(pred_corners / T, dim=1),
                            F.softmax(target_corners.detach() / T, dim=1),
                        )
                    ).sum(-1)
                )
                if "is_dn" not in outputs:
                    batch_scale = 8 / outputs["pred_boxes"].shape[0]
                    self.num_pos = (mask.sum() * batch_scale) ** 0.5
                    self.num_neg = ((~mask).sum() * batch_scale) ** 0.5
                loss_match_local1 = loss_match_local[mask].mean() if mask.any() else 0
                loss_match_local2 = (
                    loss_match_local[~mask].mean() if (~mask).any() else 0
                )
                losses["loss_ddf"] = (
                    loss_match_local1 * self.num_pos + loss_match_local2 * self.num_neg
                ) / (self.num_pos + self.num_neg)

        return losses

    @staticmethod
    def _cropped_bce_loss(pred_logits, target_masks, boxes, eps=1e-6):
        del eps
        if pred_logits.shape[0] == 0:
            return pred_logits.sum() * 0.0

        _, h, w = pred_logits.shape
        device = pred_logits.device
        dtype = pred_logits.dtype
        ys = torch.arange(h, device=device, dtype=dtype)[None, :, None]
        xs = torch.arange(w, device=device, dtype=dtype)[None, None, :]
        x1, y1, x2, y2 = (
            boxes[:, 0:1, None],
            boxes[:, 1:2, None],
            boxes[:, 2:3, None],
            boxes[:, 3:4, None],
        )
        inside = ((xs >= x1) & (xs < x2)).float() * ((ys >= y1) & (ys < y2)).float()
        bce = F.binary_cross_entropy_with_logits(
            pred_logits,
            target_masks,
            reduction="none",
        )
        box_area = ((x2 - x1) * (y2 - y1)).flatten().clamp(min=1.0)
        return (bce * inside).sum(dim=(1, 2)).div(box_area).mean()

    @staticmethod
    def _cropped_dice_loss(pred_logits, target_masks, boxes, eps=1e-6):
        if pred_logits.shape[0] == 0:
            return pred_logits.sum() * 0.0

        _, h, w = pred_logits.shape
        device = pred_logits.device
        dtype = pred_logits.dtype
        ys = torch.arange(h, device=device, dtype=dtype)[None, :, None]
        xs = torch.arange(w, device=device, dtype=dtype)[None, None, :]
        x1, y1, x2, y2 = (
            boxes[:, 0:1, None],
            boxes[:, 1:2, None],
            boxes[:, 2:3, None],
            boxes[:, 3:4, None],
        )
        inside = ((xs >= x1) & (xs < x2)).float() * ((ys >= y1) & (ys < y2)).float()
        pred = pred_logits.sigmoid() * inside
        target = target_masks * inside
        pred = pred.flatten(1)
        target = target.flatten(1)
        inter = (pred * target).sum(dim=1)
        denom = pred.sum(dim=1) + target.sum(dim=1) + eps
        return (1.0 - (2.0 * inter + eps) / denom).mean()

    def loss_masks(self, outputs, targets, indices, num_boxes):
        del num_boxes
        if "pred_masks" not in outputs:
            return {}

        pred_masks = outputs["pred_masks"]
        _, _, out_h, out_w = pred_masks.shape

        pred_parts = []
        target_parts = []
        box_parts = []
        for batch_idx, (target, (src_idx, matched_tgt)) in enumerate(
            zip(targets, indices)
        ):
            target_masks = target.get("masks")
            if (
                target_masks is None
                or target_masks.numel() == 0
                or target_masks.dim() != 3
                or matched_tgt.numel() == 0
            ):
                continue

            pred_parts.append(pred_masks[batch_idx, src_idx])
            selected_masks = target_masks[matched_tgt].unsqueeze(1).float().to(
                pred_masks.device
            )
            selected_masks = F.interpolate(
                selected_masks,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            target_parts.append(selected_masks.clamp_(0, 1))

            cx, cy, w, h = target["boxes"][matched_tgt].unbind(-1)
            x1 = ((cx - w * 0.5) * out_w).clamp(0, out_w - 1)
            y1 = ((cy - h * 0.5) * out_h).clamp(0, out_h - 1)
            x2 = ((cx + w * 0.5) * out_w).clamp(1, out_w)
            y2 = ((cy + h * 0.5) * out_h).clamp(1, out_h)
            box_parts.append(
                torch.stack([x1, y1, x2, y2], dim=1).to(pred_masks.device)
            )

        if not pred_parts:
            zero = pred_masks.sum() * 0.0
            return {"loss_mask_bce": zero, "loss_mask_dice": zero}

        pred_sel = torch.cat(pred_parts, dim=0)
        target_sel = torch.cat(target_parts, dim=0)
        target_boxes = torch.cat(box_parts, dim=0)
        return {
            "loss_mask_bce": self._cropped_bce_loss(pred_sel, target_sel, target_boxes),
            "loss_mask_dice": self._cropped_dice_loss(
                pred_sel,
                target_sel,
                target_boxes,
            ),
        }

    def loss_kpts(self, outputs, targets, indices, num_boxes):
        """Keypoint losses of the matched queries.

        Coordinates only count labeled points (flag > 0):

        - ``loss_kpt_l1``: L1 normalized by the GT box size, mean over the
          instance's labeled points.
        - ``loss_kpt_oks``: 1 - OKS (area = ``BOX_AREA_FACTOR`` x GT box).
        - ``loss_kpt_presence``: BCE of the presence logit against flag > 0
          over all K slots.
        - ``loss_kpt_visible``: BCE of the visible logit against flag == 2
          over labeled points, only when the labels carry visibility flags.
        - ``loss_kpt_quality``: BCE of the quality logit towards the achieved
          OKS, refined queries only (keypoint decoder outputs).
        - ``loss_kpt_nll``: Laplace NLL of the box-normalized residual with
          the learned log scale; only with a nonzero weight and 6-channel
          (keypoint decoder, training) points.

        Coordinate, visible and quality losses average over instances with
        labeled points, presence over all matched instances (``num_boxes``).
        """
        if "pred_kpts" not in outputs:
            return {}
        idx = self._get_src_permutation_idx(indices)
        src = outputs["pred_kpts"][idx].float()  # [M, K, C]: x, y, presence, visible
        tgt = torch.cat([t["kpts"][j] for t, (_, j) in zip(targets, indices)]).float()
        boxes = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)]).float()

        labeled = tgt[..., 2] > 0  # [M, K]
        n_labeled = labeled.sum(-1).clamp(min=1)
        n_inst = labeled.any(-1).sum().clamp(min=1)
        wh = boxes[:, None, 2:].clamp(min=1e-6)
        l1 = ((src[..., :2] - tgt[..., :2]).abs() / wh).sum(-1)
        area = boxes[:, 2] * boxes[:, 3] * BOX_AREA_FACTOR
        sigmas = torch.as_tensor(self.kpt_sigmas, device=src.device)
        oks = kpt_oks(src[..., :2], tgt[..., :2], labeled, area, sigmas, self.kpt_aspect)
        presence = F.binary_cross_entropy_with_logits(
            src[..., 2], labeled.float(), reduction="none"
        )
        losses = {
            "loss_kpt_l1": ((l1 * labeled).sum(-1) / n_labeled).sum() / n_inst,
            "loss_kpt_oks": ((1 - oks) * labeled.any(-1)).sum() / n_inst,
            "loss_kpt_presence": presence.mean(-1).sum() / num_boxes,
        }
        if self.kpt_visibility:
            visible = F.binary_cross_entropy_with_logits(
                src[..., 3], (tgt[..., 2] == 2).float(), reduction="none"
            )
            losses["loss_kpt_visible"] = (
                (visible * labeled).sum(-1) / n_labeled
            ).sum() / n_inst
        if "pred_kpt_quality" in outputs:
            quality = outputs["pred_kpt_quality"][idx].float()
            mask = (quality[:, 1] > 0) & labeled.any(-1)
            bce = F.binary_cross_entropy_with_logits(
                quality[:, 0], oks.detach(), reduction="none"
            )
            losses["loss_kpt_quality"] = (bce * mask).sum() / mask.sum().clamp(min=1)
        if src.shape[-1] == 6 and self.weight_dict.get("loss_kpt_nll", 0):
            log_b = src[..., 4:].clamp(min=-7)
            r = (src[..., :2] - tgt[..., :2]).abs() / wh
            nll = (log_b + r * torch.exp(-log_b)).sum(-1)
            losses["loss_kpt_nll"] = ((nll * labeled).sum(-1) / n_labeled).sum() / n_inst
        return losses

    def _kpt_dn_indices(self, kpt_dn_outputs, targets):
        """Keypoint denoising matches: slot ``g * M + j`` of every image is GT
        ``j`` of group ``g`` (``M`` = most GTs in one image)."""
        device = kpt_dn_outputs[0]["pred_kpts"].device
        m = max(len(t["labels"]) for t in targets)
        groups = kpt_dn_outputs[0]["pred_kpts"].shape[1] // m
        dn_indices = []
        for t in targets:
            gt = torch.arange(len(t["labels"]), device=device)
            src = (torch.arange(groups, device=device)[:, None] * m + gt).flatten()
            dn_indices.append((src, gt.repeat(groups)))
        return dn_indices

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def _get_go_indices(self, indices, indices_aux_list):
        """Cross-layer matching union (GO-LSD)."""
        results = []
        for indices_aux in indices_aux_list:
            indices = [
                (torch.cat([idx1[0], idx2[0]]), torch.cat([idx1[1], idx2[1]]))
                for idx1, idx2 in zip(indices.copy(), indices_aux.copy())
            ]

        # One unique over the whole batch (image id prepended) instead of one
        # per image: unique(dim=0) sorts rows lexicographically, so each
        # image's segment reproduces its per-image unique output exactly,
        # while paying one data-dependent-shape sync instead of bs.
        ind_all = torch.cat(
            [
                torch.stack([torch.full_like(idx[0], i), idx[0], idx[1]], dim=1)
                for i, idx in enumerate(indices)
            ]
        )
        device = ind_all.device
        unique_all, counts_all = torch.unique(ind_all, return_counts=True, dim=0)
        seg_sizes = torch.bincount(unique_all[:, 0], minlength=len(indices)).tolist()

        # Per-image count-descending sort (same op on the same values as the
        # per-image form), coalesced into one batched GPU->CPU transfer;
        # upstream's per-element .item() loop costs two device syncs per
        # unique pair (~1,200/step).
        sorted_pairs = []
        offset = 0
        for size in seg_sizes:
            seg_counts = counts_all[offset : offset + size]
            sorted_pairs.append(
                unique_all[offset : offset + size, 1:][
                    torch.argsort(seg_counts, descending=True)
                ]
            )
            offset += size
        all_pairs = torch.cat(sorted_pairs).tolist()

        offset = 0
        for size in seg_sizes:
            column_to_row = {}
            for row_idx, col_idx in all_pairs[offset : offset + size]:
                if row_idx not in column_to_row:
                    column_to_row[row_idx] = col_idx
            offset += size
            final_rows = torch.tensor(list(column_to_row.keys()), device=device)
            final_cols = torch.tensor(list(column_to_row.values()), device=device)
            results.append((final_rows.long(), final_cols.long()))
        return results

    def _clear_cache(self):
        self.fgl_targets = None
        self.fgl_targets_dn = None
        self.own_targets = None
        self.own_targets_dn = None
        self.num_pos = None
        self.num_neg = None

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            "boxes": self.loss_boxes,
            "focal": self.loss_labels_focal,
            "vfl": self.loss_labels_vfl,
            "local": self.loss_local,
            "masks": self.loss_masks,
            "kpts": self.loss_kpts,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def _normalizer(self, count: int, device: torch.device) -> torch.Tensor:
        """Return the box-count divisor for training or rank-local validation.

        Training averages the count across ranks so DDP's gradient averaging
        matches single-GPU. Rank-0-only validation selects the local path
        because it cannot enter a collective while the other ranks wait at the
        validation barrier.

        Returned as a 0-dim device tensor rather than ``.item()``: the value
        is only ever a divisor (or scaled by a host int), and ``.item()`` here
        cost one full GPU pipeline drain per call, twice per step.
        """
        value = torch.as_tensor(count, dtype=torch.float, device=device)
        if self.distributed_normalize and _is_dist_available_and_initialized():
            torch.distributed.all_reduce(value)
            return torch.clamp(value / _get_world_size(), min=1)
        return torch.clamp(value, min=1)

    def forward(self, outputs, targets, **kwargs):
        outputs_without_aux = {k: v for k, v in outputs.items() if "aux" not in k}
        self._clear_cache()

        if "aux_outputs" not in outputs:
            # D-FINE always emits aux_outputs in training mode; absence
            # indicates a model construction bug or misuse during inference.
            raise RuntimeError(
                "DFINECriterion.forward requires 'aux_outputs' in the model's "
                "training output. Got keys: " + str(list(outputs.keys()))
            )

        # Match the output levels as a depth-2 pipeline: the next level's
        # cost matrix is enqueued on the device before the current one's
        # ``.cpu()`` drains, so the transfer overlaps the next level's compute
        # instead of stalling once per level with nothing queued behind.
        # Depth 2 rather than enqueue-everything: a cost matrix is
        # (bs, num_queries, total_targets) fp32, and holding every level at
        # once raises peak VRAM on dense batches.
        aux_levels = outputs["aux_outputs"] + [outputs["pre_outputs"]]
        levels = [outputs_without_aux, *aux_levels, *outputs["enc_aux_outputs"]]
        level_indices = []
        pending_cost = self.matcher.compute_cost_matrix(levels[0], targets)
        for next_level in levels[1:]:
            next_cost = self.matcher.compute_cost_matrix(next_level, targets)
            level_indices.append(
                self.matcher.solve(pending_cost.cpu(), targets)["indices"]
            )
            pending_cost = next_cost
        level_indices.append(
            self.matcher.solve(pending_cost.cpu(), targets)["indices"]
        )

        indices = level_indices[0]
        cached_indices = level_indices[1 : 1 + len(aux_levels)]
        cached_indices_enc = level_indices[1 + len(aux_levels) :]
        indices_aux_list = cached_indices + cached_indices_enc
        indices_go = self._get_go_indices(indices, indices_aux_list)

        device = next(iter(outputs.values())).device
        num_boxes_go = self._normalizer(sum(len(x[0]) for x in indices_go), device)
        num_boxes = self._normalizer(sum(len(t["labels"]) for t in targets), device)

        losses = {}
        for loss in self.losses:
            indices_in = indices_go if loss in ["boxes", "local"] else indices
            num_boxes_in = num_boxes_go if loss in ["boxes", "local"] else num_boxes
            meta = self.get_loss_meta_info(loss, outputs, targets, indices_in)
            l_dict = self.get_loss(
                loss, outputs, targets, indices_in, num_boxes_in, **meta
            )
            l_dict = {
                k: l_dict[k] * self.weight_dict[k]
                for k in l_dict
                if k in self.weight_dict
            }
            losses.update(l_dict)

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                aux_outputs["up"], aux_outputs["reg_scale"] = (
                    outputs["up"],
                    outputs["reg_scale"],
                )
                for loss in self.losses:
                    indices_in = (
                        indices_go if loss in ["boxes", "local"] else cached_indices[i]
                    )
                    num_boxes_in = (
                        num_boxes_go if loss in ["boxes", "local"] else num_boxes
                    )
                    meta = self.get_loss_meta_info(
                        loss, aux_outputs, targets, indices_in
                    )
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices_in, num_boxes_in, **meta
                    )
                    l_dict = {
                        k: l_dict[k] * self.weight_dict[k]
                        for k in l_dict
                        if k in self.weight_dict
                    }
                    l_dict = {k + f"_aux_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # Keypoint decoder input and intermediate layers, on the final layer's
        # matching. Only for a criterion built with the "kpts" loss (upstream
        # runs these loops whenever the outputs carry them).
        with_kpts = "kpts" in self.losses
        for i, kpt_outputs in enumerate(
            outputs.get("kpt_aux_outputs", []) if with_kpts else []
        ):
            l_dict = self.loss_kpts(kpt_outputs, targets, indices, num_boxes)
            losses.update(
                {
                    f"{k}_kpt_{i}": v * self.weight_dict[k]
                    for k, v in l_dict.items()
                    if k in self.weight_dict
                }
            )
        # Keypoint denoising (train-only): GT points plus noise, per layer.
        if with_kpts and outputs.get("kpt_dn_outputs"):
            dn_indices = self._kpt_dn_indices(outputs["kpt_dn_outputs"], targets)
            for i, kpt_outputs in enumerate(outputs["kpt_dn_outputs"]):
                l_dict = self.loss_kpts(kpt_outputs, targets, dn_indices, num_boxes)
                losses.update(
                    {
                        f"{k}_kpt_dn_{i}": v * self.weight_dict[k]
                        for k, v in l_dict.items()
                        if k in self.weight_dict
                    }
                )

        if "pre_outputs" in outputs:
            aux_outputs = outputs["pre_outputs"]
            for loss in self.losses:
                indices_in = (
                    indices_go if loss in ["boxes", "local"] else cached_indices[-1]
                )
                num_boxes_in = num_boxes_go if loss in ["boxes", "local"] else num_boxes
                meta = self.get_loss_meta_info(loss, aux_outputs, targets, indices_in)
                l_dict = self.get_loss(
                    loss, aux_outputs, targets, indices_in, num_boxes_in, **meta
                )
                l_dict = {
                    k: l_dict[k] * self.weight_dict[k]
                    for k in l_dict
                    if k in self.weight_dict
                }
                l_dict = {k + "_pre": v for k, v in l_dict.items()}
                losses.update(l_dict)

        if "enc_aux_outputs" in outputs:
            assert "enc_meta" in outputs, ""
            class_agnostic = outputs["enc_meta"]["class_agnostic"]
            if class_agnostic:
                orig_num_classes = self.num_classes
                self.num_classes = 1
                enc_targets = copy.deepcopy(targets)
                for t in enc_targets:
                    t["labels"] = torch.zeros_like(t["labels"])
            else:
                enc_targets = targets

            for i, aux_outputs in enumerate(outputs["enc_aux_outputs"]):
                for loss in self.losses:
                    indices_in = (
                        indices_go if loss == "boxes" else cached_indices_enc[i]
                    )
                    num_boxes_in = num_boxes_go if loss == "boxes" else num_boxes
                    meta = self.get_loss_meta_info(
                        loss, aux_outputs, enc_targets, indices_in
                    )
                    l_dict = self.get_loss(
                        loss, aux_outputs, enc_targets, indices_in, num_boxes_in, **meta
                    )
                    l_dict = {
                        k: l_dict[k] * self.weight_dict[k]
                        for k in l_dict
                        if k in self.weight_dict
                    }
                    l_dict = {k + f"_enc_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

            if class_agnostic:
                self.num_classes = orig_num_classes

        if "dn_outputs" in outputs:
            assert "dn_meta" in outputs, ""
            indices_dn = self.get_cdn_matched_indices(outputs["dn_meta"], targets)
            dn_num_group = outputs["dn_meta"]["dn_num_group"]
            # num_boxes is clamped to >= 1, so the positivity guard reduces to
            # a host-side check on the group count (no device sync).
            dn_num_boxes = num_boxes * dn_num_group if dn_num_group > 0 else 1

            for i, aux_outputs in enumerate(outputs["dn_outputs"]):
                aux_outputs["is_dn"] = True
                aux_outputs["up"], aux_outputs["reg_scale"] = (
                    outputs["up"],
                    outputs["reg_scale"],
                )
                for loss in self.losses:
                    meta = self.get_loss_meta_info(
                        loss, aux_outputs, targets, indices_dn
                    )
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices_dn, dn_num_boxes, **meta
                    )
                    l_dict = {
                        k: l_dict[k] * self.weight_dict[k]
                        for k in l_dict
                        if k in self.weight_dict
                    }
                    l_dict = {k + f"_dn_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

            if "dn_pred_masks" in outputs and "masks" in self.losses:
                dn_final_outputs = {
                    "pred_masks": outputs["dn_pred_masks"],
                    "pred_boxes": outputs["dn_outputs"][-1]["pred_boxes"],
                }
                l_dict = self.loss_masks(
                    dn_final_outputs,
                    targets,
                    indices_dn,
                    dn_num_boxes,
                )
                l_dict = {
                    k: l_dict[k] * self.weight_dict[k]
                    for k in l_dict
                    if k in self.weight_dict
                }
                l_dict = {k + "_dn_final": v for k, v in l_dict.items()}
                losses.update(l_dict)

            if "dn_pre_outputs" in outputs:
                aux_outputs = outputs["dn_pre_outputs"]
                for loss in self.losses:
                    meta = self.get_loss_meta_info(
                        loss, aux_outputs, targets, indices_dn
                    )
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices_dn, dn_num_boxes, **meta
                    )
                    l_dict = {
                        k: l_dict[k] * self.weight_dict[k]
                        for k in l_dict
                        if k in self.weight_dict
                    }
                    l_dict = {k + "_dn_pre": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        losses = {k: torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}
        return losses

    def get_loss_meta_info(self, loss, outputs, targets, indices):
        if self.boxes_weight_format is None:
            return {}

        src_boxes = outputs["pred_boxes"][self._get_src_permutation_idx(indices)]
        target_boxes = torch.cat(
            [t["boxes"][j] for t, (_, j) in zip(targets, indices)], dim=0
        )

        if self.boxes_weight_format == "iou":
            iou, _ = box_iou(
                box_cxcywh_to_xyxy(src_boxes.detach()), box_cxcywh_to_xyxy(target_boxes)
            )
            iou = torch.diag(iou)
        elif self.boxes_weight_format == "giou":
            iou = torch.diag(
                generalized_box_iou(
                    box_cxcywh_to_xyxy(src_boxes.detach()),
                    box_cxcywh_to_xyxy(target_boxes),
                )
            )
        else:
            raise AttributeError()

        if loss in ("boxes",):
            return {"boxes_weight": iou}
        if loss in ("vfl",):
            return {"values": iou}
        return {}

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        dn_positive_idx = dn_meta["dn_positive_idx"]
        dn_num_group = dn_meta["dn_num_group"]
        num_gts = [len(t["labels"]) for t in targets]
        device = targets[0]["labels"].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append(
                    (
                        torch.zeros(0, dtype=torch.int64, device=device),
                        torch.zeros(0, dtype=torch.int64, device=device),
                    )
                )

        return dn_match_indices

    def unimodal_distribution_focal_loss(
        self,
        pred,
        label,
        weight_right,
        weight_left,
        weight=None,
        reduction="sum",
        avg_factor=None,
    ):
        dis_left = label.long()
        dis_right = dis_left + 1

        loss = F.cross_entropy(pred, dis_left, reduction="none") * weight_left.reshape(
            -1
        ) + F.cross_entropy(pred, dis_right, reduction="none") * weight_right.reshape(
            -1
        )

        if weight is not None:
            weight = weight.float()
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif reduction == "mean":
            loss = loss.mean()
        elif reduction == "sum":
            loss = loss.sum()

        return loss
