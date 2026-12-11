"""Hungarian matcher for D-FINE training.

Ported from D-FINE (https://github.com/Peterande/D-FINE).
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
Modified from facebookresearch/detr.
Keypoint matching cost and the OKS helper adapted from D-FINE-seg
(https://github.com/ArgoHA/D-FINE-seg, Apache-2.0, commit 87169a0,
``dfine_seg/model/matcher.py`` and ``dfine_seg/model/kpts.py``).
Copyright (c) 2026 The D-FINE-seg Authors. All Rights Reserved.

Differences from upstream:
- ``@register()`` and ``__share__`` stripped; pass ``use_focal_loss`` as a
  plain ctor kwarg.
"""

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .box_ops import box_cxcywh_to_xyxy, generalized_box_iou

# OKS scale from the GT box when no COCO area exists: a person fills about
# half of its box (D-FINE-seg ``kpts.BOX_AREA_FACTOR``).
BOX_AREA_FACTOR = 0.53
# Per-point OKS sigma for keypoint counts other than COCO's 17, close to the
# COCO mean (D-FINE-seg ``kpts.DEFAULT_SIGMA``).
DEFAULT_KPT_SIGMA = 0.07


def resolve_kpt_sigmas(num_kpts: int, sigmas: Optional[Sequence[float]] = None) -> list:
    """Loss and matching sigmas: ``sigmas`` if given, COCO's for 17 points,
    else ``DEFAULT_KPT_SIGMA`` for every point (D-FINE-seg ``resolve_sigmas``)."""
    from ...data.pose_metadata import COCO17_OKS_SIGMAS

    if sigmas is not None:
        if len(sigmas) != num_kpts:
            raise ValueError(
                f"oks_sigmas has {len(sigmas)} values, expected {num_kpts}"
            )
        return [float(s) for s in sigmas]
    if num_kpts == len(COCO17_OKS_SIGMAS):
        return list(COCO17_OKS_SIGMAS)
    return [DEFAULT_KPT_SIGMA] * num_kpts


def kpt_oks(
    pred: torch.Tensor,
    gt: torch.Tensor,
    visible: torch.Tensor,
    area: torch.Tensor,
    sigmas: torch.Tensor,
    aspect: float = 1.0,
) -> torch.Tensor:
    """COCO OKS of broadcastable points, shape ``[...]``.

    ``pred`` / ``gt`` are ``[..., K, 2]``, ``visible`` ``[..., K]`` bool
    (label flag > 0), ``area`` ``[...]`` in the squared units of the
    coordinates and ``sigmas`` ``[K]``. Instances without labeled points get
    0. ``aspect`` is W / H when the coordinates are normalized by the image
    size: weighting dx^2 by it and dy^2 by its inverse gives the pixel-space
    OKS (OKS is scale-invariant). Pairwise ``[P, G]``:
    ``kpt_oks(pred[:, None], gt[None], visible[None], area[None], sigmas)``.
    """
    d = (pred - gt).pow(2)
    d2 = d[..., 0] * aspect + d[..., 1] / aspect
    e = d2 / ((2 * sigmas).pow(2) * (area[..., None] + 1e-9) * 2)
    vis = visible.to(e.dtype)
    return (torch.exp(-e) * vis).sum(-1) / vis.sum(-1).clamp(min=1)


def dice_cost(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    pred_masks = pred_masks.flatten(1).float()
    gt_masks = gt_masks.flatten(1).float()
    numerator = 2 * torch.einsum("qp,tp->qt", pred_masks, gt_masks)
    denominator = pred_masks.sum(dim=1, keepdim=True) + gt_masks.sum(
        dim=1, keepdim=False
    )
    return 1 - (numerator + eps) / (denominator + eps)


def sigmoid_focal_cost(
    pred_logits: torch.Tensor,
    gt_labels: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    pred_logits = pred_logits.float()
    gt_labels = gt_labels.float()
    pred_prob = pred_logits.sigmoid()
    neg_cost = (1 - alpha) * (pred_prob**gamma) * (-(1 - pred_prob + 1e-8).log())
    pos_cost = alpha * ((1 - pred_prob) ** gamma) * (-(pred_prob + 1e-8).log())
    cost = torch.einsum("qp,tp->qt", pos_cost, gt_labels) + torch.einsum(
        "qp,tp->qt", neg_cost, (1 - gt_labels)
    )
    return cost / pred_logits.shape[1]


class HungarianMatcher(nn.Module):
    """One-to-one matching between predictions and targets via LSAP.

    Returns ``{"indices": [(pred_idx, tgt_idx) per image]}``. Same contract as
    upstream D-FINE.
    """

    def __init__(
        self,
        weight_dict,
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
        kpt_sigmas=None,
        kpt_aspect: float = 1.0,
    ):
        """``kpt_sigmas`` turns on the keypoint costs (``cost_kpt_l1``,
        ``cost_kpt_oks``) for outputs that carry ``pred_kpts``; the
        pre-decoder and encoder outputs still match on boxes alone.
        ``kpt_aspect`` is the input W / H, so the OKS cost is the pixel-space
        one."""
        super().__init__()
        self.cost_class = weight_dict["cost_class"]
        self.cost_bbox = weight_dict["cost_bbox"]
        self.cost_giou = weight_dict["cost_giou"]
        self.cost_mask = weight_dict.get("cost_mask", 0.0)
        self.cost_mask_dice = weight_dict.get("cost_mask_dice", 0.0)
        self.kpt_sigmas = kpt_sigmas
        self.cost_kpt_l1 = weight_dict.get("cost_kpt_l1", 0)
        self.cost_kpt_oks = weight_dict.get("cost_kpt_oks", 0)
        self.kpt_aspect = kpt_aspect

        self.use_focal_loss = use_focal_loss
        self.alpha = alpha
        self.gamma = gamma

        assert self.cost_class != 0 or self.cost_bbox != 0 or self.cost_giou != 0, (
            "all costs cant be 0"
        )

    @torch.no_grad()
    def compute_cost_matrix(self, outputs: Dict[str, torch.Tensor], targets):
        """Build the pairwise matching cost on the predictions' device.

        Split out from :meth:`forward` so a caller matching several output
        levels (main + aux + enc) can enqueue the next level's cost on the
        device before draining the current one's ``.cpu()`` transfer, paying
        one overlapped drain per level instead of a full pipeline stall (see
        ``DFINECriterion.forward``).
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        if self.use_focal_loss:
            out_prob = F.sigmoid(outputs["pred_logits"].flatten(0, 1))
        else:
            out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)

        out_bbox = outputs["pred_boxes"].flatten(0, 1)

        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        if self.use_focal_loss:
            out_prob = out_prob[:, tgt_ids]
            neg_cost_class = (
                (1 - self.alpha)
                * (out_prob**self.gamma)
                * (-(1 - out_prob + 1e-8).log())
            )
            pos_cost_class = (
                self.alpha * ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            )
            cost_class = pos_cost_class - neg_cost_class
        else:
            cost_class = -out_prob[:, tgt_ids]

        # The broadcast form is bit-identical to ``torch.cdist(out_bbox,
        # tgt_bbox, p=1)`` but avoids cdist's slow one-thread-per-pair p=1
        # CUDA kernel (issue #763; measured on rfdetr in PR #761).
        cost_bbox = (out_bbox[:, None, :] - tgt_bbox[None, :, :]).abs().sum(-1)

        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox)
        )

        C = (
            self.cost_bbox * cost_bbox
            + self.cost_class * cost_class
            + self.cost_giou * cost_giou
        )
        C = C.view(bs, num_queries, -1)

        # Keypoint cost per image: the assignment only reads each image's own
        # [Q, T_b] block of the batched cost matrix.
        if self.kpt_sigmas is not None and "pred_kpts" in outputs and len(tgt_bbox):
            offset = 0
            for b, target in enumerate(targets):
                n_tgt = len(target["boxes"])
                C[b, :, offset : offset + n_tgt] += self._kpt_cost(
                    outputs["pred_kpts"][b], target
                )
                offset += n_tgt

        if (self.cost_mask > 0 or self.cost_mask_dice > 0) and "pred_masks" in outputs:
            pred_masks = outputs["pred_masks"]
            has_any_masks = any(
                "masks" in t and t["masks"] is not None and t["masks"].numel() > 0
                for t in targets
            )
            if pred_masks is not None and has_any_masks:
                _, q_mask, hm, wm = pred_masks.shape
                if q_mask != num_queries:
                    dn_num = q_mask - num_queries
                    if dn_num > 0:
                        pred_masks = pred_masks[:, dn_num:]

                sizes_local = [len(v["boxes"]) for v in targets]
                offset = 0
                for b in range(bs):
                    n_tgt = sizes_local[b]
                    if n_tgt == 0:
                        continue
                    target = targets[b]
                    if (
                        "masks" not in target
                        or target["masks"] is None
                        or target["masks"].numel() == 0
                    ):
                        offset += n_tgt
                        continue

                    tgt_masks = target["masks"].float().to(pred_masks.device)
                    if tgt_masks.shape[-2:] != (hm, wm):
                        tgt_masks = F.interpolate(
                            tgt_masks.unsqueeze(1),
                            size=(hm, wm),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(1)

                    pred_probs = pred_masks[b].sigmoid()
                    mask_cost = pred_probs.new_zeros((num_queries, n_tgt))
                    if self.cost_mask_dice > 0:
                        mask_cost = mask_cost + self.cost_mask_dice * dice_cost(
                            pred_probs, tgt_masks
                        )
                    if self.cost_mask > 0:
                        mask_cost = mask_cost + self.cost_mask * sigmoid_focal_cost(
                            pred_masks[b].flatten(1),
                            tgt_masks.flatten(1),
                            alpha=self.alpha,
                            gamma=self.gamma,
                        )
                    C[b, :, offset : offset + n_tgt] = (
                        C[b, :, offset : offset + n_tgt] + mask_cost
                    )
                    offset += n_tgt

        return C

    @torch.no_grad()
    def solve(self, cost_matrix, targets, return_topk=False):
        """Run the Hungarian assignment on a CPU cost matrix.

        ``cost_matrix`` is the [bs, num_queries, total_targets] output of
        :meth:`compute_cost_matrix` after ``.cpu()``.
        """
        sizes = [len(v["boxes"]) for v in targets]
        C = torch.nan_to_num(cost_matrix, nan=1.0)
        indices_pre = [
            linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))
        ]
        indices = [
            (
                torch.as_tensor(i, dtype=torch.int64),
                torch.as_tensor(j, dtype=torch.int64),
            )
            for i, j in indices_pre
        ]

        if return_topk:
            return {
                "indices_o2m": self.get_top_k_matches(
                    C, sizes=sizes, k=return_topk, initial_indices=indices_pre
                )
            }

        return {"indices": indices}

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets, return_topk=False):
        cost_matrix = self.compute_cost_matrix(outputs, targets)
        return self.solve(cost_matrix.cpu(), targets, return_topk=return_topk)

    def _kpt_cost(self, pred_kpts, target) -> torch.Tensor:
        """``[Q, T]`` keypoint cost of one image over labeled points; a GT
        without labeled points costs nothing."""
        pred = pred_kpts[..., :2].float()[:, None]  # [Q, 1, K, 2]
        tgt = target["kpts"].float()  # [T, K, 3]
        tgt_bbox = target["boxes"]
        vis = tgt[..., 2] > 0
        n_vis = vis.sum(-1).clamp(min=1)
        # Mean |dx| + |dy| per labeled point, image-normalized like the box L1.
        l1 = ((pred - tgt[None, ..., :2]).abs().sum(-1) * vis).sum(-1) / n_vis
        area = tgt_bbox[:, 2].float() * tgt_bbox[:, 3].float() * BOX_AREA_FACTOR
        sigmas = torch.as_tensor(self.kpt_sigmas, device=pred.device)
        oks = kpt_oks(
            pred, tgt[None, ..., :2], vis[None], area[None], sigmas, self.kpt_aspect
        )
        return self.cost_kpt_l1 * l1 + self.cost_kpt_oks * (1 - oks) * vis.any(-1)

    def get_top_k_matches(self, C, sizes, k=1, initial_indices=None):
        indices_list = []
        for i in range(k):
            indices_k = (
                [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
                if i > 0
                else initial_indices
            )
            indices_list.append(
                [
                    (
                        torch.as_tensor(i, dtype=torch.int64),
                        torch.as_tensor(j, dtype=torch.int64),
                    )
                    for i, j in indices_k
                ]
            )
            for c, idx_k in zip(C.split(sizes, -1), indices_k):
                idx_k = np.stack(idx_k)
                c[:, idx_k] = 1e6
        indices_list = [
            (
                torch.cat([indices_list[i][j][0] for i in range(k)], dim=0),
                torch.cat([indices_list[i][j][1] for i in range(k)], dim=0),
            )
            for j in range(len(sizes))
        ]
        return indices_list
