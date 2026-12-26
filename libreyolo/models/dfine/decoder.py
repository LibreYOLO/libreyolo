"""D-FINE transformer decoder with Fine-grained Distribution Refinement.

Ported from D-FINE (https://github.com/Peterande/D-FINE).
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
D-FINE-seg mask head, semantic head and keypoint head additions adapted from
https://github.com/ArgoHA/D-FINE-seg (Apache-2.0; keypoint and semantic heads
at commit 87169a0). Copyright (c) 2026 The D-FINE-seg Authors. All Rights Reserved.
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.

Differences from upstream:
- ``@register()`` + ``__share__`` stripped.
- ``Integral``, ``weighting_function``, ``distance2bbox`` imported from
  ``.fdr`` (the numerical core is isolated there for parity testing).
- ``deformable_attention_core_func_v2`` and small helpers imported from
  ``.ms_deform``.

Forward behavior is byte-identical to upstream: in eval mode the decoder
returns ``{"pred_logits": (B, num_queries, num_classes),
"pred_boxes": (B, num_queries, 4)}`` with boxes in ``cxcywh`` normalized to
``[0, 1]``.
"""

import copy
import functools
import math
from collections import OrderedDict
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from .denoising import get_contrastive_denoising_training_group
from .fdr import Integral, distance2bbox, weighting_function
from .ms_deform import (
    bias_init_with_prob,
    deformable_attention_core_func_v2,
    get_activation,
    inverse_sigmoid,
)


EVAL_CONSTANT_CACHE_LIMIT = 16


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, act="relu"):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.act = get_activation(act)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class MSDeformableAttention(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        num_levels=4,
        num_points=4,
        method="default",
        offset_scale=0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.offset_scale = offset_scale

        if isinstance(num_points, (list, tuple)):
            assert len(num_points) == num_levels
            num_points_list = list(num_points)
        else:
            num_points_list = [num_points for _ in range(num_levels)]

        self.num_points_list = num_points_list

        num_points_scale = [1 / n for n in num_points_list for _ in range(n)]
        self.register_buffer(
            "num_points_scale", torch.tensor(num_points_scale, dtype=torch.float32)
        )

        self.total_points = num_heads * sum(num_points_list)
        self.method = method

        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, (
            "embed_dim must be divisible by num_heads"
        )

        self.sampling_offsets = nn.Linear(embed_dim, self.total_points * 2)
        self.attention_weights = nn.Linear(embed_dim, self.total_points)

        self.ms_deformable_attn_core = functools.partial(
            deformable_attention_core_func_v2, method=self.method
        )

        self._reset_parameters()

        if method == "discrete":
            for p in self.sampling_offsets.parameters():
                p.requires_grad = False

    def _reset_parameters(self):
        init.constant_(self.sampling_offsets.weight, 0)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (
            2.0 * math.pi / self.num_heads
        )
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = grid_init / grid_init.abs().max(-1, keepdim=True).values
        grid_init = grid_init.reshape(self.num_heads, 1, 2).tile(
            [1, sum(self.num_points_list), 1]
        )
        scaling = torch.concat(
            [torch.arange(1, n + 1) for n in self.num_points_list]
        ).reshape(1, -1, 1)
        grid_init *= scaling
        self.sampling_offsets.bias.data[...] = grid_init.flatten()

        init.constant_(self.attention_weights.weight, 0)
        init.constant_(self.attention_weights.bias, 0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value: torch.Tensor,
        value_spatial_shapes: List[int],
    ):
        bs, Len_q = query.shape[:2]

        sampling_offsets = self.sampling_offsets(query)
        sampling_offsets = sampling_offsets.reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list), 2
        )

        attention_weights = self.attention_weights(query).reshape(
            bs, Len_q, self.num_heads, sum(self.num_points_list)
        )
        attention_weights = F.softmax(attention_weights, dim=-1)

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.tensor(value_spatial_shapes)
            offset_normalizer = offset_normalizer.flip([1]).reshape(
                1, 1, 1, self.num_levels, 1, 2
            )
            sampling_locations = (
                reference_points.reshape(bs, Len_q, 1, self.num_levels, 1, 2)
                + sampling_offsets / offset_normalizer
            )
        elif reference_points.shape[-1] == 4:
            num_points_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
            offset = (
                sampling_offsets
                * num_points_scale
                * reference_points[:, :, None, :, 2:]
                * self.offset_scale
            )
            sampling_locations = reference_points[:, :, None, :, :2] + offset
        else:
            raise ValueError(
                f"Last dim of reference_points must be 2 or 4, got {reference_points.shape[-1]}"
            )

        output = self.ms_deformable_attn_core(
            value,
            value_spatial_shapes,
            sampling_locations,
            attention_weights,
            self.num_points_list,
        )
        return output


class Gate(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate = nn.Linear(2 * d_model, 2 * d_model)
        bias = bias_init_with_prob(0.5)
        init.constant_(self.gate.bias, bias)
        init.constant_(self.gate.weight, 0)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x1, x2):
        gate_input = torch.cat([x1, x2], dim=-1)
        gates = torch.sigmoid(self.gate(gate_input))
        gate1, gate2 = gates.chunk(2, dim=-1)
        return self.norm(gate1 * x1 + gate2 * x2)


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_head=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        n_levels=4,
        n_points=4,
        cross_attn_method="default",
        layer_scale=None,
    ):
        super().__init__()
        if layer_scale is not None:
            dim_feedforward = round(layer_scale * dim_feedforward)
            d_model = round(layer_scale * d_model)

        self.self_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformableAttention(
            d_model, n_head, n_levels, n_points, method=cross_attn_method
        )
        self.dropout2 = nn.Dropout(dropout)

        self.gateway = Gate(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        init.xavier_uniform_(self.linear1.weight)
        init.xavier_uniform_(self.linear2.weight)

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        return self.linear2(self.dropout3(self.activation(self.linear1(tgt))))

    def forward(
        self,
        target,
        reference_points,
        value,
        spatial_shapes,
        attn_mask=None,
        query_pos_embed=None,
    ):
        q = k = self.with_pos_embed(target, query_pos_embed)

        target2, _ = self.self_attn(q, k, value=target, attn_mask=attn_mask)
        target = target + self.dropout1(target2)
        target = self.norm1(target)

        target2 = self.cross_attn(
            self.with_pos_embed(target, query_pos_embed),
            reference_points,
            value,
            spatial_shapes,
        )
        target = self.gateway(target, self.dropout2(target2))

        target2 = self.forward_ffn(target)
        target = target + self.dropout4(target2)
        target = self.norm3(target.clamp(min=-65504, max=65504))
        return target


class KeypointDecoderLayer(TransformerDecoderLayer):
    """Decoder layer over keypoint tokens ``[B, N, K, C]``.

    Self-attention runs among the K points of one instance; deformable
    cross-attention samples around each point's own reference box.
    """

    def forward(self, target, reference_points, value, spatial_shapes, query_pos_embed):
        b, n, k, c = target.shape
        q = (target + query_pos_embed).reshape(b * n, k, c)
        target2, _ = self.self_attn(q, q, value=target.reshape(b * n, k, c))
        target = self.norm1(target + target2.reshape(b, n, k, c))

        q = (target + query_pos_embed).reshape(b, n * k, c)
        ref = reference_points.reshape(b, n * k, 1, 4)
        target2 = self.cross_attn(q, ref, value, spatial_shapes)
        target = self.gateway(target, target2.reshape(b, n, k, c))
        target = target + self.forward_ffn(target)
        return self.norm3(target.clamp(min=-65504, max=65504))


class KeypointDecoder(nn.Module):
    """Refine the keypoints of the top-scoring instances, one token per point.

    Each point token samples the encoder memory around its current location,
    attends to the instance's other points and predicts a box-relative
    residual; presence and visible logits refine the same way. Every layer
    starts as the identity (zero-initialized heads), so an untrained decoder
    returns the per-query head's points unchanged.
    """

    def __init__(
        self,
        num_kpts,
        hidden_dim,
        nhead,
        dim_feedforward,
        num_levels,
        num_points,
        num_layers,
        ref_scale=0.25,
    ):
        super().__init__()
        self.ref_scale = ref_scale  # sampling extent around a point, x its box size
        layer = KeypointDecoderLayer(
            hidden_dim, nhead, dim_feedforward, 0.0, "relu", num_levels, num_points
        )
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(num_layers))
        self.kpt_embed = nn.Embedding(num_kpts, hidden_dim)
        self.instance_proj = nn.Linear(hidden_dim, hidden_dim)
        self.pos_head = MLP(4, 2 * hidden_dim, hidden_dim, 2)
        # Per point: dx, dy and the log Laplace scales x / y (train-only uncertainty).
        self.reg_head = nn.ModuleList(
            MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)
        )
        self.score_head = nn.ModuleList(nn.Linear(hidden_dim, 2) for _ in range(num_layers))
        for head in list(self.reg_head) + list(self.score_head):
            last = head.layers[-1] if isinstance(head, MLP) else head
            init.constant_(last.weight, 0)
            init.constant_(last.bias, 0)
        init.xavier_uniform_(self.pos_head.layers[0].weight)
        init.xavier_uniform_(self.pos_head.layers[1].weight)
        # Instance keypoint quality: the logit of the predicted OKS, for rescoring.
        self.quality_head = MLP(hidden_dim, hidden_dim, 1, 2)

    def forward(self, h, boxes, kpts, value, spatial_shapes):
        """Refine ``kpts``.

        ``h`` is ``[B, N, C]``, ``boxes`` ``[B, N, 4]`` cxcywh and ``kpts``
        ``[B, N, K, 4]`` (x, y, presence logit, visible logit). Returns the
        stacked per-layer points ``[L, B, N, K, C]`` (every layer with the two
        log scales, C=6, in training; the last layer, C=4, in eval) and the
        instance quality logit ``[B, N]``.
        """
        wh = boxes[..., None, 2:].detach()
        xy, logits = kpts[..., :2].detach(), kpts[..., 2:].detach()
        target = self.instance_proj(h)[:, :, None] + self.kpt_embed.weight
        out = []
        for i, layer in enumerate(self.layers):
            ref = torch.cat([xy, (wh * self.ref_scale).expand_as(xy)], -1)
            pos = self.pos_head(ref).clamp(min=-10, max=10)
            target = layer(target, ref, value, spatial_shapes, pos)
            reg = self.reg_head[i](target)
            xy = xy + reg[..., :2] * wh
            logits = logits + self.score_head[i](target)
            if self.training:
                out.append(torch.cat([xy, logits, reg[..., 2:]], -1))
            elif i == len(self.layers) - 1:
                out.append(torch.cat([xy, logits], -1))
            xy, logits = xy.detach(), logits.detach()
        return torch.stack(out), self.quality_head(target.mean(2)).squeeze(-1)


class LQE(nn.Module):
    def __init__(self, k, hidden_dim, num_layers, reg_max, act="relu"):
        super().__init__()
        self.k = k
        self.reg_max = reg_max
        self.reg_conf = MLP(4 * (k + 1), hidden_dim, 1, num_layers, act=act)
        init.constant_(self.reg_conf.layers[-1].bias, 0)
        init.constant_(self.reg_conf.layers[-1].weight, 0)

    def forward(self, scores, pred_corners):
        B, L, _ = pred_corners.size()
        prob = F.softmax(pred_corners.reshape(B, L, 4, self.reg_max + 1), dim=-1)
        prob_topk, _ = prob.topk(self.k, dim=-1)
        stat = torch.cat([prob_topk, prob_topk.mean(dim=-1, keepdim=True)], dim=-1)
        quality_score = self.reg_conf(stat.reshape(B, L, -1))
        return scores + quality_score


class MaskDecoder(nn.Module):
    """Fuse encoder PAN features into a shared mask feature map.

    D-FINE-seg uses the finest encoder output plus upsampled coarser outputs,
    smooths the fused map, and upsamples to quarter resolution. Per-query mask
    logits are produced by a dot product between this map and a query mask
    embedding from ``mask_head``.
    """

    def __init__(self, in_chs, out_ch=256):
        super().__init__()
        n_groups = 32
        self.lateral = nn.ModuleList(
            [nn.Conv2d(ch, out_ch, kernel_size=1, bias=False) for ch in in_chs]
        )
        self.bn = nn.ModuleList([nn.GroupNorm(n_groups, out_ch) for _ in in_chs])
        self.fusion_conv = nn.Conv2d(
            out_ch,
            out_ch,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.fusion_norm = nn.GroupNorm(n_groups, out_ch)
        self.up_conv = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(n_groups, out_ch)
        self.act = nn.ReLU(inplace=True)
        self._reset_parameters()

    def _reset_parameters(self):
        init.kaiming_normal_(self.up_conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, feats):
        f0 = self.bn[0](self.lateral[0](feats[0]))
        x = f0
        for i in range(1, len(feats)):
            t = self.bn[i](self.lateral[i](feats[i]))
            x = x + F.interpolate(
                t,
                size=f0.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = self.act(self.fusion_norm(self.fusion_conv(x)))
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.act(self.bn1(self.up_conv(x)))


def conv_gn_act(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(32, out_ch),
        nn.ReLU(inplace=True),
    )


class SemSegDecoder(nn.Module):
    """Dense per-pixel head for the semantic task.

    Takes the decoder slot of ``LibreDFINEModel`` and bypasses the whole
    query / matcher path: the instance-segmentation ``MaskDecoder`` fuser
    (same attribute name, so ``-seg`` weights transfer), a two-conv neck and a
    1x1 classifier. Logits are produced at 1/4 scale and upsampled x4
    (bilinear) to the input resolution. ``aux_head`` is train-only deep
    supervision on the finest encoder feature. Upstream names the outputs
    ``sem_seg_logits``/``sem_seg_logits_aux``; they are returned under the
    ``semantic_logits`` key the shared semantic validator and exporter read.
    """

    def __init__(
        self,
        num_classes,
        feat_channels,
        mask_dim=256,
        mask_low_level_ch=None,
        neck_dim=128,
        dropout=0.1,
        aux=True,
    ):
        super().__init__()
        in_chs = list(feat_channels)
        if mask_low_level_ch is not None:  # nano: prepend the backbone 1/8 feature
            in_chs = [int(mask_low_level_ch)] + in_chs
        self.num_classes = int(num_classes)
        self.mask_decoder = MaskDecoder(in_chs=in_chs, out_ch=mask_dim)
        self.neck = nn.Sequential(
            conv_gn_act(mask_dim, neck_dim), conv_gn_act(neck_dim, neck_dim)
        )
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(neck_dim, num_classes, 1)
        self.aux_head = (
            nn.Sequential(
                conv_gn_act(feat_channels[0], neck_dim),
                nn.Dropout2d(dropout),
                nn.Conv2d(neck_dim, num_classes, 1),
            )
            if aux
            else None
        )

    def forward(self, feats, targets=None, low_level_feat=None):
        del targets
        mask_feats = list(feats) if low_level_feat is None else [low_level_feat] + list(feats)
        x = self.mask_decoder(mask_feats)  # (B, mask_dim, H/4, W/4)
        logits_q = self.classifier(self.dropout(self.neck(x)))  # (B, C, H/4, W/4)
        logits = F.interpolate(logits_q, scale_factor=4.0, mode="bilinear", align_corners=False)
        out = {"semantic_logits": logits}  # (B, C, H, W)
        if self.training and self.aux_head is not None:
            aux = self.aux_head(feats[0])
            out["semantic_logits_aux"] = F.interpolate(
                aux, size=logits.shape[-2:], mode="bilinear", align_corners=False
            )
        return out


class TransformerDecoder(nn.Module):
    """Transformer decoder implementing Fine-grained Distribution Refinement (FDR)."""

    def __init__(
        self,
        hidden_dim,
        decoder_layer,
        decoder_layer_wide,
        num_layers,
        num_head,
        reg_max,
        reg_scale,
        up,
        eval_idx=-1,
        layer_scale=2,
        activation="relu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.layer_scale = layer_scale
        self.num_head = num_head
        # Set by ``emit_loss_outputs`` while training-time validation computes
        # the criterion: eval otherwise scores only the ``eval_idx`` layer,
        # which is not enough for the auxiliary-decoder loss terms.
        self.emit_loss_outputs = False
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.up = up
        self.reg_scale = reg_scale
        self.reg_max = reg_max
        self.layers = nn.ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(self.eval_idx + 1)]
            + [
                copy.deepcopy(decoder_layer_wide)
                for _ in range(num_layers - self.eval_idx - 1)
            ]
        )
        self.lqe_layers = nn.ModuleList(
            [copy.deepcopy(LQE(4, 64, 2, reg_max, act=activation)) for _ in range(num_layers)]
        )

    def value_op(
        self, memory, value_proj, value_scale, memory_mask, memory_spatial_shapes
    ):
        value = value_proj(memory) if value_proj is not None else memory
        value = (
            F.interpolate(memory, size=value_scale)
            if value_scale is not None
            else value
        )
        if memory_mask is not None:
            value = value * memory_mask.to(value.dtype).unsqueeze(-1)
        value = value.reshape(value.shape[0], value.shape[1], self.num_head, -1)
        split_shape = [h * w for h, w in memory_spatial_shapes]
        return value.permute(0, 2, 3, 1).split(split_shape, dim=-1)

    def convert_to_deploy(self):
        self.project = weighting_function(
            self.reg_max, self.up, self.reg_scale, deploy=True
        )
        self.layers = self.layers[: self.eval_idx + 1]
        self.lqe_layers = nn.ModuleList(
            [nn.Identity()] * self.eval_idx + [self.lqe_layers[self.eval_idx]]
        )

    def forward(
        self,
        target,
        ref_points_unact,
        memory,
        spatial_shapes,
        bbox_head,
        score_head,
        query_pos_head,
        pre_bbox_head,
        integral,
        up,
        reg_scale,
        attn_mask=None,
        memory_mask=None,
        dn_meta=None,
        return_queries=False,
    ):
        output = target
        output_detach = pred_corners_undetach = 0
        value = self.value_op(memory, None, None, memory_mask, spatial_shapes)

        dec_out_bboxes = []
        dec_out_logits = []
        dec_out_pred_corners = []
        dec_out_refs = []
        dec_out_queries = [] if return_queries else None
        if not hasattr(self, "project"):
            project = weighting_function(self.reg_max, up, reg_scale)
        else:
            project = self.project

        ref_points_detach = F.sigmoid(ref_points_unact)

        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach.unsqueeze(2)
            query_pos_embed = query_pos_head(ref_points_detach).clamp(min=-10, max=10)

            if i >= self.eval_idx + 1 and self.layer_scale > 1:
                query_pos_embed = F.interpolate(
                    query_pos_embed, scale_factor=self.layer_scale
                )
                value = self.value_op(
                    memory, None, query_pos_embed.shape[-1], memory_mask, spatial_shapes
                )
                output = F.interpolate(output, size=query_pos_embed.shape[-1])
                output_detach = output.detach()

            output = layer(
                output,
                ref_points_input,
                value,
                spatial_shapes,
                attn_mask,
                query_pos_embed,
            )
            if return_queries:
                dec_out_queries.append(output)

            if i == 0:
                pre_bboxes = F.sigmoid(
                    pre_bbox_head(output) + inverse_sigmoid(ref_points_detach)
                )
                pre_scores = score_head[0](output)
                ref_points_initial = pre_bboxes.detach()

            pred_corners = bbox_head[i](output + output_detach) + pred_corners_undetach
            inter_ref_bbox = distance2bbox(
                ref_points_initial, integral(pred_corners, project), reg_scale
            )

            score_every_layer = self.training or self.emit_loss_outputs
            if score_every_layer or i == self.eval_idx:
                scores = score_head[i](output)
                scores = self.lqe_layers[i](scores, pred_corners)
                dec_out_logits.append(scores)
                dec_out_bboxes.append(inter_ref_bbox)
                dec_out_pred_corners.append(pred_corners)
                dec_out_refs.append(ref_points_initial)

                if not score_every_layer:
                    break

            pred_corners_undetach = pred_corners
            ref_points_detach = inter_ref_bbox.detach()
            output_detach = output.detach()

        return (
            torch.stack(dec_out_bboxes),
            torch.stack(dec_out_logits),
            torch.stack(dec_out_pred_corners),
            torch.stack(dec_out_refs),
            pre_bboxes,
            pre_scores,
            torch.stack(dec_out_queries) if return_queries else None,
        )


class DFINETransformer(nn.Module):
    def __init__(
        self,
        num_classes=80,
        hidden_dim=256,
        num_queries=300,
        feat_channels=(512, 1024, 2048),
        feat_strides=(8, 16, 32),
        num_levels=3,
        num_points=4,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        num_denoising=100,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learn_query_content=False,
        eval_spatial_size=None,
        eval_idx=-1,
        eps=1e-2,
        aux_loss=True,
        cross_attn_method="default",
        query_select_method="default",
        reg_max=32,
        reg_scale=4.0,
        layer_scale=1,
        enable_mask_head=False,
        mask_dim=256,
        mask_low_level_ch=None,
        num_kpts=0,
        num_kpt_layers=0,
        num_kpt_queries=50,
        kpt_dn_noise=0.0,
        kpt_rescore=0.0,
        kpt_ref_scale=0.25,
        kpt_dn_groups=1,
    ):
        """``num_kpts > 0`` adds the D-FINE-seg keypoint head: per decoder
        layer, per point (dx, dy, presence logit, visible logit) relative to
        the box, refined for the ``num_kpt_queries`` top-scoring queries by a
        ``num_kpt_layers``-deep ``KeypointDecoder``. ``kpt_rescore`` (eval
        only) ranks refined queries by ``cls^(1 - a) * quality^a``;
        ``kpt_dn_noise`` / ``kpt_dn_groups`` control train-only keypoint
        denoising.
        """
        super().__init__()
        feat_channels = list(feat_channels)
        feat_strides = list(feat_strides)
        assert len(feat_channels) <= num_levels
        assert len(feat_strides) == len(feat_channels)

        for _ in range(num_levels - len(feat_strides)):
            feat_strides.append(feat_strides[-1] * 2)

        self.hidden_dim = hidden_dim
        scaled_dim = round(layer_scale * hidden_dim)
        self.nhead = nhead
        self.feat_strides = feat_strides
        self.num_levels = num_levels
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.eps = eps
        self.num_layers = num_layers
        self.eval_spatial_size = eval_spatial_size
        self.aux_loss = aux_loss
        self.reg_max = reg_max
        self.enable_mask_head = bool(enable_mask_head)
        self.mask_dim = int(mask_dim)
        self.num_kpts = int(num_kpts)
        self.num_kpt_queries = int(num_kpt_queries)
        self.kpt_dn_noise = float(kpt_dn_noise)
        self.kpt_dn_groups = int(kpt_dn_groups)
        self.kpt_rescore = float(kpt_rescore)
        self._anchor_cache = OrderedDict()
        # See ``TransformerDecoder.emit_loss_outputs``: eval assembles a
        # two-key inference dict, and the criterion needs the training keys.
        self.emit_loss_outputs = False

        assert query_select_method in ("default", "one2many", "agnostic")
        assert cross_attn_method in ("default", "discrete")
        self.cross_attn_method = cross_attn_method
        self.query_select_method = query_select_method

        self._build_input_proj_layer(feat_channels)

        self.up = nn.Parameter(torch.tensor([0.5]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([reg_scale]), requires_grad=False)
        decoder_layer = TransformerDecoderLayer(
            hidden_dim,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            num_levels,
            num_points,
            cross_attn_method=cross_attn_method,
        )
        decoder_layer_wide = TransformerDecoderLayer(
            hidden_dim,
            nhead,
            dim_feedforward,
            dropout,
            activation,
            num_levels,
            num_points,
            cross_attn_method=cross_attn_method,
            layer_scale=layer_scale,
        )
        self.decoder = TransformerDecoder(
            hidden_dim,
            decoder_layer,
            decoder_layer_wide,
            num_layers,
            nhead,
            reg_max,
            self.reg_scale,
            self.up,
            eval_idx,
            layer_scale,
            activation=activation,
        )

        if self.enable_mask_head:
            mask_in_chs = (
                [int(mask_low_level_ch)] + feat_channels
                if mask_low_level_ch is not None
                else feat_channels
            )
            self.mask_decoder = MaskDecoder(in_chs=mask_in_chs, out_ch=self.mask_dim)
            self.mask_head = MLP(
                hidden_dim,
                hidden_dim,
                self.mask_dim,
                3,
                act=activation,
            )

        self.num_denoising = num_denoising
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale
        if num_denoising > 0:
            self.denoising_class_embed = nn.Embedding(
                num_classes + 1, hidden_dim, padding_idx=num_classes
            )
            init.normal_(self.denoising_class_embed.weight[:-1])

        self.learn_query_content = learn_query_content
        if learn_query_content:
            self.tgt_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_pos_head = MLP(4, 2 * hidden_dim, hidden_dim, 2, act=activation)

        self.enc_output = nn.Sequential(
            OrderedDict(
                [
                    ("proj", nn.Linear(hidden_dim, hidden_dim)),
                    ("norm", nn.LayerNorm(hidden_dim)),
                ]
            )
        )

        if query_select_method == "agnostic":
            self.enc_score_head = nn.Linear(hidden_dim, 1)
        else:
            self.enc_score_head = nn.Linear(hidden_dim, num_classes)

        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3, act=activation)

        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.dec_score_head = nn.ModuleList(
            [nn.Linear(hidden_dim, num_classes) for _ in range(self.eval_idx + 1)]
            + [
                nn.Linear(scaled_dim, num_classes)
                for _ in range(num_layers - self.eval_idx - 1)
            ]
        )
        self.pre_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3, act=activation)
        self.dec_bbox_head = nn.ModuleList(
            [
                MLP(hidden_dim, hidden_dim, 4 * (self.reg_max + 1), 3, act=activation)
                for _ in range(self.eval_idx + 1)
            ]
            + [
                MLP(scaled_dim, scaled_dim, 4 * (self.reg_max + 1), 3, act=activation)
                for _ in range(num_layers - self.eval_idx - 1)
            ]
        )
        self.integral = Integral(self.reg_max)

        if self.num_kpts:
            self.kpt_head = nn.ModuleList(
                [
                    MLP(hidden_dim, hidden_dim, self.num_kpts * 4, 3, act=activation)
                    for _ in range(self.eval_idx + 1)
                ]
                + [
                    MLP(scaled_dim, scaled_dim, self.num_kpts * 4, 3, act=activation)
                    for _ in range(num_layers - self.eval_idx - 1)
                ]
            )
            if num_kpt_layers:
                self.kpt_decoder = KeypointDecoder(
                    self.num_kpts,
                    hidden_dim,
                    nhead,
                    dim_feedforward,
                    num_levels,
                    num_points,
                    int(num_kpt_layers),
                    kpt_ref_scale,
                )

        if self.eval_spatial_size:
            anchors, valid_mask = self._generate_anchors()
            self.register_buffer("anchors", anchors)
            self.register_buffer("valid_mask", valid_mask)
            self._eval_spatial_shape_key = self._spatial_shape_key(
                [
                    [int(self.eval_spatial_size[0] / s), int(self.eval_spatial_size[1] / s)]
                    for s in self.feat_strides
                ]
            )
        else:
            self._eval_spatial_shape_key = None

        self._reset_parameters(feat_channels)

    def convert_to_deploy(self):
        self.dec_score_head = nn.ModuleList(
            [nn.Identity()] * self.eval_idx + [self.dec_score_head[self.eval_idx]]
        )
        self.dec_bbox_head = nn.ModuleList(
            [
                self.dec_bbox_head[i] if i <= self.eval_idx else nn.Identity()
                for i in range(len(self.dec_bbox_head))
            ]
        )

    def _reset_parameters(self, feat_channels):
        bias = bias_init_with_prob(0.01)
        init.constant_(self.enc_score_head.bias, bias)
        init.constant_(self.enc_bbox_head.layers[-1].weight, 0)
        init.constant_(self.enc_bbox_head.layers[-1].bias, 0)

        init.constant_(self.pre_bbox_head.layers[-1].weight, 0)
        init.constant_(self.pre_bbox_head.layers[-1].bias, 0)

        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls_.bias, bias)
            if hasattr(reg_, "layers"):
                init.constant_(reg_.layers[-1].weight, 0)
                init.constant_(reg_.layers[-1].bias, 0)

        if self.num_kpts:  # points start at the box center
            for head in self.kpt_head:
                init.constant_(head.layers[-1].weight, 0)
                init.constant_(head.layers[-1].bias, 0)

        init.xavier_uniform_(self.enc_output[0].weight)
        if self.learn_query_content:
            init.xavier_uniform_(self.tgt_embed.weight)
        init.xavier_uniform_(self.query_pos_head.layers[0].weight)
        init.xavier_uniform_(self.query_pos_head.layers[1].weight)
        for m, in_channels in zip(self.input_proj, feat_channels):
            if in_channels != self.hidden_dim:
                init.xavier_uniform_(m[0].weight)

    def _build_input_proj_layer(self, feat_channels):
        self.input_proj = nn.ModuleList()
        for in_channels in feat_channels:
            if in_channels == self.hidden_dim:
                self.input_proj.append(nn.Identity())
            else:
                self.input_proj.append(
                    nn.Sequential(
                        OrderedDict(
                            [
                                (
                                    "conv",
                                    nn.Conv2d(
                                        in_channels, self.hidden_dim, 1, bias=False
                                    ),
                                ),
                                ("norm", nn.BatchNorm2d(self.hidden_dim)),
                            ]
                        )
                    )
                )

        in_channels = feat_channels[-1]

        for _ in range(self.num_levels - len(feat_channels)):
            if in_channels == self.hidden_dim:
                self.input_proj.append(nn.Identity())
            else:
                self.input_proj.append(
                    nn.Sequential(
                        OrderedDict(
                            [
                                (
                                    "conv",
                                    nn.Conv2d(
                                        in_channels,
                                        self.hidden_dim,
                                        3,
                                        2,
                                        padding=1,
                                        bias=False,
                                    ),
                                ),
                                ("norm", nn.BatchNorm2d(self.hidden_dim)),
                            ]
                        )
                    )
                )
                in_channels = self.hidden_dim

    def _get_encoder_input(self, feats: List[torch.Tensor]):
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        if self.num_levels > len(proj_feats):
            len_srcs = len(proj_feats)
            for i in range(len_srcs, self.num_levels):
                if i == len_srcs:
                    proj_feats.append(self.input_proj[i](feats[-1]))
                else:
                    proj_feats.append(self.input_proj[i](proj_feats[-1]))

        feat_flatten = []
        spatial_shapes = []
        for feat in proj_feats:
            _, _, h, w = feat.shape
            feat_flatten.append(feat.flatten(2).permute(0, 2, 1))
            spatial_shapes.append([h, w])

        feat_flatten = torch.concat(feat_flatten, 1)
        return feat_flatten, spatial_shapes

    def _generate_anchors(
        self, spatial_shapes=None, grid_size=0.05, dtype=torch.float32, device="cpu"
    ):
        if spatial_shapes is None:
            spatial_shapes = []
            eval_h, eval_w = self.eval_spatial_size
            for s in self.feat_strides:
                spatial_shapes.append([int(eval_h / s), int(eval_w / s)])

        anchors = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(h), torch.arange(w), indexing="ij"
            )
            grid_xy = torch.stack([grid_x, grid_y], dim=-1)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / torch.tensor([w, h], dtype=dtype)
            wh = torch.ones_like(grid_xy) * grid_size * (2.0**lvl)
            lvl_anchors = torch.concat([grid_xy, wh], dim=-1).reshape(-1, h * w, 4)
            anchors.append(lvl_anchors)

        anchors = torch.concat(anchors, dim=1).to(device)
        valid_mask = ((anchors > self.eps) * (anchors < 1 - self.eps)).all(
            -1, keepdim=True
        )
        anchors = torch.log(anchors / (1 - anchors))
        # Invalid anchors are pushed out of range; native uses +inf, but TRT mishandles inf
        # (and it overflows in fp16), collapsing accuracy. A large finite sentinel gives the
        # same effect (downstream sigmoid saturates these to degenerate boxes that get filtered).
        anchors = torch.where(valid_mask, anchors, torch.full_like(anchors, 1e4))

        return anchors, valid_mask

    @staticmethod
    def _spatial_shape_key(spatial_shapes):
        return tuple((int(h), int(w)) for h, w in spatial_shapes)

    def _cache_anchors(self, key, anchors, valid_mask):
        self._anchor_cache[key] = (anchors, valid_mask)
        self._anchor_cache.move_to_end(key)
        while len(self._anchor_cache) > EVAL_CONSTANT_CACHE_LIMIT:
            self._anchor_cache.popitem(last=False)

    def _get_anchors_for_spatial_shapes(self, spatial_shapes, memory):
        shape_key = self._spatial_shape_key(spatial_shapes)
        key = (shape_key, memory.device, memory.dtype)
        cached = self._anchor_cache.get(key)
        if cached is None:
            if shape_key == self._eval_spatial_shape_key and hasattr(self, "anchors"):
                anchors = self.anchors.to(device=memory.device, dtype=memory.dtype)
                valid_mask = self.valid_mask.to(device=memory.device)
            else:
                anchors, valid_mask = self._generate_anchors(
                    spatial_shapes, dtype=memory.dtype, device=memory.device
                )
            self._cache_anchors(key, anchors, valid_mask)
        else:
            self._anchor_cache.move_to_end(key)
            anchors, valid_mask = cached
        return anchors, valid_mask

    def _get_decoder_input(
        self,
        memory: torch.Tensor,
        spatial_shapes,
        denoising_logits=None,
        denoising_bbox_unact=None,
    ):
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(
                spatial_shapes, dtype=memory.dtype, device=memory.device
            )
        else:
            anchors, valid_mask = self._get_anchors_for_spatial_shapes(
                spatial_shapes, memory
            )
        if memory.shape[0] > 1:
            anchors = anchors.repeat(memory.shape[0], 1, 1)

        memory = valid_mask.to(memory.dtype) * memory

        output_memory = self.enc_output(memory)
        enc_outputs_logits = self.enc_score_head(output_memory)

        enc_topk_bboxes_list, enc_topk_logits_list = [], []
        enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
            output_memory, enc_outputs_logits, anchors, self.num_queries
        )

        enc_topk_bbox_unact = self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors

        if self.training or self.emit_loss_outputs:
            enc_topk_bboxes = F.sigmoid(enc_topk_bbox_unact)
            enc_topk_bboxes_list.append(enc_topk_bboxes)
            enc_topk_logits_list.append(enc_topk_logits)

        if self.learn_query_content:
            content = self.tgt_embed.weight.unsqueeze(0).tile([memory.shape[0], 1, 1])
        else:
            content = enc_topk_memory.detach()

        enc_topk_bbox_unact = enc_topk_bbox_unact.detach()

        if denoising_bbox_unact is not None:
            enc_topk_bbox_unact = torch.concat(
                [denoising_bbox_unact, enc_topk_bbox_unact], dim=1
            )
            content = torch.concat([denoising_logits, content], dim=1)

        return content, enc_topk_bbox_unact, enc_topk_bboxes_list, enc_topk_logits_list

    def _select_topk(
        self,
        memory: torch.Tensor,
        outputs_logits: torch.Tensor,
        outputs_anchors_unact: torch.Tensor,
        topk: int,
    ):
        if self.query_select_method == "default":
            _, topk_ind = torch.topk(outputs_logits.max(-1).values, topk, dim=-1)
        elif self.query_select_method == "one2many":
            _, topk_ind = torch.topk(outputs_logits.flatten(1), topk, dim=-1)
            topk_ind = topk_ind // self.num_classes
        elif self.query_select_method == "agnostic":
            _, topk_ind = torch.topk(outputs_logits.squeeze(-1), topk, dim=-1)

        topk_anchors = outputs_anchors_unact.gather(
            dim=1,
            index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_anchors_unact.shape[-1]),
        )
        topk_logits = (
            outputs_logits.gather(
                dim=1,
                index=topk_ind.unsqueeze(-1).repeat(1, 1, outputs_logits.shape[-1]),
            )
            if (self.training or self.emit_loss_outputs)
            else None
        )
        topk_memory = memory.gather(
            dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, memory.shape[-1])
        )
        return topk_memory, topk_logits, topk_anchors

    def _should_do_masks(self, targets):
        del targets
        return self.enable_mask_head

    def _mask_logits_from_queries(self, queries, mask_feat):
        mask_embed = self.mask_head(queries)
        scale = mask_embed.shape[-1] ** -0.5
        mask_embed = mask_embed * scale
        return torch.einsum("bqc,bchw->bqhw", mask_embed, mask_feat)

    def _kpts_from_h(self, hs, boxes, every_layer):
        """Per-query keypoints ``[L, B, Q, K, 4]``: (x, y) normalized, presence
        and visible logits.

        A point is its box center plus a box-relative offset, unbounded so it
        may leave the box. Every layer adds a correction to the previous
        layer's (detached) offset, like the box refinement; only the last
        layer is decoded unless ``every_layer`` (loss-shaped outputs).
        """
        offsets, out = None, []
        for i, h in enumerate(hs):
            raw = self.kpt_head[i](h).reshape(h.shape[0], h.shape[1], self.num_kpts, 4)
            offsets = raw[..., :2] if offsets is None else raw[..., :2] + offsets.detach()
            if every_layer or i == len(hs) - 1:
                box = boxes[i if every_layer else -1].detach().unsqueeze(-2)
                out.append(torch.cat([box[..., :2] + offsets * box[..., 2:], raw[..., 2:]], -1))
        return torch.stack(out)

    def _refine_kpts(self, h, logits, boxes, kpts, value, spatial_shapes):
        """Run the keypoint decoder on the top ``num_kpt_queries`` queries by
        score; the others keep the per-query head's points.

        Returns the points ``[L, B, Q, K, C]`` and the quality ``[B, Q, 2]``
        (quality logit, 1 where the query was refined).
        """
        n = min(self.num_kpt_queries, logits.shape[1])
        idx = torch.topk(logits.detach().max(-1).values, n, dim=1).indices  # [B, N]

        def take(x):
            index = idx.reshape(*idx.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])
            return x.gather(1, index)

        refined, quality = self.kpt_decoder(take(h), take(boxes), take(kpts), value, spatial_shapes)
        # Queries outside the top N keep the per-query points (log scale 0).
        base = F.pad(kpts, (0, refined.shape[-1] - kpts.shape[-1]))
        index = idx[:, :, None, None].expand(-1, -1, *refined.shape[-2:])
        refined = torch.stack([base.scatter(1, index, r) for r in refined])
        quality = torch.stack([quality, torch.ones_like(quality)], -1)
        quality = quality.new_zeros(*logits.shape[:2], 2).scatter(
            1, idx[..., None].expand(-1, -1, 2), quality
        )
        return refined, quality

    def _rescore(self, logits, quality):
        """Refined queries score ``cls^(1 - a) * quality^a`` with
        ``a = kpt_rescore``, so a detection whose points are likely off ranks
        lower (COCO keypoint AP ranks by score)."""
        a = self.kpt_rescore
        score = F.sigmoid(logits).pow(1 - a) * F.sigmoid(quality[..., :1]).pow(a)
        return torch.where(quality[..., 1:] > 0, inverse_sigmoid(score), logits)

    def _denoise_kpts(self, h, boxes, kpts, targets, num_groups, value, spatial_shapes):
        """Train-only keypoint denoising.

        The keypoint decoder starts from the GT points plus uniform noise
        (``kpt_dn_noise`` x the GT box size per axis) and learns to pull them
        back. It runs on the positive queries of the first ``kpt_dn_groups``
        denoising groups (slot ``g * 2M + j`` is GT ``j``); unlabeled points
        start from the per-query head. Returns ``[L, B, G * M, K, C]``.
        """
        m = max(len(t["labels"]) for t in targets)
        g = min(self.kpt_dn_groups, num_groups)
        arange = functools.partial(torch.arange, device=h.device)
        slots = (arange(g)[:, None] * 2 * m + arange(m)).flatten()
        gt = kpts.new_zeros(kpts.shape[0], m, *kpts.shape[2:3], 3)
        gt_wh = kpts.new_zeros(kpts.shape[0], m, 1, 2)
        for i, t in enumerate(targets):
            gt[i, : len(t["labels"])] = t["kpts"]
            gt_wh[i, : len(t["labels"]), 0] = t["boxes"][:, 2:]
        gt, gt_wh, kpts = gt.repeat(1, g, 1, 1), gt_wh.repeat(1, g, 1, 1), kpts[:, slots]
        noise = (torch.rand_like(gt[..., :2]) * 2 - 1) * self.kpt_dn_noise * gt_wh
        xy = torch.where(gt[..., 2:] > 0, gt[..., :2] + noise, kpts[..., :2])
        kpts = torch.cat([xy, kpts[..., 2:]], -1)
        return self.kpt_decoder(h[:, slots], boxes[:, slots], kpts, value, spatial_shapes)[0]

    def forward(self, feats, targets=None, low_level_feat=None):
        enable_mask_head = self._should_do_masks(targets)
        enable_kpt_head = self.num_kpts > 0
        loss_shaped = self.training or self.emit_loss_outputs
        memory, spatial_shapes = self._get_encoder_input(feats)

        if self.training and self.num_denoising > 0 and targets is not None:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = (
                get_contrastive_denoising_training_group(
                    targets,
                    self.num_classes,
                    self.num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=1.0,
                )
            )
        else:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = (
                None,
                None,
                None,
                None,
            )

        (
            init_ref_contents,
            init_ref_points_unact,
            enc_topk_bboxes_list,
            enc_topk_logits_list,
        ) = self._get_decoder_input(
            memory, spatial_shapes, denoising_logits, denoising_bbox_unact
        )

        (
            out_bboxes,
            out_logits,
            out_corners,
            out_refs,
            pre_bboxes,
            pre_logits,
            hs,
        ) = (
            self.decoder(
                init_ref_contents,
                init_ref_points_unact,
                memory,
                spatial_shapes,
                self.dec_bbox_head,
                self.dec_score_head,
                self.query_pos_head,
                self.pre_bbox_head,
                self.integral,
                self.up,
                self.reg_scale,
                attn_mask=attn_mask,
                dn_meta=dn_meta,
                return_queries=enable_mask_head or enable_kpt_head,
            )
        )
        out_kpts = (
            self._kpts_from_h(hs, out_bboxes, every_layer=loss_shaped)
            if enable_kpt_head
            else None
        )
        dn_out_kpts = None

        if self.training and dn_meta is not None:
            dn_pre_logits, pre_logits = torch.split(
                pre_logits, dn_meta["dn_num_split"], dim=1
            )
            dn_pre_bboxes, pre_bboxes = torch.split(
                pre_bboxes, dn_meta["dn_num_split"], dim=1
            )
            dn_out_bboxes, out_bboxes = torch.split(
                out_bboxes, dn_meta["dn_num_split"], dim=2
            )
            dn_out_logits, out_logits = torch.split(
                out_logits, dn_meta["dn_num_split"], dim=2
            )
            dn_out_corners, out_corners = torch.split(
                out_corners, dn_meta["dn_num_split"], dim=2
            )
            dn_out_refs, out_refs = torch.split(
                out_refs, dn_meta["dn_num_split"], dim=2
            )
            if hs is not None:
                dn_hs, hs = torch.split(hs, dn_meta["dn_num_split"], dim=2)
            else:
                dn_hs = None
            if enable_kpt_head:
                dn_out_kpts, out_kpts = torch.split(
                    out_kpts, dn_meta["dn_num_split"], dim=2
                )
        else:
            dn_hs = None

        # Keypoint decoder: the final points, plus the per-query head and every
        # refine layer but the last for the loss.
        kpts = kpt_quality = None
        kpt_refine_aux, kpt_dn = [], []
        if enable_kpt_head:
            kpts = out_kpts[-1]
            if hasattr(self, "kpt_decoder"):
                value = self.decoder.value_op(memory, None, None, None, spatial_shapes)
                refined, kpt_quality = self._refine_kpts(
                    hs[-1], out_logits[-1], out_bboxes[-1], kpts, value, spatial_shapes
                )
                kpt_refine_aux = [kpts] + list(refined[:-1])
                kpts = refined[-1]
                if not self.training and self.kpt_rescore > 0:
                    rescored = self._rescore(out_logits[-1], kpt_quality)
                    out_logits = torch.cat([out_logits[:-1], rescored[None]])
                has_dn = dn_meta is not None and dn_meta["dn_num_group"] > 0
                if self.training and self.kpt_dn_noise > 0 and has_dn:
                    kpt_dn = self._denoise_kpts(
                        dn_hs[-1],
                        dn_out_bboxes[-1],
                        dn_out_kpts[-1],
                        targets,
                        dn_meta["dn_num_group"],
                        value,
                        spatial_shapes,
                    )

        if enable_mask_head:
            mask_feats = (
                list(feats)
                if low_level_feat is None
                else [low_level_feat] + list(feats)
            )
            mask_feat = self.mask_decoder(mask_feats)
            pred_masks = self._mask_logits_from_queries(hs[-1], mask_feat)
            aux_masks = [
                self._mask_logits_from_queries(h, mask_feat) for h in hs[:-1]
            ]
            dn_pred_masks = None
            dn_aux_masks = None
            if self.training and dn_meta is not None and dn_hs is not None:
                dn_pred_masks = self._mask_logits_from_queries(dn_hs[-1], mask_feat)
                dn_aux_masks = [
                    self._mask_logits_from_queries(h, mask_feat) for h in dn_hs[:-1]
                ]
        else:
            pred_masks = None
            aux_masks = None
            dn_pred_masks = None
            dn_aux_masks = None

        # ``emit_loss_outputs`` reproduces the training-shaped dict during
        # validation. ``out_logits[-1]`` is the same layer either way because
        # loss outputs are only allowed when ``eval_idx`` is the last layer.
        if loss_shaped:
            out = {
                "pred_logits": out_logits[-1],
                "pred_boxes": out_bboxes[-1],
                "pred_corners": out_corners[-1],
                "ref_points": out_refs[-1],
                "up": self.up,
                "reg_scale": self.reg_scale,
            }
            if enable_mask_head:
                out["pred_masks"] = pred_masks
            if enable_kpt_head:
                out["pred_kpts"] = kpts
                out["kpt_aux_outputs"] = [{"pred_kpts": k} for k in kpt_refine_aux]
                out["kpt_dn_outputs"] = [{"pred_kpts": k} for k in kpt_dn]
                if kpt_quality is not None:
                    out["pred_kpt_quality"] = kpt_quality
        else:
            out = {"pred_logits": out_logits[-1], "pred_boxes": out_bboxes[-1]}
            if enable_mask_head:
                out["pred_masks"] = torch.sigmoid(pred_masks)
            if enable_kpt_head:
                # (x, y) normalized to the input canvas, presence and visible
                # probabilities.
                out["pred_kpts"] = torch.cat([kpts[..., :2], kpts[..., 2:].sigmoid()], -1)

        if loss_shaped and self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss2(
                out_logits[:-1],
                out_bboxes[:-1],
                out_corners[:-1],
                out_refs[:-1],
                out_corners[-1],
                out_logits[-1],
                aux_masks=aux_masks if enable_mask_head else None,
                aux_kpts=out_kpts[:-1] if enable_kpt_head else None,
            )
            out["enc_aux_outputs"] = self._set_aux_loss(
                enc_topk_logits_list, enc_topk_bboxes_list
            )
            out["pre_outputs"] = {"pred_logits": pre_logits, "pred_boxes": pre_bboxes}
            out["enc_meta"] = {"class_agnostic": self.query_select_method == "agnostic"}

            if dn_meta is not None:
                out["dn_outputs"] = self._set_aux_loss2(
                    dn_out_logits,
                    dn_out_bboxes,
                    dn_out_corners,
                    dn_out_refs,
                    dn_out_corners[-1],
                    dn_out_logits[-1],
                    aux_masks=dn_aux_masks if enable_mask_head else None,
                    aux_kpts=dn_out_kpts if enable_kpt_head else None,
                )
                if enable_mask_head and dn_pred_masks is not None:
                    out["dn_pred_masks"] = dn_pred_masks
                out["dn_pre_outputs"] = {
                    "pred_logits": dn_pre_logits,
                    "pred_boxes": dn_pre_bboxes,
                }
                out["dn_meta"] = dn_meta

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class, outputs_coord)
        ]

    @torch.jit.unused
    def _set_aux_loss2(
        self,
        outputs_class,
        outputs_coord,
        outputs_corners,
        outputs_ref,
        teacher_corners=None,
        teacher_logits=None,
        aux_masks=None,
        aux_kpts=None,
    ):
        results = []
        for idx, (a, b, c, d) in enumerate(
            zip(outputs_class, outputs_coord, outputs_corners, outputs_ref)
        ):
            item = {
                "pred_logits": a,
                "pred_boxes": b,
                "pred_corners": c,
                "ref_points": d,
                "teacher_corners": teacher_corners,
                "teacher_logits": teacher_logits,
            }
            if aux_masks is not None and idx < len(aux_masks):
                item["pred_masks"] = aux_masks[idx]
            if aux_kpts is not None and idx < len(aux_kpts):
                item["pred_kpts"] = aux_kpts[idx]
            results.append(item)
        return results
