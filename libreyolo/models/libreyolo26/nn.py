"""LibreYOLO26 network: HGNetv2, a CSP-PAFPN neck and one head per task.

From LibreYOLO26 (https://github.com/LibreYOLO/libreyolo26, Apache-2.0). Module names
follow the released checkpoints. ``PartialAttention`` is based on timm (Apache-2.0):
the attention step is adapted from ``Attention`` in levit.py, Copyright 2021 Ross
Wightman and Copyright (c) 2015-present Facebook, Inc., and the position step follows
``PosConv`` in twins.py, Copyright (c) 2021 Meituan.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval
from torchvision.ops import StochasticDepth

from ..dfine.backbone import HG_Stage, HGNetv2, StemBlock
from .boxes import (
    angle_from_direction,
    boxes_from_distances,
    cell_centers,
    rotated_boxes_from_distances,
)
from .keypoints import CoordinateClassifier

ATTENTION_HEADS = 4
QUALITY_BIAS = 0.85  # sigmoid(0.85) is about 0.7, a typical overlap at the start
EXPORT_POSE_CANDIDATES = 300


@dataclass(frozen=True)
class Scale:
    """Everything that changes between the sizes."""

    backbone: str
    neck: tuple[int, int, int]
    depth: int
    box: tuple[int, int, int]
    cls: tuple[int, int, int]
    # Segmentation: number of masks, prototype width, mask branch width
    masks: int
    proto: int
    mask: int
    # Pose: keypoint branch width, joint features, bins for x and y
    pose: int
    joint: int
    bins: tuple[int, int]
    # Oriented boxes: angle branch width
    angle: int
    classifier: str
    fast_stem: bool = False
    p2: bool = False  # detail from stride 4 for the boxes


SCALES = {
    "n": Scale("B0", (64, 128, 192), 1, (48, 64, 64), (64, 96, 128), 32, 48, 48, 112, 96, (160, 224), 32, "B0", fast_stem=True),
    "s": Scale("B2", (128, 192, 256), 1, (64, 64, 64), (128, 128, 128), 64, 96, 64, 192, 112, (160, 224), 48, "B1"),
    "m": Scale("B2", (192, 256, 320), 2, (64, 64, 64), (192, 192, 192), 64, 128, 96, 256, 128, (192, 256), 48, "B2"),
    "l": Scale("B4", (256, 384, 512), 3, (64, 96, 128), (256, 320, 384), 64, 160, 112, 256, 128, (192, 256), 64, "B4", p2=True),
    "xl": Scale("B5", (304, 432, 544), 3, (96, 128, 160), (304, 368, 432), 80, 192, 128, 256, 128, (192, 256), 64, "B5", p2=True),
}


# =============================================================================
# Blocks
# =============================================================================


class ConvBNAct(nn.Module):
    """Convolution, batch normalization and activation."""

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, groups=1, act: type | None = nn.SiLU):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-3, momentum=0.03)
        self.act = act(inplace=True) if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(nn.Module):
    """Depthwise convolution, then a pointwise one."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = ConvBNAct(in_ch, in_ch, 3, stride, groups=in_ch)
        self.pw = ConvBNAct(in_ch, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))


class Bottleneck(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.cv1 = ConvBNAct(ch, ch)
        self.cv2 = ConvBNAct(ch, ch)

    def forward(self, x: Tensor) -> Tensor:
        return self.cv2(self.cv1(x))


class CSPStage(nn.Module):
    """Send half of the channels through the blocks and join every step at the end.

    From CSPNet (arXiv 1911.11929). Keeping every step is from VoVNet (arXiv 1904.09730).
    """

    def __init__(self, in_ch, out_ch, depth):
        super().__init__()
        hidden = out_ch // 2
        self.in_proj = ConvBNAct(in_ch, 2 * hidden, 1)
        self.blocks = nn.ModuleList(Bottleneck(hidden) for _ in range(depth))
        self.out_proj = ConvBNAct((2 + depth) * hidden, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        steps = list(self.in_proj(x).chunk(2, dim=1))
        for block in self.blocks:
            steps.append(block(steps[-1]))
        return self.out_proj(torch.cat(steps, dim=1))


class PyramidPool(nn.Module):
    """Look at the smallest map at several scales, an idea from SPP (arXiv 1406.4729)."""

    def __init__(self, ch):
        super().__init__()
        self.cv1 = ConvBNAct(ch, ch // 2, 1)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.cv2 = ConvBNAct(ch // 2 * 4, ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        scales = [self.cv1(x)]
        for _ in range(3):
            scales.append(self.pool(scales[-1]))
        return x + self.cv2(torch.cat(scales, dim=1))


class PartialAttention(nn.Module):
    """Attention over all positions for half of the channels. The other half waits.

    Three published ideas together: attention on half of the channels (YOLOv10, arXiv
    2405.14458), a depthwise convolution to tell it where things are (CPVT, arXiv
    2102.10882), and batch normalization with small queries and keys (LeViT, arXiv
    2104.01136).
    """

    def __init__(self, ch):
        super().__init__()
        half = ch // 2
        value = half // ATTENTION_HEADS
        key = max(16, 16 * math.ceil(value // 2 / 16))
        self.halves = [half, half]
        self.head_sizes = [key, key, value]
        self.scale = key**-0.5
        self.in_proj = ConvBNAct(ch, ch, 1)
        self.pos_embed = ConvBNAct(half, half, 3, groups=half, act=None)
        self.qkv_proj = ConvBNAct(half, ATTENTION_HEADS * sum(self.head_sizes), 1, act=None)
        self.attn_proj = ConvBNAct(half, half, 1, act=None)
        self.mlp = nn.Sequential(ConvBNAct(half, 2 * half, 1), ConvBNAct(2 * half, half, 1, act=None))
        self.out_proj = ConvBNAct(ch, ch, 1)

    def attend(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        per_head = self.qkv_proj(x).reshape(batch, ATTENTION_HEADS, -1, height * width)
        queries, keys, values = per_head.split(self.head_sizes, dim=2)
        weights = ((queries.transpose(2, 3) @ keys) * self.scale).softmax(dim=-1)
        gathered = values @ weights.transpose(2, 3)
        return self.attn_proj(gathered.reshape(batch, -1, height, width))

    def forward(self, x: Tensor) -> Tensor:
        waiting, active = self.in_proj(x).split(self.halves, dim=1)
        active = active + self.pos_embed(active)
        active = active + self.attend(active)
        active = active + self.mlp(active)
        return self.out_proj(torch.cat([waiting, active], dim=1))


# =============================================================================
# Backbone and neck
# =============================================================================


class FastStem(nn.Module):
    """Two convolutions of stride 2 in place of the first layers of HGNetv2."""

    def __init__(self, mid_ch, out_ch):
        super().__init__()
        self.c1 = ConvBNAct(3, mid_ch, 3, 2, act=nn.ReLU)
        self.c2 = ConvBNAct(mid_ch, out_ch, 3, 2, act=nn.ReLU)

    def forward(self, x: Tensor) -> Tensor:
        return self.c2(self.c1(x))


class Backbone(nn.Module):
    """HGNetv2 with its feature maps at strides 4, 8, 16 and 32.

    Built from the D-FINE port (Apache-2.0), with the module names of timm and without
    the scale and bias that HGNetv2 applies after each ReLU.
    """

    def __init__(self, name: str, fast_stem: bool = False):
        super().__init__()
        arch = HGNetv2.arch_configs[name]
        stem = arch["stem_channels"]
        self.stem = FastStem(24, stem[2]) if fast_stem else StemBlock(*stem)
        self.channels = []
        for i, (in_ch, mid_ch, out_ch, blocks, down, light, kernel, layers) in enumerate(arch["stage_config"].values()):
            self.add_module(f"stages_{i}", HG_Stage(in_ch, mid_ch, out_ch, blocks, layers, down, light, kernel))
            self.channels.append(out_ch)

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        features = []
        for i in range(4):
            x = getattr(self, f"stages_{i}")(x)
            features.append(x)
        return features

    def set_drop_path(self, rate: float) -> None:
        """Skip residual blocks at random in training, more often the deeper they are."""
        blocks = [block for i in range(4) for block in getattr(self, f"stages_{i}").blocks]
        for block, p in zip(blocks, torch.linspace(0, rate, len(blocks)).tolist()):
            block.drop_path = StochasticDepth(p, "row") if p > 0 else nn.Identity()


class BackboneWrapper(nn.Module):
    """Gives the backbone the ``backbone.net.`` prefix of the checkpoints."""

    def __init__(self, name: str, fast_stem: bool):
        super().__init__()
        self.net = Backbone(name, fast_stem)

    def forward(self, x: Tensor) -> list[Tensor]:
        return self.net(x)


class Neck(nn.Module):
    """CSP-PAFPN: mixes small details with the big picture, down and up again."""

    def __init__(self, in_ch, out_ch, depth, attention_out=True):
        super().__init__()
        c3, c4, c5 = out_ch
        self.lat3 = ConvBNAct(in_ch[0], c3, 1)
        self.lat4 = ConvBNAct(in_ch[1], c4, 1)
        self.lat5 = ConvBNAct(in_ch[2], c5, 1)
        self.sppf = PyramidPool(c5)
        self.p5_ctx = PartialAttention(c5)
        self.fpn_p4 = CSPStage(c5 + c4, c4, depth)
        self.fpn_p3 = CSPStage(c4 + c3, c3, depth)
        self.down_p3 = DWConv(c3, c3, stride=2)
        self.pan_p4 = CSPStage(c3 + c4, c4, depth)
        self.down_p4 = DWConv(c4, c4, stride=2)
        self.pan_p5 = CSPStage(c4 + c5, c5, depth)
        self.pan_p5_ctx = PartialAttention(c5) if attention_out else nn.Identity()

    def forward(self, p3: Tensor, p4: Tensor, p5: Tensor) -> list[Tensor]:
        p3, p4 = self.lat3(p3), self.lat4(p4)
        p5 = self.p5_ctx(self.sppf(self.lat5(p5)))
        n4 = self.fpn_p4(torch.cat((_resize_like(p5, p4), p4), dim=1))
        n3 = self.fpn_p3(torch.cat((_resize_like(n4, p3), p3), dim=1))
        o4 = self.pan_p4(torch.cat((self.down_p3(n3), n4), dim=1))
        o5 = self.pan_p5(torch.cat((self.down_p4(o4), p5), dim=1))
        return [n3, o4, self.pan_p5_ctx(o5)]


def _resize_like(x: Tensor, reference: Tensor, mode: str = "nearest") -> Tensor:
    align = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, size=reference.shape[-2:], mode=mode, **align)


# =============================================================================
# Heads
# =============================================================================


def _fp32(x: Tensor) -> Tensor:
    """Only casts if needed, because some export formats cannot express an empty cast."""
    return x if x.dtype == torch.float32 else x.float()


def _flat(outputs: list[Tensor]) -> Tensor:
    """Outputs of all levels as [B, N, C] in FP32."""
    return _fp32(torch.cat([x.flatten(2) for x in outputs], dim=2)).transpose(1, 2)


def _zero(conv: nn.Conv2d) -> nn.Conv2d:
    """A connection that changes nothing until it is trained."""
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def _small(conv: nn.Conv2d, bias: float = 0.0, std: float = 0.01) -> nn.Conv2d:
    nn.init.normal_(conv.weight, std=std)
    nn.init.constant_(conv.bias, bias)
    return conv


def _tower(in_ch, ch, depth=2) -> nn.Sequential:
    return nn.Sequential(*(ConvBNAct(in_ch if i == 0 else ch, ch) for i in range(depth)))


class DetectHead(nn.Module):
    """Separate branches for boxes and classes. Boxes are predicted directly.

    In training it returns the raw outputs of every level by name, otherwise decoded
    tensors: boxes [B, N, 4] in pixels and class scores [B, N, C].
    """

    strides: tuple[int, ...] = (8, 16, 32)

    def __init__(self, scale: Scale, num_classes: int, p2_ch: int = 0):
        super().__init__()
        self.num_classes = num_classes
        levels = slice(-len(self.strides), None)
        self.in_ch, self.box_ch = scale.neck[levels], scale.box[levels]
        cls_ch = scale.cls[levels]
        self.box_towers = nn.ModuleList(
            nn.Sequential(ConvBNAct(c, w), ConvBNAct(w, w), nn.Conv2d(w, 4, 1)) for c, w in zip(self.in_ch, self.box_ch)
        )
        self.p2_to_box = _zero(nn.Conv2d(p2_ch, self.box_ch[0], 2, 2)) if p2_ch else None
        self.cls_stems = nn.ModuleList(nn.Sequential(DWConv(c, w), DWConv(w, w)) for c, w in zip(self.in_ch, cls_ch))
        self.cls_preds = nn.ModuleList(nn.Conv2d(w, num_classes, 1) for w in cls_ch)
        self.ctx_s16_to_s8 = _zero(nn.Conv2d(cls_ch[1], cls_ch[0], 1)) if len(self.strides) == 3 else None
        for tower in self.box_towers:
            nn.init.constant_(tower[-1].bias, 2.0)
        for pred, stride in zip(self.cls_preds, self.strides):
            # About five objects per image, spread over cells and classes
            prior = max(1e-5, min(0.01, 5.0 / (num_classes * (640.0 / stride) ** 2)))
            nn.init.constant_(pred.bias, math.log(prior / (1.0 - prior)))

    def raw(self, feats: list[Tensor], p2: Tensor) -> tuple[dict, list[Tensor]]:
        box_feats = []
        for i, (tower, feat) in enumerate(zip(self.box_towers, feats)):
            x = tower[0](feat)
            if i == 0 and self.p2_to_box is not None:
                x = x + self.p2_to_box(p2)
            box_feats.append(tower[1](x))
        cls_feats = [stem(f) for stem, f in zip(self.cls_stems, feats)]
        if self.ctx_s16_to_s8 is not None:
            cls_feats[0] = cls_feats[0] + _resize_like(self.ctx_s16_to_s8(cls_feats[1]), cls_feats[0])
        return {
            "boxes": [tower[2](x) for tower, x in zip(self.box_towers, box_feats)],
            "scores": [pred(x) for pred, x in zip(self.cls_preds, cls_feats)],
        }, box_feats

    def add_box_features(self, taps: nn.ModuleList, feats: list[Tensor], box_feats: list[Tensor]) -> list[Tensor]:
        """Show the box branch to another one, without training it through there."""
        return [f + tap(b.detach() if self.training else b) for f, tap, b in zip(feats, taps, box_feats)]

    def decode(self, raw: dict, centers: Tensor, strides: Tensor) -> tuple[Tensor, ...]:
        return boxes_from_distances(_flat(raw["boxes"]), centers, strides), _flat(raw["scores"]).sigmoid()

    def forward(self, feats: list[Tensor], p2: Tensor):
        raw, _ = self.raw(feats[-len(self.strides) :], p2)
        return raw if self.training else self.decode_grid(raw)

    def decode_grid(self, raw: dict) -> tuple[Tensor, ...]:
        maps = raw["boxes"]
        with torch.autocast(maps[0].device.type, enabled=False):
            return self.decode(raw, *cell_centers([m.shape[-2:] for m in maps], self.strides, maps[0].device))


class SemanticAux(nn.Module):
    """Class of every pixel at stride 8. Only used in training."""

    def __init__(self, ch, num_classes):
        super().__init__()
        self.stem = DWConv(ch, ch)
        self.out = _small(nn.Conv2d(ch, num_classes, 1), bias=math.log(0.01 / 0.99))

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.stem(x))


class Prototypes(nn.Module):
    """Mask prototypes from P3, P4 and P5, joined with the edges of P2 at stride 4."""

    def __init__(self, in_ch, p2_ch, ch, num_masks, num_classes, light: bool):
        super().__init__()
        self.p3_lat, self.p4_lat, self.p5_lat = (ConvBNAct(c, ch, 1) for c in in_ch)
        self.s8_refine = DWConv(ch, ch) if light else ConvBNAct(ch, ch)
        self.p2_lat = ConvBNAct(p2_ch, ch, 1)
        self.s4_refine1 = DWConv(ch, ch)
        self.s4_refine2 = DWConv(ch, ch)
        self.out_proj = ConvBNAct(ch, num_masks, 1, act=None)
        self.sem_aux = SemanticAux(ch, num_classes)

    def forward(self, feats: list[Tensor], p2: Tensor) -> tuple[Tensor, Tensor | None]:
        p3, p4, p5 = feats
        x = self.p3_lat(p3) + _resize_like(self.p4_lat(p4), p3, "bilinear") + _resize_like(self.p5_lat(p5), p3, "bilinear")
        x = x + self.s8_refine(x)
        semantic = self.sem_aux(x) if self.training else None
        x = _resize_like(x, p2, "bilinear") + self.p2_lat(p2)
        x = x + self.s4_refine1(x)
        x = x + self.s4_refine2(x)
        return self.out_proj(x), semantic


class SegmentHead(DetectHead):
    """Adds mask coefficients [B, N, M], prototypes [B, M, H, W] and mask quality [B, N, 1]."""

    def __init__(self, scale: Scale, num_classes: int, p2_ch: int):
        super().__init__(scale, num_classes, p2_ch if scale.p2 else 0)
        ch, masks = scale.mask, scale.masks
        self.proto = Prototypes(self.in_ch, p2_ch, scale.proto, masks, num_classes, light=scale.fast_stem)
        self.mask_stems = nn.ModuleList(
            nn.Sequential(DWConv(c, ch), DWConv(ch, ch)) if i == 0 else _tower(c, ch) for i, c in enumerate(self.in_ch)
        )
        self.mask_preds = nn.ModuleList(_small(nn.Conv2d(ch, masks, 1)) for _ in self.in_ch)
        self.mask_ctx_s16_to_s8 = _zero(nn.Conv2d(ch, ch, 1))
        self.box_to_mask = nn.ModuleList(_zero(nn.Conv2d(c, ch, 1)) for c in self.box_ch)
        self.mask_iou_preds = nn.ModuleList(_small(nn.Conv2d(ch, 1, 1), QUALITY_BIAS) for _ in self.in_ch)

    def raw(self, feats, p2):
        raw, box_feats = super().raw(feats, p2)
        x = [stem(f) for stem, f in zip(self.mask_stems, feats)]
        x = self.add_box_features(self.box_to_mask, x, box_feats)
        x[0] = x[0] + _resize_like(self.mask_ctx_s16_to_s8(x[1]), x[0])
        raw["masks"] = [pred(f) for pred, f in zip(self.mask_preds, x)]
        raw["quality"] = [pred(f) for pred, f in zip(self.mask_iou_preds, x)]
        raw["protos"], raw["semantic"] = self.proto(feats, p2)
        return raw, box_feats

    def decode(self, raw, centers, strides):
        boxes, scores = super().decode(raw, centers, strides)
        return boxes, scores, _flat(raw["masks"]), _fp32(raw["protos"]), _flat(raw["quality"]).sigmoid()


class HeatmapAux(nn.Module):
    """A heatmap for each joint from P3. Only used in training."""

    def __init__(self, in_ch, num_keypoints):
        super().__init__()
        self.stem = ConvBNAct(in_ch, 128)
        self.out = _small(nn.Conv2d(128, num_keypoints, 1), bias=-2.19)

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.stem(x))


class PoseHead(DetectHead):
    """Adds a vector per cell, which ``dcc`` turns into keypoints after NMS.

    Works at strides 16 and 32. The decoded output is boxes, scores, pose vectors
    [B, N, P], keypoint visibility [B, N, K], pose quality [B, N, 1] and the cell
    centers in pixels [B, N, 2].
    """

    strides = (16, 32)

    def __init__(self, scale: Scale, num_classes: int, num_keypoints: int = 17):
        super().__init__(scale, num_classes)
        ch, k = scale.pose, num_keypoints
        self.num_keypoints = k
        levels = self.in_ch
        self.kpt_stems = nn.ModuleList(_tower(c, ch, depth=3) for c in levels)
        self.kpt_proxy_preds = nn.ModuleList(_small(nn.Conv2d(ch, 2 * k, 1)) for _ in levels)
        self.kpt_vis_preds = nn.ModuleList(_small(nn.Conv2d(ch, k, 1)) for _ in levels)
        self.kpt_pose_projs = nn.ModuleList(_small(nn.Conv2d(ch, ch, 1), std=0.02) for _ in levels)
        self.dcc = CoordinateClassifier(ch, k, scale.joint, scale.bins)
        self.kpt_ctx_s32_to_s16 = _zero(nn.Conv2d(ch, ch, 1))
        self.box_to_kpt = nn.ModuleList(_zero(nn.Conv2d(c, ch, 1)) for c in self.box_ch)
        self.kpt_oks_preds = nn.ModuleList(_small(nn.Conv2d(ch, 1, 1), QUALITY_BIAS) for _ in levels)
        self.kpt_hm_aux = HeatmapAux(scale.neck[0], k)

    def forward(self, feats, p2):
        raw, _ = self.raw(feats[1:], p2)
        if self.training:
            raw["heatmap"] = self.kpt_hm_aux(feats[0])
            return raw
        return self.decode_grid(raw)

    def raw(self, feats, p2):
        raw, box_feats = super().raw(feats, p2)
        x = [stem(f) for stem, f in zip(self.kpt_stems, feats)]
        x = self.add_box_features(self.box_to_kpt, x, box_feats)
        x[0] = x[0] + _resize_like(self.kpt_ctx_s32_to_s16(x[1]), x[0])
        raw["poses"] = [proj(f) for proj, f in zip(self.kpt_pose_projs, x)]
        raw["visible"] = [pred(f) for pred, f in zip(self.kpt_vis_preds, x)]
        raw["quality"] = [pred(f) for pred, f in zip(self.kpt_oks_preds, x)]
        if self.training:
            raw["proxy"] = [pred(f) for pred, f in zip(self.kpt_proxy_preds, x)]
        return raw, box_feats

    def decode(self, raw, centers, strides):
        boxes, scores = super().decode(raw, centers, strides)
        visible, quality = _flat(raw["visible"]).sigmoid(), _flat(raw["quality"]).sigmoid()
        return boxes, scores, _flat(raw["poses"]), visible, quality, (centers * strides).expand(boxes.shape[0], -1, -1)


class OBBHead(DetectHead):
    """Oriented boxes [B, N, 5] as x, y, width, height and angle, with their quality [B, N, 1].

    The direction is two numbers, so the angle has no jump at its limits.
    """

    def __init__(self, scale: Scale, num_classes: int, p2_ch: int = 0):
        super().__init__(scale, num_classes, p2_ch)
        ch = scale.angle
        self.angle_stems = nn.ModuleList(_tower(c, ch) for c in self.in_ch)
        self.angle_preds = nn.ModuleList(_small(nn.Conv2d(ch, 2, 1)) for _ in self.in_ch)
        self.angle_ctx_s32_to_s16 = _zero(nn.Conv2d(ch, ch, 1))
        self.angle_ctx_s16_to_s8 = _zero(nn.Conv2d(ch, ch, 1))
        self.box_to_angle = nn.ModuleList(_zero(nn.Conv2d(c, ch, 1)) for c in self.box_ch)
        self.obb_iou_preds = nn.ModuleList(_small(nn.Conv2d(ch, 1, 1), QUALITY_BIAS) for _ in self.in_ch)
        with torch.no_grad():
            for pred in self.angle_preds:
                pred.bias[0] = 1.0  # start without rotation

    def raw(self, feats, p2):
        raw, box_feats = super().raw(feats, p2)
        x = [stem(f) for stem, f in zip(self.angle_stems, feats)]
        x = self.add_box_features(self.box_to_angle, x, box_feats)
        x[1] = x[1] + _resize_like(self.angle_ctx_s32_to_s16(x[2]), x[1])
        x[0] = x[0] + _resize_like(self.angle_ctx_s16_to_s8(x[1]), x[0])
        raw["angles"] = [pred(f) for pred, f in zip(self.angle_preds, x)]
        raw["quality"] = [pred(f) for pred, f in zip(self.obb_iou_preds, x)]
        return raw, box_feats

    def decode(self, raw, centers, strides):
        *box, cos, sin = rotated_boxes_from_distances(_flat(raw["boxes"]), _flat(raw["angles"]), centers, strides)
        boxes = torch.cat((*box, angle_from_direction(cos, sin)), dim=-1)
        return boxes, _flat(raw["scores"]).sigmoid(), _flat(raw["quality"]).sigmoid()


# =============================================================================
# Models
# =============================================================================


class LibreYOLO26Model(nn.Module):
    """Backbone, neck and the head of a task. Takes RGB images in [0, 1]."""

    def __init__(self, size: str, num_classes: int = 80, task: str = "detect", num_keypoints: int = 17):
        super().__init__()
        scale = SCALES[size]
        self.task = task
        self.backbone = BackboneWrapper(scale.backbone, scale.fast_stem)
        p2_ch, *in_ch = self.backbone.net.channels
        self.neck = Neck(in_ch, scale.neck, scale.depth, attention_out=size != "n")
        if task == "pose":
            self.head = PoseHead(scale, num_classes, num_keypoints)
        elif task == "segment":
            self.head = SegmentHead(scale, num_classes, p2_ch)
        else:
            head = OBBHead if task == "obb" else DetectHead
            self.head = head(scale, num_classes, p2_ch if scale.p2 else 0)

    def forward(self, x: Tensor):
        p2, *feats = self.backbone(x)
        return self.head(self.neck(*feats), p2)


class ClassifyHead(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x.mean((2, 3)))


class LibreYOLO26Classifier(nn.Module):
    """The backbone with a linear layer. Takes images normalized for ImageNet."""

    def __init__(self, size: str, num_classes: int = 1000):
        super().__init__()
        scale = SCALES[size]
        self.backbone = Backbone(scale.classifier, scale.fast_stem)
        self.head = ClassifyHead(self.backbone.channels[-1], num_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.backbone(x)[-1])


def fuse(model: nn.Module) -> nn.Module:
    """Merge every batch normalization into its layer and drop what only training needs."""
    model.eval()
    for module in model.modules():
        if isinstance(getattr(module, "conv", None), nn.Conv2d) and isinstance(getattr(module, "bn", None), nn.BatchNorm2d):
            module.conv, module.bn = fuse_conv_bn_eval(module.conv, module.bn), nn.Identity()
    head = model.head
    if isinstance(head, SegmentHead):
        head.proto.sem_aux = None
    if isinstance(head, PoseHead):
        dcc = head.dcc
        dcc.pose_to_kpts_fc = fuse_linear_bn_eval(dcc.pose_to_kpts_fc, dcc.pose_to_kpts_bn)
        dcc.pose_to_kpts_bn = nn.Identity()
        head.kpt_hm_aux = head.kpt_proxy_preds = dcc.sigma_fc = None
    return model


def weights_version(model: nn.Module) -> list | None:
    """Changes whenever a weight is replaced or changed. None if a hook wants to see the layers.

    Runs before every prediction, so it walks the modules directly, which is several times
    faster than ``parameters()``. Edits through ``weight.data`` leave no trace in PyTorch.
    """
    version, todo = [], [model]
    while todo:
        module = todo.pop()
        if module._forward_hooks or module._forward_pre_hooks:
            return None
        for t in module._parameters.values():
            if t is not None:
                version += (t.data_ptr(), t._version)
        for t in module._buffers.values():
            if t is not None:
                version += (t.data_ptr(), t._version)
        todo += [m for m in module._modules.values() if m is not None]
    return version


class ExportWrapper(nn.Module):
    """A merged copy of the model with fixed cell centers, for export.

    Pose decodes keypoints [B, 300, K, 3] for the best candidates inside the network,
    because the layers that do it are part of the model.
    """

    def __init__(self, model: LibreYOLO26Model, imgsz: tuple[int, int]):
        super().__init__()
        self.model = fuse(copy.deepcopy(model))
        head = self.model.head
        device = next(model.parameters()).device
        centers, strides = cell_centers([(imgsz[0] // s, imgsz[1] // s) for s in head.strides], head.strides, device)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("strides", strides, persistent=False)

    def half(self):
        """Half precision cannot hold the positions of keypoints, so that layer stays in FP32."""
        super().half()
        if isinstance(self.model.head, PoseHead):
            self.model.head.dcc.float()
        return self

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        p2, *feats = self.model.backbone(x)
        head = self.model.head
        raw, _ = head.raw(self.model.neck(*feats)[-len(head.strides) :], p2)
        outputs = head.decode(raw, _fp32(self.centers), _fp32(self.strides))
        if not isinstance(head, PoseHead):
            return outputs
        best = outputs[1].amax(dim=-1).topk(min(EXPORT_POSE_CANDIDATES, len(self.centers)), dim=1).indices
        boxes, scores, poses, visible, quality, centers = (_pick(o, best) for o in outputs)
        points = head.dcc(poses, boxes, centers)
        return boxes, scores, torch.cat((points, visible.unsqueeze(-1)), dim=-1), quality


def _pick(x: Tensor, index: Tensor) -> Tensor:
    return x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
