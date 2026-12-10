"""EC backbone: ECViT + adapter.

Ported from EdgeCrafter (Apache-2.0):
    https://github.com/Intellindust-AI-Lab/EdgeCrafter
    engine/edgecrafter/ecvit.py

The upstream module fuses last-N transformer-block outputs, reshapes back to
2D, and bilinearly resamples to three pyramid levels (strides 8/16/32) which
the HybridEncoder consumes. State-dict keys are kept byte-identical to upstream
so weight conversion needs no per-tensor remap inside the backbone.
"""

from __future__ import annotations

import math
import warnings
from functools import partial
from typing import List, Literal, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dfine.encoder import ConvNormLayer_fuse


# ---------- RoPE ------------------------------------------------------------


class RopePositionEmbedding(nn.Module):
    """2D RoPE with separate H/W normalization (matches DINOv3)."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        head_dim = embed_dim // num_heads
        assert head_dim % 4 == 0, "Head dimension must be divisible by 4 for 2D RoPE"
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError(
                "Either `base` or `min_period`+`max_period` must be provided."
            )

        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = head_dim
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype
        self.register_buffer(
            "periods",
            torch.empty(head_dim // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_weights()

    def _init_weights(self):
        device = self.periods.device
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        if self.base is not None:
            periods = self.base ** (
                2
                * torch.arange(self.D_head // 4, device=device, dtype=dtype)
                / (self.D_head // 2)
            )
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(
                0, 1, self.D_head // 4, device=device, dtype=dtype
            )
            periods = self.max_period * (base ** (exponents - 1))
        self.periods.data.copy_(periods)

    def forward(self, *, H: int, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.periods.device
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        dd = {"device": device, "dtype": dtype}

        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW
            coords_w = torch.arange(0.5, W, **dd) / max_HW
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H
            coords_w = torch.arange(0.5, W, **dd) / W
        else:  # min
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW
            coords_w = torch.arange(0.5, W, **dd) / min_HW

        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
        coords = coords.flatten(0, 1)
        coords = 2.0 * coords - 1.0

        if self.training and self.shift_coords is not None:
            coords += torch.empty(2, **dd).uniform_(
                -self.shift_coords, self.shift_coords
            )[None, :]
        if self.training and self.jitter_coords is not None:
            jitter = (
                torch.empty(2, **dd).uniform_(
                    -np.log(self.jitter_coords), np.log(self.jitter_coords)
                )
            ).exp()
            coords *= jitter[None, :]
        if self.training and self.rescale_coords is not None:
            rescale = (
                torch.empty(1, **dd).uniform_(
                    -np.log(self.rescale_coords), np.log(self.rescale_coords)
                )
            ).exp()
            coords *= rescale

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).repeat(1, 2)
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        return sin.unsqueeze(0).unsqueeze(0), cos.unsqueeze(0).unsqueeze(0)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


# ---------- Patch embed -----------------------------------------------------


class ConvPyramidPatchEmbed(nn.Module):
    """5-conv pyramid stem (patch_size=16) producing the ViT token sequence."""

    def __init__(self, embed_dim: int = 192, patch_size: int = 16, act: str = "relu"):
        super().__init__()
        assert patch_size == 16, "Only support patch_size=16 for ConvPyramidPatchEmbed"
        num_stages = int(math.log2(patch_size)) - 1
        ratios = [2**i for i in range(num_stages, 0, -1)]
        channels = [embed_dim // r for r in ratios]
        self.convs = nn.ModuleList(
            [
                ConvNormLayer_fuse(in_ch, out_ch, 3, 2, act=act)
                for in_ch, out_ch in zip([3] + channels[:-1], channels)
            ]
        )
        self.proj = nn.Conv2d(
            channels[-1], embed_dim, kernel_size=3, stride=2, padding=1
        )

    def forward(self, x):
        for conv in self.convs:
            x = conv(x)
        return self.proj(x)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        patch_size = (
            (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        )
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        return self.proj(x)


# ---------- Block utilities -------------------------------------------------


def drop_path(
    x: torch.Tensor, drop_prob: float = 0.0, training: bool = False
) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    return x.div(keep_prob) * random_tensor.floor()


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn(
            "mean is more than 2 std from [a, b] in trunc_normal_. Distribution may be incorrect.",
            stacklevel=2,
        )
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)  # noqa: E741
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.SiLU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope_sincos=None):
        B, N, C = x.shape
        head_dim = C // self.num_heads
        # Split in 3D [B, N, 3*C] -> three [B, N, C] instead of 5D unbind so
        # Hexagon HTP avoids slow 5D Split_to_slice kernels (~28 ms across 12 blocks).
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.reshape(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = k.reshape(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = v.reshape(B, N, self.num_heads, head_dim).transpose(1, 2)

        if rope_sincos is not None:
            sin, cos = rope_sincos
            if sin.shape[2] == N:
                q = apply_rope(q, sin, cos)
                k = apply_rope(k, sin, cos)
            else:
                q_cls, q_patch = q[:, :, :1, :], q[:, :, 1:, :]
                k_cls, k_patch = k[:, :, :1, :], k[:, :, 1:, :]
                q_patch = apply_rope(q_patch, sin, cos)
                k_patch = apply_rope(k_patch, sin, cos)
                q = torch.cat((q_cls, q_patch), dim=2)
                k = torch.cat((k_cls, k_patch), dim=2)

        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.SiLU,
        norm_layer=nn.LayerNorm,
        ffn_layer=Mlp,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=int(dim * ffn_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, rope_sincos=None):
        x = x + self.drop_path(self.attn(self.norm1(x), rope_sincos=rope_sincos))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------- ViT + adapter ---------------------------------------------------


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=192,
        depth=12,
        num_heads=3,
        ffn_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        return_layers=(10, 11),
        embed_layer=ConvPyramidPatchEmbed,
        norm_layer=None,
        act_layer=None,
        ffn_layer=Mlp,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1
        self.return_layers = list(return_layers)
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.GELU  # upstream forces GELU regardless of arg

        if embed_layer is PatchEmbed:
            self.patch_embed = embed_layer(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            self.patch_embed = embed_layer(embed_dim=embed_dim, patch_size=patch_size)
        self.patch_size = patch_size

        self.register_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    ffn_layer=ffn_layer,
                )
                for i in range(depth)
            ]
        )

        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100.0,
            normalize_coords="separate",
        )
        self.init_weights()

    def init_weights(self):
        self.apply(self._init_vit_weights)
        self.rope_embed._init_weights()
        trunc_normal_(self.register_token, std=0.02)

    @staticmethod
    def _init_vit_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x):
        outs: List[torch.Tensor] = []
        x_embed = self.patch_embed(x)
        _, _, H, W = x_embed.shape

        x_embed = x_embed.flatten(2).transpose(1, 2)
        register_token = self.register_token.expand(x_embed.shape[0], -1, -1)
        x = torch.cat((register_token, x_embed), dim=1)
        sin, cos = self.rope_embed(H=H, W=W)
        # Pre-pad register token slot with identity rotation (sin=0, cos=1) once
        # instead of slicing/concatenating q and k inside every attention block.
        zero_pad = torch.zeros_like(sin[:, :, :1, :])
        one_pad = torch.ones_like(cos[:, :, :1, :])
        rope_sincos = (
            torch.cat((zero_pad, sin), dim=2),
            torch.cat((one_pad, cos), dim=2),
        )

        for i, blk in enumerate(self.blocks):
            x = blk(x, rope_sincos=rope_sincos)
            if i in self.return_layers:
                outs.append(x[:, 1:])
        return outs


_EMBED_LAYERS = {
    "ConvPyramidPatchEmbed": ConvPyramidPatchEmbed,
    "PatchEmbed": PatchEmbed,
}

_FFN_LAYERS = {
    "mlp": Mlp,
}


class ViTAdapter(nn.Module):
    """ECViT backbone wrapper: fuse last-N transformer outputs into a 3-level pyramid.

    Output: list of three tensors at strides 8, 16, 32 (relative to input).
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        patch_size: int = 16,
        interaction_indexes: Tuple[int, ...] = (10, 11),
        proj_dim: int | None = None,
        num_levels: int = 3,
        embed_layer: str = "ConvPyramidPatchEmbed",
        ffn_layer: str = "mlp",
        ffn_ratio: float = 4.0,
        depth: int = 12,
        **kwargs,
    ):
        super().__init__()

        if embed_layer not in _EMBED_LAYERS:
            raise ValueError(f"Unknown embed_layer: {embed_layer}")
        if ffn_layer not in _FFN_LAYERS:
            raise ValueError(f"Unknown ffn_layer: {ffn_layer}")
        if num_levels != 3:
            raise NotImplementedError("Only num_levels=3 supported")

        self.backbone = VisionTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            return_layers=interaction_indexes,
            patch_size=patch_size,
            embed_layer=_EMBED_LAYERS[embed_layer],
            ffn_layer=_FFN_LAYERS[ffn_layer],
            ffn_ratio=ffn_ratio,
            **kwargs,
        )

        self.interaction_indexes = list(interaction_indexes)
        self.patch_size = patch_size
        self.num_levels = num_levels

        self.proj_dim = [proj_dim] * num_levels if proj_dim is not None else [embed_dim]
        self.projector = nn.ModuleList(
            [
                ConvNormLayer_fuse(embed_dim, dim, kernel_size=1, stride=1)
                for dim in self.proj_dim
            ]
        )

    def forward(self, x):
        H_c = x.shape[2] // self.patch_size
        W_c = x.shape[3] // self.patch_size
        bs = x.shape[0]

        return_layers = self.backbone(x)
        fused = torch.mean(torch.stack(return_layers), dim=0)
        fused = fused.transpose(1, 2).contiguous().view(bs, -1, H_c, W_c)

        proj_feats = []
        for i in range(self.num_levels):
            scale = 2 ** (1 - i)
            resize_H = int(H_c * scale)
            resize_W = int(W_c * scale)
            feat = F.interpolate(
                fused, size=(resize_H, resize_W), mode="bilinear", align_corners=False
            )
            proj_feats.append(feat)

        if len(self.projector) == 1:
            proj_feats[-1] = self.projector[-1](proj_feats[-1])
        else:
            proj_feats = [
                layer(feat) for layer, feat in zip(self.projector, proj_feats)
            ]

        return proj_feats
