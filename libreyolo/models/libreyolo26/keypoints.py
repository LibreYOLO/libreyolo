"""Keypoints as a classification of x and y over bins inside the enlarged box.

From LibreYOLO26 (Apache-2.0). Adapted from RTMO in OpenMMLab MMPose (Lu et al., CVPR
2024), Copyright (c) OpenMMLab, Apache-2.0: ``DCC`` and ``RTMCCBlock``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BOX_PADDING = 1.25
MIN_BOX_SIDE = 16.0
TEMPERATURE = 300.0
POSITION_CHANNELS = 128


class JointAttention(nn.Module):
    """Attention between the joints of a person, as a gated attention unit."""

    def __init__(self, num_keypoints: int, dim: int):
        super().__init__()
        self.sizes = [2 * dim, 2 * dim, dim]
        self.scale = 1.0 / math.sqrt(dim)
        self.norm_g = nn.Parameter(torch.ones(1))
        self.uv = nn.Linear(dim, sum(self.sizes), bias=False)
        self.o = nn.Linear(2 * dim, dim, bias=False)
        self.gamma_q = nn.Parameter(torch.ones(dim))
        self.gamma_k = nn.Parameter(torch.ones(dim))
        self.beta_q = nn.Parameter(torch.randn(num_keypoints, dim) * 0.02)
        self.beta_k = nn.Parameter(torch.randn(num_keypoints, dim) * 0.02)
        self.res_scale = nn.Parameter(torch.ones(dim))
        nn.init.xavier_uniform_(self.uv.weight)
        nn.init.xavier_uniform_(self.o.weight)

    def forward(self, x: Tensor) -> Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-5).sqrt()
        u, v, base = F.silu(self.uv(x / rms * self.norm_g)).split(self.sizes, dim=-1)
        queries = base * self.gamma_q + self.beta_q
        keys = base * self.gamma_k + self.beta_k
        attention = F.relu(queries @ keys.transpose(-1, -2) * self.scale).square()
        return x * self.res_scale + self.o(u * (attention @ v))


class CoordinateClassifier(nn.Module):
    """Turns pose vectors [..., C], boxes [..., 4] and cell centers [..., 2] into keypoints."""

    def __init__(self, in_ch: int, num_keypoints: int, dim: int, num_bins: tuple[int, int]):
        super().__init__()
        self.shape = (num_keypoints, dim)
        self.pose_to_kpts_fc = nn.Linear(in_ch, num_keypoints * dim)
        self.pose_to_kpts_bn = nn.BatchNorm1d(num_keypoints * dim)
        self.gau = JointAttention(num_keypoints, dim)
        self.x_fc = nn.Linear(POSITION_CHANNELS, dim)
        self.y_fc = nn.Linear(POSITION_CHANNELS, dim)
        self.sigma_fc = nn.Linear(in_ch, num_keypoints)  # expected error, only for training
        nn.init.normal_(self.sigma_fc.weight, std=0.01)
        nn.init.zeros_(self.sigma_fc.bias)
        self.register_buffer("x_base", torch.linspace(-0.5, 0.5, num_bins[0]))
        self.register_buffer("y_base", torch.linspace(-0.5, 0.5, num_bins[1]))
        half = POSITION_CHANNELS // 2
        self.register_buffer("inv_dim_t", TEMPERATURE ** (-torch.arange(half) / half))

    def _axis(self, joints: Tensor, low: Tensor, high: Tensor, center: Tensor, base: Tensor, fc: nn.Linear):
        """Position, probabilities and bins along one axis."""
        size = (high - low).clamp(min=MIN_BOX_SIDE) * BOX_PADDING
        bins = base * size + 0.5 * (low + high) - center
        waves = bins.unsqueeze(-1) * self.inv_dim_t
        encoded = fc(torch.cat((waves.cos(), waves.sin()), dim=-1))
        probs = (joints @ encoded.transpose(-1, -2)).clamp(-50.0, 50.0).softmax(dim=-1)
        return (probs * bins.unsqueeze(-2)).sum(dim=-1) + center, probs, bins + center

    def forward(self, poses: Tensor, boxes: Tensor, centers: Tensor, with_probs: bool = False):
        x = self.pose_to_kpts_fc(poses)
        bn = self.pose_to_kpts_bn
        if not isinstance(bn, nn.Identity):
            flat = x.reshape(-1, x.shape[-1])
            # Batch statistics need more than one person. They stay on this GPU, also with SyncBatchNorm:
            # another GPU may have no people in its images and would never answer.
            training = bn.training and len(flat) > 1
            x = F.batch_norm(
                flat, bn.running_mean, bn.running_var, bn.weight, bn.bias, training, bn.momentum, bn.eps
            ).reshape(x.shape)
        joints = self.gau(x.unflatten(-1, self.shape))
        x1, y1, x2, y2 = boxes.split(1, dim=-1)
        center_x, center_y = centers.split(1, dim=-1)
        x, x_probs, x_bins = self._axis(joints, x1, x2, center_x, self.x_base, self.x_fc)
        y, y_probs, y_bins = self._axis(joints, y1, y2, center_y, self.y_base, self.y_fc)
        points = torch.stack((x, y), dim=-1)
        if not with_probs:
            return points
        sigmas = (0.1 * self.sigma_fc(poses).sigmoid()).clamp(min=1e-3)
        return points, (x_probs, x_bins), (y_probs, y_bins), sigmas
