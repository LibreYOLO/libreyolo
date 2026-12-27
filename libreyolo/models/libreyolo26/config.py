"""LibreYOLO26 fine-tuning defaults.

The detection values are the recipe behind the published RF100-VL scores: one recipe for
all sizes and datasets, 100 epochs with 16 images per step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ...training.config import TrainConfig


def _best_amp_dtype() -> str:
    """BF16 where the GPU has it. Older ones, like the T4, only emulate it slowly."""
    cuda = torch.cuda.is_available()
    return "bfloat16" if cuda and torch.cuda.is_bf16_supported(including_emulation=False) else "float16"


@dataclass(kw_only=True)
class LibreYOLO26Config(TrainConfig):
    """Detection."""

    epochs: int = 100
    batch: int = 16
    # Muon for the hidden weights and AdamW for the rest. "adamw" uses only AdamW.
    optimizer: str = "muadamw"
    lr0: float = 4e-4
    backbone_lr_mult: float = 0.15
    neck_lr_mult: float = 0.5
    weight_decay: float = 0.05
    clip_max_norm: float = 10.0
    scheduler: str = "cos"
    warmup_epochs: int = 3
    min_lr_ratio: float = 0.05
    drop_path: float = 0.05
    ema_decay: float = 0.9995
    # Steps until the average of the weights settles. None follows the length of the training.
    ema_tau: int | None = None
    sync_bn: bool = True

    mosaic_prob: float = 0.8
    mosaic_scale: tuple[float, float] = (0.5, 1.5)
    mixup_prob: float = 0.0
    degrees: float = 0.0
    shear: float = 0.0
    no_aug_epochs: int = 15
    max_labels: int = 300

    eval_interval: int = 1
    # The final epochs without mosaic help most, so by default no run stops before them
    patience: int = 0
    workers: int = 8
    name: str = "libreyolo26_exp"

    @classmethod
    def from_kwargs(cls, /, **kwargs):
        kwargs.setdefault("amp_dtype", _best_amp_dtype())
        return super().from_kwargs(**kwargs)


@dataclass(kw_only=True)
class LibreYOLO26SegmentConfig(LibreYOLO26Config):
    """Instance segmentation."""

    copy_paste: float = 0.3
    copy_paste_mode: str = "flip"
    name: str = "libreyolo26_seg_exp"


@dataclass(kw_only=True)
class LibreYOLO26PoseConfig(LibreYOLO26Config):
    """Pose. The keypoints are read from ``kpt_shape`` in the dataset file."""

    num_classes: int = 1
    num_keypoints: int = 17
    keypoint_dim: int = 3
    oks_sigmas: list[float] | None = None
    mosaic_prob: float = 0.0
    affine_prob: float = 0.75
    pose_scale: tuple[float, float] = (0.5, 1.5)
    affine_interpolation: str = "linear"
    brightness_contrast_prob: float = 0.0
    pin_memory: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = True
    decode_scale: int = 1
    name: str = "libreyolo26_pose_exp"


@dataclass(kw_only=True)
class LibreYOLO26OBBConfig(LibreYOLO26Config):
    """Oriented boxes. Each image is turned, scaled and moved as a whole."""

    imgsz: int = 1024
    mosaic_prob: float = 0.0
    degrees: float = 180.0
    flipud: float = 0.5
    max_labels: int = 1000
    max_det: int = 1500
    name: str = "libreyolo26_obb_exp"


@dataclass(kw_only=True)
class LibreYOLO26ClassifyConfig(LibreYOLO26Config):
    """Classification."""

    num_classes: int = 1000
    imgsz: int = 224
    epochs: int = 50
    batch: int = 64
    lr0: float = 5e-4
    backbone_lr_mult: float = 0.2
    min_lr_ratio: float = 0.01
    warmup_epochs: int = 2
    no_aug_epochs: int = 5
    name: str = "libreyolo26_cls_exp"


CONFIGS = {
    "detect": LibreYOLO26Config,
    "segment": LibreYOLO26SegmentConfig,
    "pose": LibreYOLO26PoseConfig,
    "obb": LibreYOLO26OBBConfig,
    "classify": LibreYOLO26ClassifyConfig,
}
