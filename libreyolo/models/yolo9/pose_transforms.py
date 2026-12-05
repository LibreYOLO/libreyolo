"""YOLOv9 pose training/validation transforms.

Keypoint-aware preprocessing for the YOLO-format pose pipeline, with the
YOLO9 image contract: center (or checkpoint-stamped) letterbox with the 114
fill and RGB float32 in ``[0, 1]`` — matching :class:`YOLO9TrainTransform`,
:class:`YOLO9ValPreprocessor` and the postprocess unletterbox geometry.

Both transforms take a raw BGR image plus normalized labels and return:

- ``image``: ``(3, H, W)`` float32 RGB in ``[0, 1]``
- ``target``: ``(max_labels, 5 + 3K)`` float32 — rows are
  ``[cls, cx, cy, w, h, kx1, ky1, v1, ...]`` in letterboxed pixel coordinates.

The keypoint-aware helpers (affine, brightness/contrast, target assembly)
live in :mod:`libreyolo.data.augment.pose`; this module carries only the
YOLO9 specifics (letterbox placement and finalization flags).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import cv2
import numpy as np

from ...data.augment.color import augment_hsv
from ...data.augment.pose import (
    AFFINE_INTERPOLATIONS as _AFFINE_INTERPOLATIONS,
)
from ...data.augment.pose import (
    build_target as _build_target,
)
from ...data.augment.pose import (
    finalize_image as _finalize_image,
)
from ...data.augment.pose import (
    random_affine_pose as _random_affine_pose,
)
from ...preprocess.letterbox import apply_letterbox_hwc

# YOLO9 trains without mosaic on the pose path: the affine warp is the only
# geometric augmentation, and its border fill matches the letterbox fill.
_AFFINE_BORDER_VALUE = 114


class YOLO9PoseTrainTransform:
    """Train-time pose transform: HSV jitter + keypoint-aware hflip + affine."""

    def __init__(
        self,
        num_keypoints: int,
        flip_idx: Sequence[int] | None = None,
        max_labels: int = 300,
        flip_prob: float = 0.5,
        hsv_prob: float = 1.0,
        brightness_contrast_prob: float = 0.0,
        affine_prob: float = 0.5,
        degrees: float = 5.0,
        translate: float = 0.1,
        scale: tuple[float, float] = (0.75, 1.5),
        affine_interpolation: str = "linear",
        letterbox_pad: str | None = None,
    ):
        self.num_keypoints = num_keypoints
        self.max_labels = max_labels
        self.hsv_prob = hsv_prob
        self.brightness_contrast_prob = brightness_contrast_prob
        self.affine_prob = affine_prob
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.affine_interpolation = _AFFINE_INTERPOLATIONS.get(
            affine_interpolation, cv2.INTER_LINEAR
        )
        self.letterbox_pad = letterbox_pad
        # A horizontal flip needs the left/right keypoint permutation; without
        # a valid flip_idx, flipping would corrupt keypoint identities.
        if flip_idx is not None and len(flip_idx) == num_keypoints:
            self.flip_idx = np.asarray(flip_idx, dtype=np.int64)
            self.flip_prob = flip_prob
        else:
            self.flip_idx = None
            self.flip_prob = 0.0

    def __call__(self, img, bboxes_norm, cls, kpts_norm, input_dim):
        h, w = img.shape[:2]

        # Normalized -> original-image pixels.
        bboxes = bboxes_norm.astype(np.float32).reshape(-1, 4)
        bboxes[:, [0, 2]] *= w
        bboxes[:, [1, 3]] *= h
        kpts = kpts_norm.astype(np.float32).reshape(-1, self.num_keypoints, 3)
        kpts[..., 0] *= w
        kpts[..., 1] *= h
        cls = cls.astype(np.float32).reshape(-1)

        if self.hsv_prob > 0 and random.random() < self.hsv_prob:
            augment_hsv(img)
        if (
            self.brightness_contrast_prob > 0
            and random.random() < self.brightness_contrast_prob
        ):
            from ...data.augment.pose import brightness_contrast

            brightness_contrast(img)

        if self.flip_idx is not None and random.random() < self.flip_prob:
            img = img[:, ::-1]
            if len(bboxes):
                bboxes[:, 0] = w - bboxes[:, 0]
                kpts[..., 0] = w - kpts[..., 0]
                kpts = kpts[:, self.flip_idx, :]

        if self.affine_prob > 0 and random.random() < self.affine_prob:
            img, bboxes, kpts = _random_affine_pose(
                img,
                bboxes,
                kpts,
                degrees=self.degrees,
                translate=self.translate,
                scale_range=self.scale,
                interpolation=self.affine_interpolation,
                border_value=_AFFINE_BORDER_VALUE,
            )

        img, r, pad_x, pad_y = apply_letterbox_hwc(
            np.ascontiguousarray(img),
            int(input_dim[0]),
            int(input_dim[1]),
            pad=self.letterbox_pad,
        )
        _apply_letterbox_to_targets(bboxes, kpts, r, pad_x, pad_y)

        target = _build_target(cls, bboxes, kpts, self.num_keypoints, self.max_labels)
        img = _finalize_image(np.ascontiguousarray(img), to_rgb=True, imagenet_norm=False)
        return img, target


class YOLO9PoseValTransform:
    """Validation pose transform: letterbox only, no augmentation."""

    def __init__(
        self,
        num_keypoints: int,
        max_labels: int = 300,
        letterbox_pad: str | None = None,
    ):
        self.num_keypoints = num_keypoints
        self.max_labels = max_labels
        self.letterbox_pad = letterbox_pad

    def __call__(self, img, bboxes_norm, cls, kpts_norm, input_dim):
        h, w = img.shape[:2]
        bboxes = bboxes_norm.astype(np.float32).reshape(-1, 4)
        bboxes[:, [0, 2]] *= w
        bboxes[:, [1, 3]] *= h
        kpts = kpts_norm.astype(np.float32).reshape(-1, self.num_keypoints, 3)
        kpts[..., 0] *= w
        kpts[..., 1] *= h
        cls = cls.astype(np.float32).reshape(-1)

        img, r, pad_x, pad_y = apply_letterbox_hwc(
            np.ascontiguousarray(img),
            int(input_dim[0]),
            int(input_dim[1]),
            pad=self.letterbox_pad,
        )
        _apply_letterbox_to_targets(bboxes, kpts, r, pad_x, pad_y)

        target = _build_target(cls, bboxes, kpts, self.num_keypoints, self.max_labels)
        img = _finalize_image(np.ascontiguousarray(img), to_rgb=True, imagenet_norm=False)
        return img, target


def _apply_letterbox_to_targets(
    bboxes: np.ndarray, kpts: np.ndarray, ratio: float, pad_x: int, pad_y: int
):
    """Transform cxcywh boxes and xy keypoints into letterboxed pixel space."""
    if len(bboxes) == 0:
        return
    bboxes *= ratio
    bboxes[:, 0] += pad_x
    bboxes[:, 1] += pad_y
    kpts[..., :2] *= ratio
    kpts[..., 0] += pad_x
    kpts[..., 1] += pad_y
