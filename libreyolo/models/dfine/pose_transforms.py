"""D-FINE pose (keypoint) training transforms.

Port of the D-FINE-seg keypoint augmentation recipe
(https://github.com/ArgoHA/D-FINE-seg, Apache-2.0, commit 87169a0,
``dfine_seg/dl/dataset.py`` ``CustomDataset._init_augs`` / ``_load_mosaic`` /
``kpts_to_canvas`` and ``dfine_seg/dl/utils.py`` ``KptHorizontalFlip``),
rewritten on NumPy and OpenCV instead of Albumentations.
Copyright (c) 2026 The D-FINE-seg Authors. All Rights Reserved.

Two sample paths, both ending on the stretched training canvas, RGB, ``/255``
only (HGNetv2 was pretrained without ImageNet normalization, and inference
preprocesses the same way):

* per-sample (:class:`DFINEPoseTrainTransform`): the upstream default
  ``train.augs`` ops in upstream order, i.e. rare photometric ops
  (brightness/contrast, gamma, blur, Gaussian noise, grayscale), a horizontal
  flip that mirrors ``x`` to ``W - x`` and swaps left/right slots through
  ``flip_idx``, a rare small rotation, then a direct resize.
* mosaic (:class:`DFINEPoseMosaicDataset`): four stretched tiles around a
  random center of a 2x canvas, then a view of the training canvas size
  (scale, translation, rotation), as upstream ``task=kpts`` does with
  probability 0.5 until the no-aug tail. The view is built from LibreYOLO's
  shared keypoint affine (:func:`random_affine_pose`), not from upstream's
  ``get_transform_matrix`` / ``box_candidates``, which follow YOLOv5's
  ``random_perspective``: it has no shear (upstream 2 degrees) and keeps an
  instance while at least ``MOSAIC_MIN_VISIBLE`` of its box stays in view.

Keypoints keep the dataset convention ``(x, y, v)`` with ``v > 0`` labeled.
A point that leaves the canvas loses its label (``v = 0``, ``xy = 0``).
Instances without labeled points are kept: they still supervise their box and
teach the presence head that their points are absent (upstream keeps them
too; the shared ``data.augment.pose.build_target`` drops them).

Upstream ops that are off in its default config (coarse dropout, 90-degree
rotation, vertical flip, HSV jitter, multi-scale) are not reproduced.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from torch.utils.data import Dataset

from ...data.augment.mosaic import get_mosaic_coordinate
from ...data.augment.pose import (
    brightness_contrast,
    finalize_image,
    random_affine_pose,
)

PAD_VALUE = 114
MAX_LABELS = 120

# Upstream ``train.augs`` defaults (dfine_seg/config/default.yaml).
BRIGHTNESS_CONTRAST_P = 0.02
GAMMA_P = 0.02
GAMMA_RANGE = (0.8, 1.2)
BLUR_P = 0.01
BLUR_KERNELS = (3, 5, 7)
NOISE_P = 0.01
NOISE_STD_RANGE = (0.1, 0.2)  # fraction of 255
TO_GRAY_P = 0.01
ROTATION_DEGREES = 10.0
ROTATION_P = 0.05

# Upstream ``train.mosaic_augs`` defaults for task=kpts.
MOSAIC_PROB = 0.5
MOSAIC_SCALE = (0.5, 1.5)
MOSAIC_TRANSLATE = 0.2
MOSAIC_DEGREES = 0.0
# A mosaic instance is kept while this fraction of its box area stays in the
# view and both sides keep more than MOSAIC_MIN_SIDE pixels.
MOSAIC_MIN_VISIBLE = 0.1
MOSAIC_MIN_SIDE = 2.0


def _as_hw(input_dim) -> Tuple[int, int]:
    if isinstance(input_dim, int):
        return int(input_dim), int(input_dim)
    if len(input_dim) != 2:
        raise ValueError(f"input_dim must be int or (h, w), got {input_dim!r}")
    return int(input_dim[0]), int(input_dim[1])


def _np_rng() -> np.random.Generator:
    # Seeded from ``random`` so every dataloader worker draws its own noise:
    # PyTorch reseeds ``random`` per worker but not NumPy's global state.
    return np.random.default_rng(random.getrandbits(32))


def kpts_to_canvas(kpts: np.ndarray, h: int, w: int) -> np.ndarray:
    """Unlabel points outside an ``(h, w)`` canvas and zero unlabeled xy (pixels)."""
    kpts = kpts.copy()
    x, y = kpts[..., 0], kpts[..., 1]
    kpts[(x < 0) | (x > w) | (y < 0) | (y > h), 2] = 0
    kpts[kpts[..., 2] <= 0, :2] = 0
    return kpts


def flip_horizontal(
    img: np.ndarray, bboxes: np.ndarray, kpts: np.ndarray, flip_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror image, ``cxcywh`` boxes and keypoints (``x`` becomes ``W - x``), swap slots."""
    w = img.shape[1]
    img = np.ascontiguousarray(img[:, ::-1])
    bboxes = bboxes.copy()
    kpts = kpts.copy()
    if len(bboxes):
        bboxes[:, 0] = w - bboxes[:, 0]
        kpts[..., 0] = w - kpts[..., 0]
        kpts = kpts[:, flip_idx, :]
    return img, bboxes, kpts


def _random_gamma(img: np.ndarray) -> np.ndarray:
    gamma = random.uniform(*GAMMA_RANGE)
    table = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255)
    return cv2.LUT(img, table.astype(np.uint8))


def _blur(img: np.ndarray) -> np.ndarray:
    k = random.choice(BLUR_KERNELS)
    return cv2.blur(img, (k, k))


def _gauss_noise(img: np.ndarray) -> np.ndarray:
    std = random.uniform(*NOISE_STD_RANGE) * 255.0
    noise = _np_rng().normal(0.0, std, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _to_gray(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=2))


def _clip_boxes(bboxes: np.ndarray, h: int, w: int) -> np.ndarray:
    """Clip ``cxcywh`` pixel boxes to the image."""
    if len(bboxes) == 0:
        return bboxes
    x1 = np.clip(bboxes[:, 0] - bboxes[:, 2] * 0.5, 0, w)
    y1 = np.clip(bboxes[:, 1] - bboxes[:, 3] * 0.5, 0, h)
    x2 = np.clip(bboxes[:, 0] + bboxes[:, 2] * 0.5, 0, w)
    y2 = np.clip(bboxes[:, 1] + bboxes[:, 3] * 0.5, 0, h)
    return np.stack([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1], axis=1)


def build_pose_target(
    cls: np.ndarray,
    bboxes: np.ndarray,
    kpts: np.ndarray,
    num_keypoints: int,
    max_labels: int = MAX_LABELS,
) -> np.ndarray:
    """Front-packed ``(max_labels, 5 + 3K)`` slab ``[cls, cx, cy, w, h, x1, y1, v1, ...]``.

    Keeps every box with a positive area, labeled points or not.
    """
    target = np.zeros((max_labels, 5 + 3 * num_keypoints), dtype=np.float32)
    if len(bboxes) == 0:
        return target
    keep = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)
    cls, bboxes, kpts = cls[keep], bboxes[keep], kpts[keep]
    n = min(len(bboxes), max_labels)
    if n:
        target[:n, 0] = cls[:n]
        target[:n, 1:5] = bboxes[:n]
        target[:n, 5:] = kpts[:n].reshape(n, -1)
    return target


def _denormalize(
    img: np.ndarray, bboxes_norm, cls, kpts_norm, num_keypoints: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    bboxes = np.asarray(bboxes_norm, dtype=np.float32).reshape(-1, 4).copy()
    bboxes[:, [0, 2]] *= w
    bboxes[:, [1, 3]] *= h
    kpts = np.asarray(kpts_norm, dtype=np.float32).reshape(-1, num_keypoints, 3).copy()
    kpts[..., 0] *= w
    kpts[..., 1] *= h
    kpts[kpts[..., 2] <= 0, :2] = 0
    cls = np.asarray(cls, dtype=np.float32).reshape(-1).copy()
    return bboxes, cls, kpts


class DFINEPoseTrainTransform:
    """Per-sample D-FINE pose transform (upstream ``train.augs`` defaults).

    Same call contract as the other pose transforms:
    ``(img_bgr_uint8, bboxes_norm_cxcywh, cls, kpts_norm, input_dim)`` to
    ``(img_chw_float32, (max_labels, 5 + 3K) pixel slab)``.
    """

    def __init__(
        self,
        num_keypoints: int,
        flip_idx: Optional[Sequence[int]] = None,
        flip_prob: float = 0.3,
        max_labels: int = MAX_LABELS,
    ):
        self.num_keypoints = int(num_keypoints)
        self.max_labels = int(max_labels)
        if flip_idx is not None:
            flip_idx = np.asarray(flip_idx, dtype=np.int64)
            if sorted(flip_idx.tolist()) != list(range(self.num_keypoints)):
                raise ValueError(
                    f"flip_idx must be a permutation of 0..{self.num_keypoints - 1}, "
                    f"got {flip_idx.tolist()}"
                )
        elif self.num_keypoints == 1:
            flip_idx = np.zeros(1, dtype=np.int64)
        self.flip_idx = flip_idx
        self.flip_prob = float(flip_prob) if flip_idx is not None else 0.0

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        img = np.ascontiguousarray(img)
        if random.random() < BRIGHTNESS_CONTRAST_P:
            brightness_contrast(img)
        if random.random() < GAMMA_P:
            img = _random_gamma(img)
        if random.random() < BLUR_P:
            img = _blur(img)
        if random.random() < NOISE_P:
            img = _gauss_noise(img)
        if random.random() < TO_GRAY_P:
            img = _to_gray(img)
        return img

    def finalize(
        self, img: np.ndarray, cls: np.ndarray, bboxes: np.ndarray, kpts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Canvas-sized BGR image and pixel labels to model input and slab."""
        h, w = img.shape[:2]
        kpts = kpts_to_canvas(kpts, h, w)
        target = build_pose_target(
            cls, bboxes, kpts, self.num_keypoints, self.max_labels
        )
        img = finalize_image(
            np.ascontiguousarray(img), to_rgb=True, imagenet_norm=False
        )
        return img, target

    def __call__(self, img, bboxes_norm, cls, kpts_norm, input_dim):
        dst_h, dst_w = _as_hw(input_dim)
        bboxes, cls, kpts = _denormalize(
            img, bboxes_norm, cls, kpts_norm, self.num_keypoints
        )
        keep = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)
        bboxes, cls, kpts = bboxes[keep], cls[keep], kpts[keep]

        img = self._photometric(img)
        if self.flip_prob > 0 and random.random() < self.flip_prob:
            img, bboxes, kpts = flip_horizontal(img, bboxes, kpts, self.flip_idx)
        if random.random() < ROTATION_P:
            img, bboxes, kpts = random_affine_pose(
                np.ascontiguousarray(img),
                bboxes,
                kpts,
                degrees=ROTATION_DEGREES,
                translate=0.0,
                scale_range=(1.0, 1.0),
                interpolation=cv2.INTER_LINEAR,
                border_value=PAD_VALUE,
            )

        h, w = img.shape[:2]
        bboxes = _clip_boxes(bboxes, h, w)
        img = cv2.resize(
            np.ascontiguousarray(img), (dst_w, dst_h), interpolation=cv2.INTER_LINEAR
        )
        sx, sy = dst_w / float(w), dst_h / float(h)
        if len(bboxes):
            bboxes[:, [0, 2]] *= sx
            bboxes[:, [1, 3]] *= sy
            kpts[..., 0] *= sx
            kpts[..., 1] *= sy
        return self.finalize(img, cls, bboxes, kpts)


class DFINEPoseValTransform:
    """Validation transform: direct resize, RGB, ``/255`` (the predict contract)."""

    def __init__(self, num_keypoints: int, max_labels: int = MAX_LABELS):
        self.num_keypoints = int(num_keypoints)
        self.max_labels = int(max_labels)

    def __call__(self, img, bboxes_norm, cls, kpts_norm, input_dim):
        dst_h, dst_w = _as_hw(input_dim)
        h, w = img.shape[:2]
        bboxes, cls, kpts = _denormalize(
            img, bboxes_norm, cls, kpts_norm, self.num_keypoints
        )
        img = cv2.resize(
            np.ascontiguousarray(img), (dst_w, dst_h), interpolation=cv2.INTER_LINEAR
        )
        sx, sy = dst_w / float(w), dst_h / float(h)
        if len(bboxes):
            bboxes[:, [0, 2]] *= sx
            bboxes[:, [1, 3]] *= sy
            kpts[..., 0] *= sx
            kpts[..., 1] *= sy
        kpts = kpts_to_canvas(kpts, dst_h, dst_w)
        target = build_pose_target(
            cls, bboxes, kpts, self.num_keypoints, self.max_labels
        )
        img = finalize_image(
            np.ascontiguousarray(img), to_rgb=True, imagenet_norm=False
        )
        return img, target


class DFINEPoseMosaicDataset(Dataset):
    """Pose dataset wrapper adding the upstream keypoint mosaic.

    ``dataset`` is a :class:`~libreyolo.data.YOLOPoseDataset` built with
    ``preproc=None`` (raw image and normalized labels, user ``augmentations``
    already applied); ``transform`` is the per-sample
    :class:`DFINEPoseTrainTransform`, whose ``finalize`` also closes the mosaic
    path. :meth:`close_mosaic` (called by the trainer for the final
    ``no_aug_epochs`` epochs) leaves only the per-sample path.
    """

    def __init__(
        self,
        dataset,
        transform: DFINEPoseTrainTransform,
        mosaic_prob: float = MOSAIC_PROB,
        mosaic_scale=MOSAIC_SCALE,
        translate: float = MOSAIC_TRANSLATE,
        degrees: float = MOSAIC_DEGREES,
    ):
        self.dataset = dataset
        self.transform = transform
        self.num_keypoints = transform.num_keypoints
        self.mosaic_prob = float(mosaic_prob)
        self.mosaic_scale = mosaic_scale
        self.translate = float(translate)
        self.degrees = float(degrees)

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def input_dim(self):
        return self.dataset.input_dim

    def close_mosaic(self) -> None:
        self.mosaic_prob = 0.0

    def _raw(self, index: int):
        img, (bboxes_norm, cls, kpts_norm), _, _ = self.dataset[index]
        return img, bboxes_norm, cls, kpts_norm

    def __getitem__(self, index: int):
        if self.mosaic_prob > 0 and random.random() < self.mosaic_prob:
            img, target = self._load_mosaic(index)
            return img, target, _as_hw(self.input_dim), index
        img, bboxes_norm, cls, kpts_norm = self._raw(index)
        info = img.shape[:2]
        img, target = self.transform(img, bboxes_norm, cls, kpts_norm, self.input_dim)
        return img, target, info, index

    def _load_mosaic(self, index: int):
        th, tw = _as_hw(self.input_dim)
        k = self.num_keypoints
        yc = int(random.uniform(th * 0.6, th * 1.4))
        xc = int(random.uniform(tw * 0.6, tw * 1.4))
        indices = [index] + [random.randint(0, len(self) - 1) for _ in range(3)]
        canvas = np.full((th * 2, tw * 2, 3), PAD_VALUE, dtype=np.uint8)
        all_cls, all_boxes, all_kpts = [], [], []
        for i, idx in enumerate(indices):
            img, bboxes_norm, cls, kpts_norm = self._raw(idx)
            h0, w0 = img.shape[:2]
            bboxes, cls, kpts = _denormalize(img, bboxes_norm, cls, kpts_norm, k)
            sx, sy = tw / w0, th / h0
            img = cv2.resize(
                img, (int(w0 * sx), int(h0 * sy)), interpolation=cv2.INTER_LINEAR
            )
            h, w = img.shape[:2]
            (lx1, ly1, lx2, ly2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                None, i, xc, yc, w, h, th, tw
            )
            canvas[ly1:ly2, lx1:lx2] = img[s_y1:s_y2, s_x1:s_x2]
            padw, padh = lx1 - s_x1, ly1 - s_y1
            xyxy = np.stack(
                [
                    (bboxes[:, 0] - bboxes[:, 2] * 0.5) * sx + padw,
                    (bboxes[:, 1] - bboxes[:, 3] * 0.5) * sy + padh,
                    (bboxes[:, 0] + bboxes[:, 2] * 0.5) * sx + padw,
                    (bboxes[:, 1] + bboxes[:, 3] * 0.5) * sy + padh,
                ],
                axis=1,
            ).reshape(-1, 4)
            kpts[..., 0] = kpts[..., 0] * sx + padw
            kpts[..., 1] = kpts[..., 1] * sy + padh
            all_cls.append(cls)
            all_boxes.append(xyxy)
            all_kpts.append(kpts)

        cls = np.concatenate(all_cls, 0)
        boxes = np.concatenate(all_boxes, 0).astype(np.float32)
        kpts = np.concatenate(all_kpts, 0).astype(np.float32).reshape(-1, k, 3)
        cw, ch = 2 * tw, 2 * th
        # Points of a tile's cropped-off part lie off the canvas; the affine
        # view can show border there, so they must not stay labeled.
        x, y = kpts[..., 0], kpts[..., 1]
        kpts[(x < 0) | (x > cw) | (y < 0) | (y > ch), 2] = 0
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, cw)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ch)

        return self.transform.finalize(*self._mosaic_view(canvas, cls, boxes, kpts))

    def _mosaic_view(self, canvas, cls, boxes, kpts):
        """Training-canvas view of the 2x mosaic ``canvas`` (``boxes`` xyxy px).

        The shared keypoint affine scales and rotates the canvas about its
        center and shifts it (half the view's ``translate``, since the canvas
        is twice the view); the view is then the central window, so the mosaic
        center lands near the middle of the view.
        """
        th, tw = _as_hw(self.input_dim)
        scale = self.mosaic_scale
        if isinstance(scale, (int, float)):
            scale = (1.0 - scale, 1.0 + scale)
        cxcywh = np.concatenate(
            [(boxes[:, :2] + boxes[:, 2:]) * 0.5, boxes[:, 2:] - boxes[:, :2]], axis=1
        ).astype(np.float32)
        warped, cxcywh, kpts = random_affine_pose(
            canvas,
            cxcywh,
            kpts,
            degrees=self.degrees,
            translate=self.translate * 0.5,
            scale_range=(float(scale[0]), float(scale[1])),
            interpolation=cv2.INTER_LINEAR,
            border_value=PAD_VALUE,
        )
        x0, y0 = tw // 2, th // 2
        img = np.ascontiguousarray(warped[y0 : y0 + th, x0 : x0 + tw])
        if len(cxcywh) == 0:
            return img, cls, np.zeros((0, 4), dtype=np.float32), kpts
        offset = np.array([x0, y0], dtype=np.float32)
        lo = cxcywh[:, :2] - cxcywh[:, 2:] * 0.5 - offset
        hi = cxcywh[:, :2] + cxcywh[:, 2:] * 0.5 - offset
        full_area = (hi - lo).prod(1)
        limit = np.array([tw, th], dtype=np.float32)
        lo, hi = lo.clip(0, limit), hi.clip(0, limit)
        wh = hi - lo
        keep = (wh.min(1) > MOSAIC_MIN_SIDE) & (
            wh.prod(1) >= MOSAIC_MIN_VISIBLE * full_area
        )
        kpts = kpts.copy()
        kpts[..., :2] -= offset
        bboxes = np.concatenate([(lo + hi) * 0.5, wh], axis=1).astype(np.float32)
        return img, cls[keep], bboxes[keep], kpts[keep].astype(np.float32)


__all__ = [
    "DFINEPoseMosaicDataset",
    "DFINEPoseTrainTransform",
    "DFINEPoseValTransform",
    "build_pose_target",
    "flip_horizontal",
    "kpts_to_canvas",
]
