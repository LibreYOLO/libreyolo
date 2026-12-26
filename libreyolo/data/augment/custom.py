"""User-supplied pixel augmentations (``train(augmentations=[...])``).

Each entry is a callable that takes one training image and returns it changed,
for example a blur, noise or a contrast change. Entries run in order on every
training image as it is loaded, before the family's own augmentations (mosaic,
mixup, affine, HSV, flips), so they see each source image of a mosaic on its
own. Validation images are never touched.

Contract for an entry:

- It receives an RGB ``uint8`` numpy array of shape ``(H, W, 3)``, or the
  single ``(H, W)`` luma plane for a ``channels: 1`` run, and returns an array
  of the same shape. A ``float`` result is clipped to 0..255 and cast
  back to ``uint8``.
- It must not move pixels. Boxes, masks, keypoints and angles are not passed
  to it and are not updated, so a crop, flip, rotation or resize would leave
  the labels pointing at the wrong place. A result whose shape differs from
  the input is refused with an error; a same-shape geometric change (a flip)
  cannot be detected, so it is the caller's responsibility.
- Albumentations transforms work as entries: they are called as
  ``t(image=img)["image"]``. Transforms that move pixels (anything that is not
  an ``ImageOnlyTransform``) are refused up front.
- The entries are copied into each loader worker, and into each process of a
  multi-GPU run, so they must be picklable whenever those processes are
  spawned: ``workers > 0`` on macOS and Windows, and every multi-GPU
  ``device=[...]`` run. Use a module-level function or a class instance, not a
  lambda or a nested function.
- Randomness: each worker reseeds Albumentations entries from its PyTorch
  worker seed. In your own functions draw from Python's ``random`` module
  (PyTorch seeds it per worker); NumPy's global generator is not reseeded per
  worker.

``Blur`` and ``MedianBlur`` below are ready-made entries with the same
parameters as the blur pair ``A.Blur`` / ``A.MedianBlur`` commonly used for
YOLO training, implemented with OpenCV only.
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import numpy as np

__all__ = [
    "Blur",
    "MedianBlur",
    "apply_augmentations",
    "validate_augmentations",
]

BlurLimit = int | tuple[int, int]


def _odd_kernel_sizes(blur_limit: BlurLimit) -> list[int]:
    """Odd kernel sizes in ``blur_limit`` (an int means ``(3, blur_limit)``)."""
    if isinstance(blur_limit, (int, np.integer)):
        low, high = 3, int(blur_limit)
    else:
        low, high = (int(v) for v in blur_limit)
    if low < 3 or high < low:
        raise ValueError(
            f"blur_limit must be >= 3 and ordered (low, high), got {blur_limit!r}"
        )
    sizes = [k for k in range(low, high + 1) if k % 2 == 1]
    if not sizes:
        raise ValueError(f"blur_limit {blur_limit!r} contains no odd kernel size")
    return sizes


class _RandomKernelBlur:
    """Apply a blur with a random odd kernel size, with probability ``p``."""

    def __init__(self, blur_limit: BlurLimit = (3, 7), p: float = 0.5):
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p must be between 0 and 1, got {p!r}")
        self.blur_limit = blur_limit
        self.p = float(p)
        self._sizes = _odd_kernel_sizes(blur_limit)

    def _blur(self, image: np.ndarray, k: int) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if self.p <= 0.0 or random.random() >= self.p:
            return image
        return self._blur(image, random.choice(self._sizes))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(blur_limit={self.blur_limit!r}, p={self.p})"


class Blur(_RandomKernelBlur):
    """Box (mean) blur with a random odd kernel size in ``blur_limit``.

    Example::

        from libreyolo.data.augment import Blur
        model.train(data="data.yaml", augmentations=[Blur(blur_limit=(3, 7), p=0.1)])
    """

    def _blur(self, image: np.ndarray, k: int) -> np.ndarray:
        return cv2.blur(image, (k, k))


class MedianBlur(_RandomKernelBlur):
    """Median blur with a random odd kernel size in ``blur_limit``."""

    def _blur(self, image: np.ndarray, k: int) -> np.ndarray:
        return cv2.medianBlur(np.ascontiguousarray(image), k)


_ALBUMENTATIONS_MODULES = frozenset({"albumentations", "albumentationsx"})


def _is_albumentations(obj: Any) -> bool:
    """Whether ``obj`` is an Albumentations transform, subclasses included."""
    return any(
        cls.__module__.split(".")[0] in _ALBUMENTATIONS_MODULES
        for cls in type(obj).__mro__
    )


def _albumentations_spatial(obj: Any) -> str | None:
    """Name of the first Albumentations transform in ``obj`` that moves pixels."""
    children = getattr(obj, "transforms", None)
    if children is not None and not isinstance(obj, type):
        # Compose, OneOf, SomeOf, Sequential...: check every child.
        for child in children:
            found = _albumentations_spatial(child)
            if found:
                return found
        return None
    bases = {cls.__name__ for cls in type(obj).__mro__}
    if "ImageOnlyTransform" in bases:
        return None
    return type(obj).__name__


def validate_augmentations(
    augmentations: Sequence[Callable] | None,
) -> list[Callable]:
    """Check ``augmentations`` and return it as a list (empty for ``None``)."""
    if augmentations is None:
        return []
    if callable(augmentations) or isinstance(augmentations, (str, bytes)):
        raise TypeError(
            "augmentations must be a list of callables, e.g. "
            "augmentations=[Blur(p=0.1)], not a single object"
        )
    entries = list(augmentations)
    for entry in entries:
        if not callable(entry):
            raise TypeError(
                f"augmentations entries must be callables that take and return "
                f"an image; got {entry!r}"
            )
        if _is_albumentations(entry):
            spatial = _albumentations_spatial(entry)
            if spatial:
                raise ValueError(
                    f"augmentations only supports transforms that change pixel "
                    f"values; {spatial} moves pixels and would leave the labels "
                    f"in the wrong place. Use LibreYOLO's own geometric options "
                    f"(degrees, translate, mosaic_scale, shear, perspective, "
                    f"flip_prob, flipud) instead."
                )
    return entries


# Seed key of the loader worker whose entries were last reseeded.
_seeded_worker: tuple | None = None


def _reseed_in_worker(augmentations: Sequence[Callable]) -> None:
    """Give each loader worker its own Albumentations random state.

    Albumentations transforms carry a private random generator, and every
    loader worker receives a copy of it, so without this the workers would
    replay the same "random" augmentations. PyTorch gives each worker a
    distinct seed (new every epoch unless workers are persistent); it is used
    to reseed the entries once per worker. The main process (``workers=0``)
    is left alone, so a seed the user set on a transform is kept there.
    """
    global _seeded_worker
    try:
        from torch.utils.data import get_worker_info
    except ImportError:  # pragma: no cover - torch is a core dependency
        return
    info = get_worker_info()
    if info is None:
        return
    key = (os.getpid(), info.seed)
    if key == _seeded_worker:
        return
    _seeded_worker = key
    for index, entry in enumerate(augmentations):
        set_seed = getattr(entry, "set_random_seed", None)
        if callable(set_seed) and _is_albumentations(entry):
            set_seed((info.seed + index) % 2**32)


def _call(entry: Callable, image: np.ndarray) -> np.ndarray:
    if _is_albumentations(entry):
        result = entry(image=image)
    else:
        result = entry(image)
    if isinstance(result, dict):
        result = result.get("image")
    return result


def apply_augmentations(
    image: np.ndarray,
    augmentations: Sequence[Callable],
    *,
    single_channel: bool = False,
) -> np.ndarray:
    """Run ``augmentations`` on a BGR ``uint8`` image and return it in BGR.

    The entries see RGB, the order most image libraries expect. With
    ``single_channel`` (a ``channels: 1`` run, whose loader repeats the luma in
    three identical channels) they see the single ``(H, W)`` luma plane, and
    the result is repeated back into the loader's layout.
    """
    if not augmentations:
        return image
    if image.dtype != np.uint8:
        raise TypeError(
            f"augmentations only supports 8-bit images; this dataset loads "
            f"{image.dtype} images"
        )
    _reseed_in_worker(augmentations)
    restack = single_channel and image.ndim == 3 and image.shape[2] > 1
    if restack:
        channels = image.shape[2]
        image = np.ascontiguousarray(image[..., 0])
    # Only 3-channel colour images are reordered; other layouts are handed
    # to the entries as they are.
    colour = image.ndim == 3 and image.shape[2] == 3
    rgb = np.ascontiguousarray(image[..., ::-1]) if colour else image
    shape = rgb.shape
    for entry in augmentations:
        out = _call(entry, rgb)
        if not isinstance(out, np.ndarray):
            raise TypeError(
                f"augmentation {entry!r} returned {type(out).__name__}; it must "
                f"return the image as a numpy array"
            )
        if out.shape != shape:
            raise ValueError(
                f"augmentation {entry!r} changed the image shape from {shape} to "
                f"{out.shape}. augmentations only supports transforms that change "
                f"pixel values; crops, resizes and rotations would leave the "
                f"labels in the wrong place."
            )
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(out)
    if restack:
        return np.ascontiguousarray(np.repeat(rgb[..., None], channels, axis=2))
    return np.ascontiguousarray(rgb[..., ::-1]) if colour else rgb
