"""LibreYOLO26 input preprocessing: centered letterbox on gray, RGB in [0, 1].

Lives outside ``models/`` so the ONNX backend can import it without torch.
"""

from __future__ import annotations

import math

import numpy as np

from ..utils.image_loader import ImageInput, ImageLoader
from . import as_batched_input

FILL = 114


def letterbox_shape(
    height: int, width: int, input_h: int, input_w: int
) -> tuple[float, int, int, int, int]:
    """Scale, new height and width, and the padding on the left and on top."""
    ratio = min(input_h / height, input_w / width)
    new_h, new_w = max(1, round(height * ratio)), max(1, round(width * ratio))
    return ratio, new_h, new_w, (input_w - new_w) // 2, (input_h - new_h) // 2


def rectangle(height: int, width: int, side: int, stride: int = 32) -> tuple[int, int]:
    """The smallest input for an image whose longer side becomes ``side``."""
    ratio = side / max(height, width)
    return tuple(min(side, max(1, math.ceil(round(v * ratio, 3) / stride)) * stride) for v in (height, width))


def letterbox(image: np.ndarray, input_size) -> np.ndarray:
    import cv2

    from ..postprocess.common import _input_size_hw

    input_h, input_w = _input_size_hw(input_size)
    height, width = image.shape[:2]
    _, new_h, new_w, left, top = letterbox_shape(height, width, input_h, input_w)
    if (new_h, new_w) != (height, width):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_h, input_w, 3), FILL, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = image
    return canvas


def preprocess_numpy(img_rgb_hwc: np.ndarray, input_size=640) -> tuple[np.ndarray, float]:
    canvas = letterbox(img_rgb_hwc, input_size)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255.0, 1.0


def preprocess_image(image: ImageInput, input_size=640, color_format: str = "auto"):
    img = ImageLoader.load(image, color_format=color_format)
    chw, ratio = preprocess_numpy(np.array(img), input_size)
    return as_batched_input(chw), img.copy(), img.size, ratio
