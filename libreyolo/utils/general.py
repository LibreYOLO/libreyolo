"""Shared general utility functions."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union
from urllib.parse import urlparse

from .lazy import lazy_module


from ..postprocess.common import postprocess_detections  # noqa: F401  (moved; re-exported for backward compatibility)


# torch is resolved on first use so this module stays importable in a
# torch-free ONNX deployment (discussions/711).
torch = lazy_module("torch")

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================


def increment_path(
    path: Union[str, Path], exist_ok: bool = False, sep: str = "", mkdir: bool = False
) -> Path:
    """Return ``path``, or a numbered sibling of it when ``path`` is taken.

    A free ``path`` (or any ``path`` when ``exist_ok`` is set) is returned
    unchanged. Otherwise ``sep`` plus a counter is added to the name, counting
    up from 2 until a name is found that is not on disk yet. An existing file
    keeps its extension (``result.json`` -> ``result2.json``); a directory gets
    the counter at the end of its name (``exp`` -> ``exp2``).

    Args:
        path: Desired file or directory path.
        exist_ok: Accept ``path`` even if it already exists.
        sep: Text placed between the name and the counter.
        mkdir: Create the returned path as a directory (with parents).

    Returns:
        The path to use.
    """
    target = Path(path)
    if exist_ok:
        if mkdir:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def claim(candidate: Path) -> bool:
        """True when ``candidate`` is free; with ``mkdir`` it is reserved too."""
        if not mkdir:
            # A broken symlink still occupies the name, so it is not free.
            return not candidate.exists() and not candidate.is_symlink()
        # Creating the directory is the check: two callers racing for the same
        # name cannot both succeed, so each run gets its own directory.
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            return False
        return True

    if claim(target):
        return target
    if target.is_file() or (target.is_symlink() and not target.is_dir()):
        base, extension = target.stem, target.suffix
    else:
        base, extension = target.name, ""
    for counter in itertools.count(2):
        candidate = target.with_name(f"{base}{sep}{counter}{extension}")
        if claim(candidate):
            return candidate
    raise AssertionError("unreachable")  # pragma: no cover


# COCO class names (80 classes)
COCO_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


# =============================================================================
# Box Utilities
# =============================================================================


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """
    Convert boxes from center format (cx, cy, w, h) to corner format (x1, y1, x2, y2).

    Args:
        boxes: Boxes in cxcywh format (..., 4)

    Returns:
        Boxes in xyxy format (..., 4)
    """
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


# =============================================================================
# Path Utilities
# =============================================================================

_save_dir_cache: Dict[str, Path] = {}


def get_safe_stem(path: Union[str, Path]) -> str:
    path_str = str(path)
    if path_str.startswith(("http://", "https://", "s3://", "gs://")):
        parsed = urlparse(path_str)
        filename = Path(parsed.path).name
        return Path(filename).stem if filename else "inference"
    return Path(path_str).stem


def resolve_save_path(
    output_path: Union[str, Path, None],
    image_path: Union[str, Path, None],
    prefix: str = "",
    ext: str = "jpg",
    default_dir: str = "runs/detect",
    exist_ok: bool = False,
) -> Path:
    """
    Generate a save path handling both directory and file output paths.

    Uses an auto-incrementing directory scheme: runs/detect/predict,
    runs/detect/predict2, etc. The original filename is preserved.
    Within a single process, all images are saved to the same directory.
    Duplicate filenames from different input folders will overwrite.

    Args:
        output_path: User-provided output path (file or directory) or None
        image_path: Source image path for deriving filename
        prefix: Optional prefix for the filename (e.g., "tiled_")
        ext: File extension without dot (default: "jpg")
        default_dir: Default directory if output_path is None
        exist_ok: If True, reuse existing predict/ directory without incrementing

    Returns:
        Resolved Path object ready for saving
    """
    # Get filename from image path or use default
    if image_path is not None:
        stem = get_safe_stem(image_path)
    else:
        stem = "inference"

    filename = f"{prefix}{stem}.{ext}"

    if output_path is None:
        if default_dir not in _save_dir_cache:
            _save_dir_cache[default_dir] = increment_path(
                Path(default_dir) / "predict", exist_ok=exist_ok, mkdir=True
            )
        return _save_dir_cache[default_dir] / filename

    save_path = Path(output_path)

    if save_path.suffix == "":
        save_path.mkdir(parents=True, exist_ok=True)
        return save_path / filename
    else:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        return save_path


def log_saved_result(result, save_path: Union[str, Path]) -> str:
    """Attach and log the path where an inference result was saved."""
    saved_path = str(save_path)
    result.saved_path = saved_path
    logger.info("Results saved to %s", saved_path)
    return saved_path


# =============================================================================
# Image Tiling
# =============================================================================


def check_overlap_ratio(overlap_ratio: float) -> None:
    """Reject a tile overlap outside ``[0, 1)``; at 1 or more tiles never advance."""
    if not 0 <= overlap_ratio < 1:
        raise ValueError(
            f"overlap_ratio must be in [0, 1), got {overlap_ratio}. It is the "
            "fraction of each tile shared with its neighbour."
        )


def get_slice_bboxes(
    image_width: int,
    image_height: int,
    slice_size: int = 640,
    overlap_ratio: float = 0.2,
) -> List[Tuple[int, int, int, int]]:
    """
    Generate tile coordinates for slicing a large image.

    Args:
        image_width: Width of the original image.
        image_height: Height of the original image.
        slice_size: Size of each square tile (default: 640).
        overlap_ratio: Fractional overlap between tiles, in ``[0, 1)``
            (default: 0.2).

    Returns:
        List of (x1, y1, x2, y2) tuples representing tile coordinates.
    """
    check_overlap_ratio(overlap_ratio)
    slices = []
    overlap = int(slice_size * overlap_ratio)
    step = slice_size - overlap

    y = 0
    while y < image_height:
        x = 0
        while x < image_width:
            x2 = min(x + slice_size, image_width)
            y2 = min(y + slice_size, image_height)
            # Ensure full tile size when near edges by adjusting start position
            x1 = max(0, x2 - slice_size) if x2 == image_width else x
            y1 = max(0, y2 - slice_size) if y2 == image_height else y
            slices.append((x1, y1, x2, y2))
            x += step
            if x2 == image_width:
                break
        y += step
        if y2 == image_height:
            break
    return slices


# =============================================================================
# Detection Post-processing
# =============================================================================
