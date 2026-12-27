"""LibreYOLO26 postprocessing for detect, segment, pose and obb.

From LibreYOLO26 (https://github.com/LibreYOLO/libreyolo26, Apache-2.0).

Masks, poses and oriented boxes also come with a predicted quality. The final score is
``class_score ** (1 - w) * quality ** w``, and both this and the class score must pass
the confidence threshold.
"""

from __future__ import annotations

import numpy as np

from ..preprocess.libreyolo26 import letterbox_shape
from ..utils.lazy import lazy_module
from .common import _input_size_hw

torch = lazy_module("torch")

QUALITY_WEIGHT = {
    "segment": {"n": 0.65, "s": 0.65, "m": 0.75, "l": 0.65, "xl": 0.65},
    "pose": {"n": 0.8, "s": 0.85, "m": 0.85, "l": 0.85, "xl": 0.85},
    "obb": dict.fromkeys(("n", "s", "m", "l", "xl"), 0.8),
}
# NMS overlap of val(), the one behind the published scores
VAL_IOU = {"detect": 0.7, "segment": 0.7, "pose": 0.7, "obb": 0.45, "classify": 0.7}
MAX_CANDIDATES = 10_000
MAX_OBB_CANDIDATES = 5_000
MASK_CHUNK = 64


def postprocess(
    output,
    *,
    task: str = "detect",
    size: str = "m",
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    input_size=640,
    original_size: tuple[int, int] | None = None,
    max_det: int = 300,
    decode_keypoints=None,
) -> dict:
    """Turn the outputs of one image into final detections.

    ``decode_keypoints(poses, boxes, centers)`` is needed for pose outputs of the
    PyTorch model. Exported models already hold the keypoints.
    """
    boxes, scores, *extra = (o[0].float() for o in output)
    if task == "obb":
        return _postprocess_obb(boxes, scores, extra[0], size, conf_thres, iou_thres, input_size, original_size, max_det)

    ratio, left, top, limits = _undo(input_size, original_size)
    final = _clip((boxes - boxes.new_tensor([left, top, left, top])) / ratio, limits)
    # Boxes in the padding go first, so they never take the place of a real object
    inside = (final[:, 2:] > final[:, :2]).all(dim=1) & torch.isfinite(final).all(dim=1)
    cells, classes = ((scores > conf_thres) & inside[:, None]).nonzero(as_tuple=True)
    found = scores[cells, classes]
    if len(found) > MAX_CANDIDATES:
        found, best = found.topk(MAX_CANDIDATES)
        cells, classes = cells[best], classes[best]
    keep = _nms(boxes[cells], found, classes, iou_thres)[:max_det]
    cells, classes, found = cells[keep], classes[keep], found[keep]

    if task in QUALITY_WEIGHT:
        found = fuse_quality(found, extra[-2 if len(extra) == 4 else -1][cells, 0], task, size)
        order = found.argsort(descending=True)
        order = order[found[order] > conf_thres]
        cells, classes, found = cells[order], classes[order], found[order]
    final = final[cells]
    result = {"boxes": final, "scores": found, "classes": classes}
    if task == "segment":
        result["masks"] = _masks(extra[0][cells], extra[1], final, input_size, ratio, left, top, limits)
    elif task == "pose":
        if decode_keypoints is None:
            points = extra[0][cells].clone()
        else:
            poses, visible, _, centers = extra
            points = torch.cat(
                (decode_keypoints(poses[cells], boxes[cells], centers[cells]), visible[cells, :, None]), dim=-1
            )
        points[..., 0] = ((points[..., 0] - left) / ratio).clamp(0, limits[0])
        points[..., 1] = ((points[..., 1] - top) / ratio).clamp(0, limits[1])
        result["keypoints"] = points

    return {name: value.cpu() for name, value in result.items()} | {"num_detections": len(final)}


def fuse_quality(scores, quality, task: str, size: str):
    weight = QUALITY_WEIGHT[task][size]
    return scores.clamp(1e-7, 1.0) ** (1.0 - weight) * quality.clamp(1e-7, 1.0) ** weight


def _nms(boxes, scores, classes, iou_thres: float):
    from torchvision.ops import batched_nms

    if not len(boxes):
        return classes
    # batched_nms separates classes by shifting boxes, which needs coordinates of 0 or more
    return batched_nms(boxes - boxes.min().clamp(max=0), scores, classes, iou_thres)


def _undo(input_size, original_size):
    """Scale, padding and the (width, height) limits of the original image."""
    input_h, input_w = _input_size_hw(input_size)
    if original_size is None:
        return 1.0, 0, 0, (input_w, input_h)
    width, height = original_size
    ratio, _, _, left, top = letterbox_shape(height, width, input_h, input_w)
    return ratio, left, top, (width, height)


def _clip(boxes, limits):
    return torch.stack(
        [boxes[:, i].clamp(0, limits[i % 2]) for i in range(4)], dim=1
    )


def _masks(coefficients, protos, boxes, input_size, ratio, left, top, limits):
    """Masks [K, H, W] in the original image, cut at their boxes."""
    width, height = limits
    input_h, input_w = _input_size_hw(input_size)
    x = torch.arange(width, device=protos.device) + 0.5
    y = torch.arange(height, device=protos.device) + 0.5
    grid_y, grid_x = torch.meshgrid(
        2 * (y * ratio + top) / input_h - 1, 2 * (x * ratio + left) / input_w - 1, indexing="ij"
    )
    grid = torch.stack((grid_x, grid_y), dim=-1)[None]
    masks = [torch.zeros((0, height, width), dtype=torch.bool)]
    for c, b in zip(coefficients.split(MASK_CHUNK), boxes.split(MASK_CHUNK)):
        logits = torch.einsum("km,mhw->khw", c, protos)[None]
        logits = torch.nn.functional.grid_sample(logits, grid, align_corners=False)[0]
        x1, y1, x2, y2 = b[:, :, None, None].unbind(1)
        inside = (x >= x1) & (x <= x2) & (y[:, None] >= y1) & (y[:, None] <= y2)
        masks.append(((logits > 0) & inside).cpu())
    return torch.cat(masks).to(boxes.device)


def _postprocess_obb(boxes, scores, quality, size, conf_thres, iou_thres, input_size, original_size, max_det):
    from .obb_ops import canonicalize_xywhr_tensor, xywhr_to_xyxy

    fused = fuse_quality(scores, quality, "obb", size)
    usable = torch.isfinite(boxes).all(dim=1) & (boxes[:, 2:4] > 1e-3).all(dim=1)
    cells, classes = ((scores > conf_thres) & (fused > conf_thres) & usable[:, None]).nonzero(as_tuple=True)
    found = fused[cells, classes]
    if len(found) > MAX_OBB_CANDIDATES:
        found, best = found.topk(MAX_OBB_CANDIDATES)
        cells, classes = cells[best], classes[best]
    keep = _rotated_nms(boxes[cells], found, classes, iou_thres, max_det)
    found, classes, obb = found[keep], classes[keep], boxes[cells[keep]].clone()

    ratio, left, top, limits = _undo(input_size, original_size)
    obb[:, :2] -= obb.new_tensor([left, top])
    obb[:, :4] /= ratio
    obb = canonicalize_xywhr_tensor(obb)
    return {
        "boxes": _clip(xywhr_to_xyxy(obb), limits).cpu(),
        "scores": found.cpu(),
        "classes": classes.cpu(),
        "obb": torch.cat((obb, found[:, None], classes[:, None].float()), dim=1).cpu(),
        "num_detections": len(obb),
    }


def _rotated_nms(boxes, scores, classes, iou_thres: float, max_det: int | None = None):
    """NMS with the exact overlap of turned boxes, class by class. Best score first.

    Same result as ``obb_ops.rotated_nms_keep_indices``, but only pairs that can overlap
    enough are measured, which matters with thousands of candidates.
    """
    import cv2

    device = scores.device
    order = scores.argsort(descending=True)
    b = boxes[order].cpu().numpy().astype(np.float32)
    c = classes[order].cpu().numpy()
    wide = b.astype(np.float64)
    cos, sin = np.abs(np.cos(b[:, 4])), np.abs(np.sin(b[:, 4]))
    half = np.stack([b[:, 2] * cos + b[:, 3] * sin, b[:, 2] * sin + b[:, 3] * cos], axis=1) / 2
    low, high = b[:, :2] - half, b[:, :2] + half
    areas = b[:, 2] * b[:, 3]
    rects = [((float(x), float(y)), (float(w), float(h)), float(np.degrees(a))) for x, y, w, h, a in b]

    alive = np.ones(len(b), dtype=bool)
    keep = []
    for i in range(len(b)):
        if len(keep) == max_det:
            break
        if not alive[i]:
            continue
        keep.append(i)
        rest = slice(i + 1, None)
        touching = alive[rest] & (c[rest] == c[i]) & (low[rest] < high[i]).all(1) & (high[rest] > low[i]).all(1)
        others = np.flatnonzero(touching) + i + 1
        if len(others) > 16:  # below that, the check costs more than it saves
            most = np.minimum(_most_shared(wide[i], wide[others]), _most_shared(wide[others], wide[i]))
            others = others[most > 0.999 * iou_thres / (1 + iou_thres) * (areas[i] + areas[others])]
        for j in others:
            kind, points = cv2.rotatedRectangleIntersection(rects[i], rects[j])
            if kind == cv2.INTERSECT_NONE or points is None or len(points) < 3:
                continue
            shared = cv2.contourArea(cv2.convexHull(points))
            if shared > iou_thres * (areas[i] + areas[j] - shared):
                alive[j] = False
    return order[torch.as_tensor(keep, dtype=torch.long, device=device)]


def _most_shared(a, b):
    """At most this much area is shared: ``a`` with the outline of ``b`` seen along the sides of ``a``."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    cos, sin = np.cos(a[:, 4]), np.sin(a[:, 4])
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    turn_cos, turn_sin = np.abs(np.cos(b[:, 4] - a[:, 4])), np.abs(np.sin(b[:, 4] - a[:, 4]))
    shared = 1.0
    for middle, side, reach in (
        (dx * cos + dy * sin, a[:, 2], b[:, 2] * turn_cos + b[:, 3] * turn_sin),
        (dy * cos - dx * sin, a[:, 3], b[:, 2] * turn_sin + b[:, 3] * turn_cos),
    ):
        low, high = np.maximum(-side, 2 * middle - reach), np.minimum(side, 2 * middle + reach)
        shared = shared * (high - low).clip(0) / 2
    return shared
