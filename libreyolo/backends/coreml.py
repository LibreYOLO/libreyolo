"""CoreML inference backend for LibreYOLO. macOS only.

Loads .mlpackage models produced by libreyolo.export.coreml and runs inference
via coremltools.models.MLModel. Mirrors OnnxBackend's public surface so the
rest of LibreYOLO (Results, drawing, etc.) sees the same interface.
"""

from __future__ import annotations

import ast
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..preprocess.letterbox import apply_letterbox_hwc, letterbox_geometry
from ..preprocess.rfdetr import IMAGENET_MEAN, IMAGENET_STD
from ..tasks import normalize_supported_tasks, normalize_task, resolve_task
from ..utils.general import COCO_CLASSES
from ..utils.image_loader import ImageLoader
from ..utils.serialization import warn_on_metadata_schema_version
from .base import (
    BaseBackend,
    ImageSize,
    _imgsz_hw,
    _read_metadata_imgsz,
    _read_pose_metadata,
    classify_eval_kwargs,
)

logger = logging.getLogger(__name__)

# Families exported with YOLO9's letterbox preprocessing and (B, 4 + C, N)
# output contract; mirrors libreyolo.export.coreml._YOLO9_FAMILIES.
_YOLO9_FAMILIES = frozenset({"yolo9", "yolo9_p2", "yolo9_e2e"})


def _to_compute_unit(compute_units: str):
    """Same mapping as the exporter — duplicated to avoid pulling export deps in."""
    import coremltools as ct

    key = compute_units.lower()
    mapping = {
        "all": ct.ComputeUnit.ALL,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
    }
    if key not in mapping:
        raise ValueError(
            f"Invalid compute_units {compute_units!r}. "
            f"Must be one of: {sorted(mapping)}"
        )
    return mapping[key]


def _normalize_metadata_supported_tasks(value) -> tuple[str, ...]:
    try:
        return normalize_supported_tasks(value)
    except ValueError:
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (SyntaxError, ValueError):
                raise
            return normalize_supported_tasks(parsed)
        raise


class CoreMLBackend(BaseBackend):
    """CoreML inference backend (macOS only).

    Args:
        model_path: Path to a .mlpackage directory.
        nb_classes: Number of classes (default: 80, overridden by metadata if present).
        device: Ignored — CoreML routes via compute_units instead.
        compute_units: 'all' | 'cpu_and_gpu' | 'cpu_and_ne' | 'cpu_only'. Default 'all'.
    """

    def __init__(
        self,
        model_path: str,
        nb_classes: int = 80,
        device: str = "auto",
        compute_units: str = "all",
        task: str | None = None,
    ):
        if sys.platform != "darwin":
            raise RuntimeError(
                "CoreML inference requires macOS. "
                f"Current platform: {sys.platform}."
            )
        try:
            import coremltools as ct
        except ImportError as e:
            if sys.version_info >= (3, 14):
                raise ImportError(
                    "CoreML inference needs Python 3.13 or earlier: "
                    "coremltools has no wheels for Python "
                    f"{sys.version_info[0]}.{sys.version_info[1]} yet, so "
                    '`pip install "libreyolo[coreml]"` skips it here.'
                ) from e
            raise ImportError(
                "CoreML inference requires coremltools. "
                'Install with: pip install "libreyolo[coreml]"'
            ) from e

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"CoreML model not found: {model_path}")

        self.model = ct.models.MLModel(
            str(path), compute_units=_to_compute_unit(compute_units)
        )
        spec = self.model.get_spec()
        self.output_names = [out.name for out in spec.description.output]
        self._fixed_input_hw = self._read_fixed_input_hw(spec)

        meta = (
            dict(self.model.user_defined_metadata)
            if self.model.user_defined_metadata
            else {}
        )
        warn_on_metadata_schema_version(
            meta,
            artifact=f"CoreML metadata for {path}",
            logger=logger,
        )
        (
            model_family,
            model_size,
            metadata_task,
            supported_tasks,
            default_task,
            names,
            imgsz,
            has_embedded_nms,
            pose_metadata,
        ) = self._parse_metadata(
            meta,
            nb_classes,
            output_names=self.output_names,
        )
        resolved_task = resolve_task(
            explicit_task=task,
            checkpoint_task=metadata_task,
            default_task=default_task,
            supported_tasks=supported_tasks,
        )

        self._has_embedded_nms = has_embedded_nms

        super().__init__(
            model_path=str(path),
            nb_classes=len(names) if names else nb_classes,
            device="coreml",
            imgsz=imgsz,
            model_family=model_family,
            names=names if names else self.build_names(nb_classes),
            model_size=model_size,
            task=resolved_task,
            supported_tasks=supported_tasks,
            default_task=default_task,
            letterbox_pad=meta.get("letterbox_pad"),
            channels=meta.get("channels"),
            **pose_metadata,
            **(classify_eval_kwargs(meta) if resolved_task == "classify" else {}),
        )

    @staticmethod
    def _read_fixed_input_hw(spec) -> tuple[int, int] | None:
        """(H, W) of the fixed ImageType input; None for flexible sizes."""
        try:
            image_type = spec.description.input[0].type.imageType
            if image_type.WhichOneof("SizeFlexibility") is not None:
                return None
            h, w = int(image_type.height), int(image_type.width)
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        return (h, w) if h > 0 and w > 0 else None

    @staticmethod
    def _parse_metadata(
        meta: dict,
        default_nb_classes: int,
        *,
        output_names: list[str] | None = None,
    ):
        model_family: Optional[str] = meta.get("model_family") or None
        model_size: Optional[str] = meta.get("model_size") or meta.get("size") or None
        default_task = normalize_task(meta.get("default_task"), default="detect")
        metadata_task = normalize_task(meta.get("task"), default=default_task)
        supported_tasks = _normalize_metadata_supported_tasks(
            meta.get("supported_tasks", (metadata_task,))
        )
        names: Optional[dict] = None
        imgsz = 640
        has_embedded_nms = False
        pose_metadata = _read_pose_metadata(meta)

        if "names" in meta:
            try:
                raw = json.loads(meta["names"])
                names = {int(k): v for k, v in raw.items()}
            except (ValueError, TypeError) as e:
                logger.warning("Failed to parse names metadata: %s", e)

        if names is None and (meta.get("nb_classes") or meta.get("nc")):
            try:
                nc = int(meta.get("nb_classes", meta.get("nc")))
                names = (
                    {i: n for i, n in enumerate(COCO_CLASSES)}
                    if nc == 80
                    else {i: f"class_{i}" for i in range(nc)}
                )
            except ValueError:
                pass

        metadata_imgsz = _read_metadata_imgsz(
            meta,
            model_family,
            artifact="CoreML metadata",
        )
        if metadata_imgsz is not None:
            imgsz = metadata_imgsz

        has_embedded_nms = str(meta.get("nms", "")).lower() == "true"
        if output_names is not None:
            has_embedded_nms = has_embedded_nms or set(output_names) == {
                "confidence",
                "coordinates",
            }

        return (
            model_family,
            model_size,
            metadata_task,
            supported_tasks,
            default_task,
            names,
            imgsz,
            has_embedded_nms,
            pose_metadata,
        )

    def _parse_outputs(
        self,
        all_outputs: list,
        effective_imgsz: ImageSize,
        original_size: tuple,
        conf: float,
        ratio: float | None = None,
        iou: float = 0.45,
        max_det: int = 300,
        **kwargs,
    ):
        if ratio is None:
            ratio = 1.0
        if self._has_embedded_nms:
            # Apple's NMS already ran inside the .mlpackage, so iou/max_det are
            # applied there; they are accepted here only for signature parity
            # with BaseBackend._parse_outputs.
            return self._parse_embedded_nms(
                all_outputs, effective_imgsz, original_size, conf, ratio=ratio
            )
        return super()._parse_outputs(
            all_outputs,
            effective_imgsz,
            original_size,
            conf,
            ratio=ratio,
            iou=iou,
            max_det=max_det,
            **kwargs,
        )

    def _build_result(self, *args, iou: float, **kwargs):
        # Apple's NMS already ran inside the .mlpackage when embedded NMS is on;
        # neutralize BaseBackend's numpy NMS by using a threshold that never matches.
        if self._has_embedded_nms:
            iou = 1.0
        return super()._build_result(*args, iou=iou, **kwargs)

    def _preprocess(self, image, effective_imgsz: ImageSize, color_format):
        """Produce a canonical RGB uint8 tensor matching the exported graph's input.

        The .mlpackage was traced with a wrapper that converts canonical RGB[0,1]
        to whatever the family expects internally (YOLOX BGR/0-255, RF-DETR
        ImageNet-normalized, etc.). Feeding it the family's already-normalized
        blob and then un-normalizing is lossy; instead we hand CoreML the
        canonical RGB uint8 image directly and let the traced wrapper do its job.
        """
        img = ImageLoader.load(image, color_format=color_format)
        if getattr(self, "input_channels", 3) == 1:
            img = img.convert("L").convert("RGB")
        original_size = img.size  # (W, H)
        original_img = img.copy()
        input_h, input_w = _imgsz_hw(effective_imgsz)

        family = (self.model_family or "").lower()
        if family == "yolox":
            # YOLOX uses letterbox + gray padding (no BGR swap, no /255 here —
            # the traced graph applies those transforms internally).
            arr = np.array(img)
            orig_h, orig_w = arr.shape[:2]
            if orig_h == 0 or orig_w == 0:
                raise ValueError(
                    f"Image has an empty dimension: {orig_w}x{orig_h} (WxH)."
                )
            ratio = min(input_h / orig_h, input_w / orig_w)
            # Clamp so extreme aspect ratios (e.g. 1x2000) don't truncate to a 0-px side.
            new_w = max(1, int(orig_w * ratio))
            new_h = max(1, int(orig_h * ratio))
            resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            padded = Image.new("RGB", (input_w, input_h), (114, 114, 114))
            padded.paste(resized, (0, 0))
            chw = np.array(padded).transpose(2, 0, 1).astype(np.float32)
        elif family == "libreyolo26" and self.task == "classify":
            from ..data.augment.classify import build_classify_transforms

            transform = build_classify_transforms(
                input_h, augment=False, crop_pct=self.crop_pct,
                interpolation=self.interpolation, mean=(0, 0, 0), std=(1, 1, 1),
            )
            return (transform(img) * 255).unsqueeze(0), original_img, original_size, 1.0
        elif family == "libreyolo26":
            from ..preprocess.libreyolo26 import letterbox

            padded = letterbox(np.asarray(img), (input_h, input_w))
            chw = padded.transpose(2, 0, 1).astype(np.float32)
            ratio = 1.0
        elif family in _YOLO9_FAMILIES:
            # Same letterbox as the .pt (pad placement from export metadata).
            padded, ratio, _dx, _dy = apply_letterbox_hwc(
                np.array(img),
                input_h,
                input_w,
                pad=getattr(self, "letterbox_pad", None),
                fill=114,
            )
            chw = padded.transpose(2, 0, 1).astype(np.float32)
        elif family == "rtdetr":
            # Matches preprocess.rtdetr and RTDETRValPreprocessor (uint8 cv2 linear).
            ratio = 1.0
            resized = cv2.resize(
                np.array(img), (input_w, input_h), interpolation=cv2.INTER_LINEAR
            )
            chw = resized.transpose(2, 0, 1).astype(np.float32)
        elif family == "rfdetr":
            # Matches preprocess.rfdetr and RFDETRValPreprocessor (float32 cv2 linear).
            ratio = 1.0
            resized = cv2.resize(
                np.asarray(img, dtype=np.float32),
                (input_w, input_h),
                interpolation=cv2.INTER_LINEAR,
            )
            chw = resized.transpose(2, 0, 1)
        else:
            ratio = 1.0
            resized = img.resize((input_w, input_h), Image.Resampling.BILINEAR)
            chw = np.array(resized).transpose(2, 0, 1).astype(np.float32)

        tensor = torch.from_numpy(chw).unsqueeze(0)
        return tensor, original_img, original_size, ratio

    def _parse_embedded_nms(
        self,
        all_outputs: list,
        effective_imgsz: ImageSize,
        original_size: tuple,
        conf: float,
        ratio: float = 1.0,
    ):
        output_by_name = {
            name: np.asarray(value)
            for name, value in zip(self.output_names, all_outputs)
        }
        confidence = output_by_name.get("confidence")
        coordinates = output_by_name.get("coordinates")
        if confidence is None or coordinates is None:
            raise RuntimeError(
                "CoreML embedded NMS output must include confidence and coordinates"
            )

        if confidence.ndim == 3:
            confidence = confidence[0]
        if coordinates.ndim == 3:
            coordinates = coordinates[0]

        max_scores = np.max(confidence, axis=1)
        class_ids = np.argmax(confidence, axis=1)
        mask = max_scores > conf
        boxes_raw = coordinates[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes_raw) == 0:
            return np.empty((0, 4)), max_scores, class_ids, None

        orig_w, orig_h = original_size
        cx, cy, w, h = (
            boxes_raw[:, 0],
            boxes_raw[:, 1],
            boxes_raw[:, 2],
            boxes_raw[:, 3],
        )
        boxes = np.stack(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            axis=1,
        )

        family = (self.model_family or "").lower()
        if family == "yolox":
            boxes /= ratio
        elif family == "rtdetr":
            boxes[:, [0, 2]] *= orig_w
            boxes[:, [1, 3]] *= orig_h
        elif family in _YOLO9_FAMILIES:
            input_h, input_w = _imgsz_hw(effective_imgsz)
            ratio, _, _, dx, dy = letterbox_geometry(
                orig_h, orig_w, input_h, input_w, getattr(self, "letterbox_pad", None)
            )
            boxes[:, [0, 2]] -= dx
            boxes[:, [1, 3]] -= dy
            boxes /= ratio
        else:
            input_h, input_w = _imgsz_hw(effective_imgsz)
            scale_x = orig_w / input_w
            scale_y = orig_h / input_h
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
        return boxes, max_scores, class_ids, None

    def _forward(self, input_tensor):
        """Validation entry point: map the val preprocessor's tensor to bytes.

        ``predict`` feeds ``_run_inference`` the RGB byte image from
        ``_preprocess``; validation instead passes the family's val
        preprocessor output:

        - ``yolo9`` / ``yolo9_p2`` / ``yolo9_e2e`` / ``rtdetr``: RGB in [0, 1]
        - ``yolox``: BGR in [0, 255]
        - ``rfdetr``: ImageNet-normalized RGB

        Invert each family's transform back to canonical RGB in [0, 255] so
        the package's ``ImageType`` input sees the same pixels as ``predict``.
        """
        family = (self.model_family or "").lower()
        is_3ch_batch = input_tensor.ndim == 4 and input_tensor.shape[1] == 3
        classifier = family == "libreyolo26" and self.task == "classify"
        if family in _YOLO9_FAMILIES or family == "rtdetr" or (
            family == "libreyolo26" and not classifier
        ):
            input_tensor = input_tensor * 255.0
        elif family == "yolox" and is_3ch_batch:
            input_tensor = input_tensor[:, [2, 1, 0], :, :]
        elif (family == "rfdetr" or classifier) and is_3ch_batch:
            if isinstance(input_tensor, torch.Tensor):
                mean = torch.tensor(
                    IMAGENET_MEAN,
                    device=input_tensor.device,
                    dtype=torch.float32,
                ).view(1, 3, 1, 1)
                std = torch.tensor(
                    IMAGENET_STD,
                    device=input_tensor.device,
                    dtype=torch.float32,
                ).view(1, 3, 1, 1)
                input_tensor = (input_tensor.float() * std + mean) * 255.0
            else:
                mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
                std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
                input_tensor = (
                    np.asarray(input_tensor, dtype=np.float32) * std + mean
                ) * 255.0
        return super()._forward(input_tensor)

    def _run_inference(self, blob: np.ndarray) -> list:
        """Run CoreML inference on a (1, 3, H, W) canonical RGB uint8 blob.

        ``_preprocess`` produces RGB uint8 (stored as float32 for tensor compat);
        the .mlpackage's ImageType input handles the [0,1] scaling and any
        family-specific transform inside the traced wrapper.
        """
        if blob.ndim != 4 or blob.shape[0] != 1:
            raise ValueError(
                f"CoreMLBackend expects (1, C, H, W) blob; got {blob.shape}"
            )
        self._check_fixed_input_size(blob, "CoreML")

        hwc = np.transpose(blob[0], (1, 2, 0))
        uint8 = np.ascontiguousarray(np.clip(np.rint(hwc), 0, 255).astype(np.uint8))
        # Grayscale packages (``channels: 1``) take an "L" image.
        pil = Image.fromarray(uint8[..., 0] if uint8.shape[2] == 1 else uint8)

        out = self.model.predict({"image": pil})
        return [np.asarray(out[name]) for name in self.output_names if name in out]
