"""TensorRT inference backend for LibreYOLO."""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..tasks import normalize_supported_tasks, normalize_task, resolve_task
from ..utils.serialization import warn_on_metadata_schema_version
from ..utils.predict_args import postprocess_max_det
from .base import (
    classify_eval_kwargs,
    BaseBackend,
    ImageSize,
    _AGNOSTIC_NMS,
    _imgsz_hw,
    _read_metadata_imgsz,
    _read_pose_metadata,
    _read_runtime_metadata,
)

logger = logging.getLogger(__name__)


class TensorRTBackend(BaseBackend):
    """TensorRT inference backend for LibreYOLO models.

    Args:
        engine_path: Path to the TensorRT engine file (.engine).
            If a JSON sidecar file exists at ``<engine_path>.json``, model
            metadata (nb_classes, class names, model family, etc.) is loaded
            from it automatically.
        nb_classes: Number of classes. When ``None`` (default), uses the value
            from the sidecar file if available, otherwise defaults to 80.
        device: Device for inference. Must be "cuda" or "auto" (TensorRT requires GPU).

    Example:
        >>> model = TensorRTBackend("model.engine")
        >>> result = model("image.jpg", save=True)
        >>> print(result.boxes.xyxy)
    """

    def __init__(
        self,
        engine_path: str,
        nb_classes: int | None = None,
        device: str = "auto",
        task: str | None = None,
    ):
        try:
            import tensorrt as trt
        except ImportError as e:
            from ..export.tensorrt import tensorrt_python_version_note

            note = tensorrt_python_version_note()
            raise ImportError(
                "TensorRT inference requires tensorrt. "
                + (note or "Install with: pip install tensorrt")
            ) from e

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT requires CUDA. No CUDA-capable GPU detected.")

        if not Path(engine_path).exists():
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        self.model_path = str(engine_path)
        sidecar_path = Path(str(engine_path) + ".json")
        self._metadata = {}
        if sidecar_path.exists():
            with open(sidecar_path) as f:
                self._metadata = json.load(f)
        warn_on_metadata_schema_version(
            self._metadata,
            artifact=f"TensorRT metadata sidecar {sidecar_path}",
            logger=logger,
        )

        # Priority: explicit arg > sidecar > default (80)
        resolved_nb_classes = (
            nb_classes
            if nb_classes is not None
            else self._metadata.get("nb_classes", self._metadata.get("nc", 80))
        )
        model_family = self._metadata.get("model_family")
        default_task = normalize_task(
            self._metadata.get("default_task"), default="detect"
        )
        metadata_task = normalize_task(self._metadata.get("task"), default=default_task)
        supported_tasks = normalize_supported_tasks(
            self._metadata.get("supported_tasks", (metadata_task,))
        )
        pose_metadata = _read_pose_metadata(self._metadata)
        runtime_metadata = _read_runtime_metadata(self._metadata)
        self._sidecar_size = self._metadata.get("model_size") or self._metadata.get(
            "size"
        )

        sidecar_names = self._metadata.get("names")
        if sidecar_names is not None and nb_classes is None:
            names: Dict[int, str] = {int(k): v for k, v in sidecar_names.items()}
        else:
            names = self.build_names(resolved_nb_classes)

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()

        self.input_name = None
        self.output_names: List[str] = []
        self.input_shape = None
        self.output_shapes: Dict[str, Tuple] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            mode = self.engine.get_tensor_mode(name)

            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_shape = tuple(shape)
            else:
                self.output_names.append(name)
                self.output_shapes[name] = tuple(shape)

        if self.input_name is None:
            raise RuntimeError("No input tensor found in TensorRT engine")

        self._dynamic_batch = self.input_shape[0] == -1  # -1 = dynamic batch
        self._max_batch = self._detect_max_batch()
        self._fixed_batch = self._max_batch if not self._dynamic_batch and self._max_batch > 1 else None

        self._allocate_buffers()

        if model_family is None:
            model_family = self._detect_model_family()
        metadata_imgsz = _read_metadata_imgsz(
            self._metadata,
            model_family,
            artifact=f"TensorRT metadata sidecar {sidecar_path}",
        )
        static_imgsz = self._read_static_input_imgsz(self.input_shape)
        self._fixed_input_hw = (
            _imgsz_hw(static_imgsz) if static_imgsz is not None else None
        )
        imgsz = static_imgsz or metadata_imgsz or 640
        if not self._metadata:
            inferred_task = self._detect_task_from_filename()
            if inferred_task is not None:
                metadata_task = inferred_task
                default_task = inferred_task
                supported_tasks = (inferred_task,)

        resolved_task = resolve_task(
            explicit_task=task,
            checkpoint_task=metadata_task,
            default_task=default_task,
            supported_tasks=supported_tasks,
        )

        super().__init__(
            model_path=engine_path,
            nb_classes=resolved_nb_classes,
            device="cuda",
            imgsz=imgsz,
            model_family=model_family,
            names=names,
            model_size=self._sidecar_size,
            task=resolved_task,
            supported_tasks=supported_tasks,
            default_task=default_task,
            **classify_eval_kwargs(runtime_metadata),
            letterbox_pad=runtime_metadata.get("letterbox_pad"),
            channels=runtime_metadata.get("channels"),
            num_bins=runtime_metadata.get("num_bins"),
            bin_width_deg=runtime_metadata.get("bin_width_deg"),
            offset_deg=runtime_metadata.get("offset_deg"),
            **pose_metadata,
        )

    # =========================================================================
    # TensorRT-specific internals
    # =========================================================================

    @staticmethod
    def _read_static_input_imgsz(input_shape) -> ImageSize | None:
        if len(input_shape) != 4:
            return None
        h, w = input_shape[2], input_shape[3]
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            return h if h == w else (h, w)
        return None

    def _allocate_buffers(self, batch_size: int = 1):
        """Allocate CUDA memory for input and output tensors."""
        self.inputs = {}
        self.outputs = {}
        self.bindings = []
        self.stream = torch.cuda.Stream()
        self._current_batch = batch_size

        def _resolve_shape(shape):
            return tuple(batch_size if d == -1 else d for d in shape)

        resolved_input = _resolve_shape(self.input_shape)
        input_size = int(np.prod(resolved_input))
        self.inputs[self.input_name] = torch.zeros(
            input_size, dtype=torch.float32, device="cuda"
        )

        for name in self.output_names:
            shape = _resolve_shape(self.output_shapes[name])
            size = int(np.prod(shape))
            self.outputs[name] = torch.zeros(size, dtype=torch.float32, device="cuda")

    def _detect_max_batch(self) -> int:
        """Return the largest batch size this engine can execute."""
        if not self._dynamic_batch:
            return int(self.input_shape[0])

        try:
            profile_shapes = self.engine.get_tensor_profile_shape(self.input_name, 0)
            return int(profile_shapes[2][0])
        except (AttributeError, IndexError, TypeError, ValueError):
            pass

        metadata_max = self._metadata.get("trt_max_batch")
        if metadata_max is not None:
            try:
                return max(1, int(metadata_max))
            except (TypeError, ValueError):
                pass

        return 1

    def _detect_model_family(self) -> Optional[str]:
        """Detect model family from output shapes when sidecar metadata is absent."""
        # DETR exports share ``pred_logits``/``pred_boxes`` output names; the
        # sidecar is authoritative, but filename hints keep sidecar-less engines
        # routed to the right family when the user keeps LibreYOLO's names.
        stem = Path(self.model_path).stem.lower()
        if "tinyformer" in stem:
            return "tinyformer"
        if "deimv2" in stem:
            return "deimv2"
        # "ec" must be a whole token, not a bare substring (else "detector"/
        # "detection" would falsely match and route a YOLO tensor through EC's
        # sigmoid/top-k). The LibreYOLO default naming is ``LibreEC*`` (see
        # LibreEC.FILENAME_PREFIX), so also honor that prefix explicitly.
        stem_tokens = re.split(r"[_\-.]+", stem)
        if "libreyolo26" in stem:
            return "libreyolo26"
        if "loopdvr" in stem or stem.startswith(("loopdet", "loopseg", "looppose")):
            return "loopdvr"
        if stem.startswith("libreec") or "ec" in stem_tokens:
            return "ec"
        if "dfine" in stem:
            return "dfine"
        if "deim" in stem:
            return "deim"
        if "rtdetr" in stem or "rt-detr" in stem:
            return "rtdetr"
        if "rfdetr" in stem or "rf-detr" in stem:
            return "rfdetr"

        # Without metadata or filename hints, this two-output schema is known
        # to be DETR-style detection but cannot distinguish D-FINE/DEIM/DEIMv2.
        # Keep the historical fallback for compatibility.
        if "pred_logits" in self.output_names and "pred_boxes" in self.output_names:
            return "dfine"
        if "output" in self.output_shapes:
            shape = self.output_shapes["output"]
            if len(shape) == 3 and shape[2] == 4 and len(self.output_names) == 2:
                return "rfdetr"
            elif len(shape) == 3:
                return "yolo9"
            elif len(shape) == 4:
                return "yolox"
        else:
            yolox_outputs = [n for n in self.output_names if n.startswith("cat_")]
            if yolox_outputs:
                return "yolox"
            # RTDETR has pred_logits and pred_boxes outputs
            has_pred_logits = any("pred_logits" in n for n in self.output_names)
            has_pred_boxes = any("pred_boxes" in n for n in self.output_names)
            if has_pred_logits and has_pred_boxes:
                return "rtdetr"
        return None

    def _detect_task_from_filename(self) -> Optional[str]:
        stem = Path(self.model_path).stem.lower()
        if re.search(r"(?:^|[_-])obb(?:[_-]|$)", stem):
            return "obb"
        if re.search(r"(?:^|[_-])(?:seg|segment)(?:[_-]|$)", stem):
            return "segment"
        if re.search(
            r"(?:rfdetr|rf-detr)[_-]?(?:xx|2xl|xl|[nsmlx])[_-]?(?:seg|segment)",
            stem,
        ):
            return "segment"
        return None

    def _infer(self, input_array: np.ndarray) -> Dict[str, np.ndarray]:
        """Run TensorRT inference.

        Args:
            input_array: Input tensor of shape (B, C, H, W) or (C, H, W).

        Returns:
            Dict mapping output tensor names to numpy arrays.
        """
        input_array = np.ascontiguousarray(input_array, dtype=np.float32)

        if input_array.ndim == 3:
            input_array = input_array[np.newaxis]
        actual_batch = input_array.shape[0]

        if actual_batch != self._current_batch:
            self._allocate_buffers(actual_batch)

        if self._dynamic_batch:
            _, c, h, w = self.input_shape
            self.context.set_input_shape(self.input_name, (actual_batch, c, h, w))

        input_tensor = torch.from_numpy(input_array).cuda().flatten()
        self.inputs[self.input_name].copy_(input_tensor)

        self.context.set_tensor_address(
            self.input_name, self.inputs[self.input_name].data_ptr()
        )
        for name in self.output_names:
            self.context.set_tensor_address(name, self.outputs[name].data_ptr())

        # Wait for the input copy queued on PyTorch's current stream.
        self.stream.wait_stream(torch.cuda.current_stream())
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

        results = {}
        for name in self.output_names:
            shape = tuple(
                actual_batch if d == -1 else d for d in self.output_shapes[name]
            )
            output = self.outputs[name].cpu().numpy().reshape(shape)
            results[name] = output

        return results

    # =========================================================================
    # BaseBackend interface
    # =========================================================================

    def _run_inference(self, blob: np.ndarray) -> list:
        """Run TensorRT inference and return outputs as a list."""
        self._check_fixed_input_size(blob, "TensorRT")

        def run(x):
            outputs = self._infer(x)
            return [outputs[name] for name in self.output_names]

        return self._in_fixed_batches(run, blob)

    def _process_in_batches(
        self,
        images: List,
        batch: int = 1,
        save: bool = False,
        output_path: str | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: Optional[ImageSize] = None,
        classes: Optional[List[int]] = None,
        max_det: int = 300,
        color_format: str = "auto",
        start_idx: int = 0,
    ) -> list:
        """Process multiple images with GPU batching when possible.

        When batch > 1 and the engine supports it (dynamic batch or static
        batch >= requested), images are preprocessed, stacked, and inferred
        together in a single forward pass. Otherwise falls back to sequential
        processing.
        """
        effective_batch = batch
        if self._dynamic_batch:
            effective_batch = min(batch, self._max_batch)

        can_batch = batch > 1 and (
            (self._dynamic_batch and effective_batch > 1)
            or (not self._dynamic_batch and self._max_batch >= batch)
        )
        if not can_batch:
            return super()._process_in_batches(
                images,
                batch=batch,
                save=save,
                output_path=output_path,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                classes=classes,
                max_det=max_det,
                color_format=color_format,
                start_idx=start_idx,
            )

        effective_imgsz = self._resolve_predict_imgsz(imgsz)
        results = []

        for i in range(0, len(images), effective_batch):
            chunk = images[i : i + effective_batch]

            tensors = []
            preprocess_info = []
            for offset, image in enumerate(chunk):
                preprocess_out = self._preprocess(image, effective_imgsz, color_format)
                if len(preprocess_out) == 4:
                    tensor, orig_img, orig_size, ratio = preprocess_out
                else:
                    tensor, orig_img, orig_size = preprocess_out
                    ratio = None
                tensors.append(tensor)
                # In-memory images have no path: keep Results.path None and
                # use an indexed stem so save=True does not overwrite files.
                image_path = image if isinstance(image, (str, Path)) else None
                save_name = (
                    image_path
                    if image_path is not None
                    else f"image{start_idx + i + offset}"
                )
                preprocess_info.append(
                    (orig_img, orig_size, ratio, image_path, save_name)
                )

            batched_input = np.concatenate(
                [t.numpy() for t in tensors], axis=0
            )  # (B, C, H, W)
            self._check_fixed_input_size(batched_input, "TensorRT")
            batch_outputs = dict(zip(self.output_names, self._run_inference(batched_input)))

            for idx, (
                orig_img,
                orig_size,
                ratio,
                image_path,
                save_name,
            ) in enumerate(preprocess_info):
                per_image = [
                    batch_outputs[name][idx : idx + 1] for name in self.output_names
                ]

                orig_w, orig_h = orig_size
                orig_shape = (orig_h, orig_w)
                # Mirror _predict_single: classify exports skip the detection
                # parser, and iou/max_det reach parsers that apply NMS.
                if self.task == "classify":
                    result = self._build_classify_result(
                        per_image,
                        orig_shape=orig_shape,
                        image_path=image_path,
                    )
                elif self.task == "restore":
                    result = self._build_restore_result(
                        per_image,
                        orig_shape=orig_shape,
                        original_size=orig_size,
                        image_path=image_path,
                    )
                elif self.task == "depth":
                    result = self._build_depth_result(
                        per_image,
                        orig_shape=orig_shape,
                        original_size=orig_size,
                        image_path=image_path,
                    )
                elif self.task == "matte":
                    result = self._build_matte_result(
                        per_image,
                        orig_shape=orig_shape,
                        original_size=orig_size,
                        image_path=image_path,
                    )
                elif self.task == "gaze":
                    result = self._build_gaze_result(
                        per_image,
                        orig_shape=orig_shape,
                        image_path=image_path,
                    )
                elif self.task == "semantic":
                    result = self._build_semantic_result(
                        per_image,
                        orig_shape=orig_shape,
                        original_size=orig_size,
                        effective_imgsz=effective_imgsz,
                        ratio=float(ratio or 1.0),
                        image_path=image_path,
                    )
                elif self.task == "point":
                    result = self._build_point_result(
                        per_image,
                        orig_shape=orig_shape,
                        original_size=orig_size,
                        effective_imgsz=effective_imgsz,
                        conf=conf,
                        max_det=max_det,
                        image_path=image_path,
                    )
                else:
                    parsed = self._parse_outputs(
                        per_image,
                        effective_imgsz,
                        orig_size,
                        conf,
                        ratio=ratio if ratio is not None else 1.0,
                        iou=iou,
                        # The same candidate budget as _predict_single:
                        # _build_result filters, suppresses, then cuts.
                        max_det=postprocess_max_det(
                            max_det, classes, _AGNOSTIC_NMS.get()
                        ),
                    )
                    boxes, max_scores, class_ids, masks, obb, keypoints = (
                        self._unpack_parsed_outputs(parsed)
                    )
                    result = self._build_result(
                        boxes,
                        max_scores,
                        class_ids,
                        masks=masks,
                        obb=obb,
                        keypoints=keypoints,
                        orig_shape=orig_shape,
                        image_path=image_path,
                        iou=iou,
                        classes=classes,
                        max_det=max_det,
                    )

                if save:
                    self._save_annotated(result, orig_img, save_name, output_path)

                results.append(self._keep_source(result, orig_img, image_path))

        return results

    # =========================================================================
    # Metadata helpers
    # =========================================================================

    @property
    def size(self) -> str:
        """Return model size from sidecar metadata or engine filename."""
        if self._sidecar_size is not None:
            return self._sidecar_size
        stem = Path(self.model_path).stem.lower()
        for pattern in (
            r"(?:rfdetr|rf-detr)[_-]?(xx|2xl|xl|[nsmlx])(?:[_-]|$|seg|segment)",
            r"(?:rfdetr|rf-detr)[_-]?(?:seg|segment)[_-]?(xx|2xl|xl|[nsmlx])(?:[_-]|$)",
        ):
            rfdetr_match = re.search(pattern, stem)
            if rfdetr_match is not None:
                size = rfdetr_match.group(1)
                return {"xl": "x", "2xl": "xx"}.get(size, size)

        token_match = re.search(r"(?:^|[_-])(xx|[ntsmlxc])(?:[_-]|$)", stem)
        if token_match is not None:
            return token_match.group(1)
        return "unknown"

    def _get_model_name(self) -> str:
        """Return model name for compatibility."""
        if self.model_family == "yolo9":
            return "yolo9"
        elif self.model_family == "yolox":
            return "yolox"
        elif self.model_family == "rfdetr":
            return "rfdetr"
        elif self.model_family == "dfine":
            return "dfine"
        elif self.model_family == "deim":
            return "deim"
        elif self.model_family == "deimv2":
            return "deimv2"
        elif self.model_family == "tinyformer":
            return "tinyformer"
        elif self.model_family == "rtdetr":
            return "rtdetr"
        elif self.model_family == "ec":
            return "ec"
        elif self.model_family == "loopdvr":
            return "loopdvr"
        elif self.model_family == "libreyolo26":
            return "libreyolo26"
        return "libreyolo"

    def _get_input_size(self) -> ImageSize:
        """Return model input size."""
        return self.imgsz
