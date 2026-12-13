"""Qualcomm QNN (Hexagon NPU) export and AOT compilation helpers.

Provenance
----------
This module was implemented clean-room against LibreYOLO's exporter contract,
Microsoft ONNX Runtime's public QNN Execution Provider plugin documentation
(``onnxruntime>=1.24.1`` + ``onnxruntime-qnn>=2.0.0``), and Qualcomm QAIRT
Hexagon HTP SoC / architecture reference documentation.  No Ultralytics source
code was inspected or used.

``onnxruntime-qnn`` is installed separately via ``pip install "libreyolo[qnn]"``
and is governed by its own package and Qualcomm runtime license terms.
LibreYOLO does not bundle or redistribute QNN binaries.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import logging
import re
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

QNN_EP_NAME = "QNNExecutionProvider"
DEFAULT_QNN_TARGET = "73"
DEFAULT_QNN_PRECISION = "fp16"
DEFAULT_QNN_OPSET = 20
DEFAULT_QNN_OPTIMIZATION_MODE = 3

_QNN_EP_REGISTERED = False


@dataclass(frozen=True)
class QnnTarget:
    """Target Qualcomm SoC / Hexagon HTP specification for AOT compilation."""

    name: str
    soc_model: str
    htp_arch: str | None
    supports_fp16: bool
    description: str


# Canonical Qualcomm QNN targets mapped to QAIRT ``soc_model`` and Hexagon
# ``htp_arch`` identifiers. ``soc_model`` is always populated because
# onnxruntime-qnn requires it alongside ``enable_htp_fp16_precision="1"``.
# ``htp_arch`` is omitted for v85 (SoC 103) because ORT's ParseHtpArchitecture
# currently warns on "85" while compiling cleanly from ``soc_model="103"``.
QNN_TARGETS: dict[str, QnnTarget] = {
    "68": QnnTarget(
        name="68",
        soc_model="30",
        htp_arch="68",
        supports_fp16=False,
        description="Snapdragon 888 (Hexagon HTP v68, integer only)",
    ),
    "69": QnnTarget(
        name="69",
        soc_model="36",
        htp_arch="69",
        supports_fp16=True,
        description="Snapdragon 8 Gen 1 (Hexagon HTP v69)",
    ),
    "73": QnnTarget(
        name="73",
        soc_model="43",
        htp_arch="73",
        supports_fp16=True,
        description="Snapdragon 8 Gen 2 (Hexagon HTP v73)",
    ),
    "75": QnnTarget(
        name="75",
        soc_model="57",
        htp_arch="75",
        supports_fp16=True,
        description="Snapdragon 8 Gen 3 (Hexagon HTP v75)",
    ),
    "79": QnnTarget(
        name="79",
        soc_model="69",
        htp_arch="79",
        supports_fp16=True,
        description="Snapdragon 8 Elite (Hexagon HTP v79)",
    ),
    "81": QnnTarget(
        name="81",
        soc_model="87",
        htp_arch="81",
        supports_fp16=True,
        description="Snapdragon 8 Elite Gen 5 (Hexagon HTP v81)",
    ),
    "85": QnnTarget(
        name="85",
        soc_model="103",
        htp_arch=None,
        supports_fp16=True,
        description="Snapdragon 8 Elite Gen 6 (Hexagon HTP v85)",
    ),
    "sc8380xp": QnnTarget(
        name="sc8380xp",
        soc_model="60",
        htp_arch="73",
        supports_fp16=True,
        description="Snapdragon X Elite (SC8380XP, Hexagon HTP v73)",
    ),
    "sc8480xp": QnnTarget(
        name="sc8480xp",
        soc_model="88",
        htp_arch="81",
        supports_fp16=True,
        description="Snapdragon X2 Elite (SC8480XP, Hexagon HTP v81)",
    ),
    "iq-8275": QnnTarget(
        name="iq-8275",
        soc_model="82",
        htp_arch="75",
        supports_fp16=True,
        description="Dragonwing IQ-8275 / Arduino VENTUNO Q (Hexagon HTP v75)",
    ),
    "iq-9075": QnnTarget(
        name="iq-9075",
        soc_model="77",
        htp_arch="73",
        supports_fp16=True,
        description="Dragonwing IQ-9075 (Hexagon HTP v73)",
    ),
    "qcs6490": QnnTarget(
        name="qcs6490",
        soc_model="35",
        htp_arch="68",
        supports_fp16=False,
        description="Dragonwing QCS6490 / RB3 Gen 2 (Hexagon HTP v68, integer only)",
    ),
    "sa8775p": QnnTarget(
        name="sa8775p",
        soc_model="52",
        htp_arch="73",
        supports_fp16=True,
        description="Snapdragon Ride SA8775P (Hexagon HTP v73)",
    ),
}

QNN_TARGET_ALIASES: dict[str, str] = {
    "snapdragon-888": "68",
    "snapdragon-8-gen-1": "69",
    "snapdragon-8-gen-2": "73",
    "snapdragon-8-gen-3": "75",
    "snapdragon-8-elite": "79",
    "snapdragon-8-elite-gen-5": "81",
    "snapdragon-8-elite-gen-6": "85",
    "snapdragon-x-elite": "sc8380xp",
    "snapdragon-x2-elite": "sc8480xp",
    "arduino-ventuno-q": "iq-8275",
    "rb3-gen-2": "qcs6490",
    "sm8350": "68",
    "888": "68",
    "sm8450": "69",
    "8gen1": "69",
    "sm8550": "73",
    "8gen2": "73",
    "sm8650": "75",
    "8gen3": "75",
    "sm8750": "79",
    "8elite": "79",
    "sm8850": "81",
    "8elitegen5": "81",
    "sm8950": "85",
    "sm8975": "85",
    "8elitegen6": "85",
    "x-elite": "sc8380xp",
    "xelite": "sc8380xp",
    "x2-elite": "sc8480xp",
    "x2elite": "sc8480xp",
    "qcs8275": "iq-8275",
    "iq8275": "iq-8275",
    "ventuno-q": "iq-8275",
    "ventunoq": "iq-8275",
    "qcs9075": "iq-9075",
    "iq9075": "iq-9075",
    "rb3gen2": "qcs6490",
    "rb3-gen2": "qcs6490",
    "ride-sa8775p": "sa8775p",
}


def resolve_qnn_target(
    *,
    name: str | int | None = None,
    target: str | int | None = None,
) -> QnnTarget:
    """Resolve ``name`` / ``target`` aliases into a canonical :class:`QnnTarget`."""
    supplied: list[tuple[str, str]] = []
    for key, raw in (("name", name), ("target", target)):
        if raw is None:
            continue
        cleaned = str(raw).strip().lower()
        if not cleaned:
            continue
        supplied.append((key, cleaned))

    if not supplied:
        return QNN_TARGETS[DEFAULT_QNN_TARGET]

    canonical_values: list[tuple[str, str]] = []
    for key, raw_value in supplied:
        normalized = "-".join(raw_value.replace("_", " ").split())
        if normalized.startswith("v") and normalized[1:] in QNN_TARGETS:
            normalized = normalized[1:]
        normalized = QNN_TARGET_ALIASES.get(normalized, normalized)
        if normalized not in QNN_TARGETS:
            valid = ", ".join(QNN_TARGETS)
            raise ValueError(
                f"Unsupported QNN target {raw_value!r}. "
                f"Supported targets: {valid} (optional leading 'v' like 'v73' is accepted)."
            )
        canonical_values.append((key, normalized))

    unique = {value for _, value in canonical_values}
    if len(unique) != 1:
        rendered = ", ".join(f"{key}={value!r}" for key, value in canonical_values)
        raise ValueError(f"Conflicting QNN targets: {rendered}.")

    return QNN_TARGETS[canonical_values[0][1]]


def resolve_qnn_precision(
    *,
    quantize: str | int | None = None,
    half: bool = False,
    int8: bool = False,
    target: QnnTarget | None = None,
) -> str:
    """Resolve explicit precision flags or choose the uncalibrated chip default.

    An explicit 8 means W8A8. The legacy int8 flag alone keeps its W8A16
    meaning. The model-aware resolver additionally checks detector support.
    """
    if half and int8:
        raise ValueError(
            "QNN export cannot combine half=True (FP16) and int8=True."
        )

    resolved: str | None = None
    if quantize is not None:
        raw = str(quantize).strip().lower()
        mapping = {
            "w8a16": "w8a16",
            "w8a8": "w8a8",
            "8": "w8a8",
            "16": "fp16",
            "fp16": "fp16",
        }
        resolved = mapping.get(raw)
        if resolved is None:
            raise ValueError(
                f"Unsupported QNN quantize={quantize!r}. "
                "Use 'w8a8' / 8, 'w8a16' or 'fp16' / 16."
            )
        if half and resolved != "fp16":
            raise ValueError(
                f"quantize={quantize!r} conflicts with half=True for QNN export."
            )
        if int8 and resolved == "fp16":
            raise ValueError(
                f"quantize={quantize!r} conflicts with int8=True for QNN export."
            )
    elif half:
        resolved = "fp16"
    elif int8:
        resolved = "w8a16"
    else:
        resolved = (
            "w8a16" if target and not target.supports_fp16 else DEFAULT_QNN_PRECISION
        )

    if target is not None and resolved == "fp16" and not target.supports_fp16:
        raise ValueError(
            f"QNN target {target.name!r} ({target.description}) does not support "
            "FP16 execution on Hexagon HTP. Use quantize='w8a16'."
        )

    return resolved


def _check_w8a8_support(
    family: str, task: str, size: str | None, target: QnnTarget
) -> None:
    from .support import qnn_w8a8_sizes

    sizes = qnn_w8a8_sizes(family, task, target)
    if size not in sizes:
        hint = f" Supported sizes: {', '.join(sizes)}." if sizes else ""
        raise ValueError(
            f"QNN W8A8 is unavailable for {family} {task} size {size!r} "
            f"on {target.name}.{hint} Omit quantize for the model default."
        )


def resolve_qnn_precision_for_model(
    family: str,
    task: str,
    *,
    quantize: str | int | None = None,
    half: bool = False,
    int8: bool = False,
    target: QnnTarget,
    calibration: bool = False,
    size: str | None = None,
    warn: bool = True,
) -> str:
    """Prefer calibration-free FP16 unless the user or chip needs W8A16."""
    from .support import QNN_W8A16_DEVICE_LIMITS, get_support, qnn_validated_w8a16

    task = task if isinstance(task, str) else "detect"
    # Let the normal preflight report structural blocks and alternatives.
    if get_support(family, task, "qnn").tier == "blocked":
        return resolve_qnn_precision(
            quantize=quantize, half=half, int8=int8, target=target
        )
    level = qnn_validated_w8a16(family, task)
    validated = level == "v68" or (level == "v69" and target.supports_fp16)
    explicit = quantize is not None or half or int8
    limit = QNN_W8A16_DEVICE_LIMITS.get((family, task, target.name), {}).get(size)
    if not explicit:
        if target.supports_fp16 and not calibration:
            return "fp16"
        if limit:
            raise ValueError(
                f"{limit} To test the context anyway, set quantize='w8a16'."
            )
        if not validated:
            reason = {
                None: "is validated only in FP16",
                "v69": "requires Hexagon HTP v69 or newer for W8A16",
                "unknown": "has no validated W8A16 export",
            }[level]
            suggestion = (
                "Omit calibration arguments to use FP16."
                if target.supports_fp16
                else "Use an HTP v69+ target for FP16."
            )
            raise ValueError(
                f"QNN {family} {task} {reason} on target {target.name!r}. "
                f"{suggestion} To try unvalidated W8A16, set quantize='w8a16'."
            )
        return "w8a16"

    precision = resolve_qnn_precision(
        quantize=quantize, half=half, int8=int8, target=target
    )
    if precision == "w8a8":
        _check_w8a8_support(family, task, size, target)
    if calibration and precision == "fp16":
        raise ValueError(
            "QNN FP16 does not use calibration. Remove data and fraction or "
            "set quantize='w8a16' to calibrate."
        )
    if warn and precision == "w8a16" and limit:
        logger.warning("%s", limit)
    elif warn and precision == "w8a16" and not validated:
        logger.warning(
            "QNN W8A16 export of %s %s is not validated on target %r. "
            "Outputs may not match the PyTorch model. See docs/qnn.md.",
            family,
            task,
            target.name,
        )
    return precision


def verify_qnn_detections(model, artifact: str, image, imgsz) -> None:
    """Check a reloaded detector against native predictions on one image."""
    from ..backends.qnn import QnnBackend
    from ..utils.box_ops import box_iou

    h, w = imgsz
    native = model.predict(image, imgsz=h if h == w else imgsz, conf=0.25)
    if not len(native):
        raise ValueError(
            "QNN verification needs at least one native detection at conf=0.25. "
            "Pass verify_input pointing to a representative image."
        )
    backend = QnnBackend(artifact)
    runtime = backend.predict(image, conf=0.25)
    matched = 0
    if len(runtime):
        from scipy.optimize import linear_sum_assignment

        a, b = native.boxes, runtime.boxes
        iou = box_iou(a.xyxy.cpu(), b.xyxy.cpu())
        same_class = a.cls.cpu()[:, None] == b.cls.cpu()[None, :]
        # Maximize the number of distinct matches. Greedy IoU can strand
        # a valid match when two objects of the same class overlap.
        valid = ((iou >= 0.5) & same_class).numpy()
        rows, cols = linear_sum_assignment(valid, maximize=True)
        matched = int(valid[rows, cols].sum())
    total = max(len(native), len(runtime))
    if matched / total < 0.8:
        if backend.qnn_precision == "w8a8":
            hint = "Use more representative calibration images or try quantize='w8a16'."
        elif backend.qnn_precision == "w8a16":
            hint = "Check calibration data or try FP16 on HTP v69+."
        else:
            hint = "Check the export image size and verify_input."
        raise RuntimeError(
            f"QNN verification failed: {matched}/{total} detections matched "
            f"(native={len(native)}, QNN={len(runtime)}, need 80% at IoU 0.5). "
            f"{hint}"
        )
    logger.info("QNN verification passed: %d/%d detections matched", matched, total)


def check_qnn_export_available(precision: str = DEFAULT_QNN_PRECISION) -> None:
    """Raise a focused ImportError unless the QNN export toolchain is usable."""
    if sys.platform == "darwin":
        raise ImportError(
            "QNN export requires Linux or Windows: onnxruntime-qnn does not "
            "publish macOS wheels. Run QNN export on Linux (x86_64/ARM64) or "
            "Windows (x64/ARM64) with Python 3.11+."
        )
    if sys.version_info < (3, 11):
        version_str = f"{sys.version_info[0]}.{sys.version_info[1]}"
        raise ImportError(
            f"QNN export requires Python 3.11 or newer (onnxruntime-qnn 2.x), "
            f"got Python {version_str}."
        )
    if importlib.util.find_spec("onnx") is None:
        raise ImportError(
            "QNN export requires the 'onnx' package. "
            'Install with: pip install "libreyolo[qnn]"'
        )
    if importlib.util.find_spec("onnxruntime") is None:
        raise ImportError(
            "QNN export requires onnxruntime>=1.24.1. "
            'Install with: pip install "libreyolo[qnn]"'
        )
    if importlib.util.find_spec("onnxruntime_qnn") is None:
        raise ImportError(
            "QNN export requires onnxruntime-qnn>=2.0.0. "
            'Install with: pip install "libreyolo[qnn]"'
        )
    import onnxruntime as ort

    if not hasattr(ort, "register_execution_provider_library") or not hasattr(
        ort, "get_ep_devices"
    ):
        raise ImportError(
            f"QNN export requires onnxruntime>=1.24.1 with plugin EP APIs, "
            f"found onnxruntime {getattr(ort, '__version__', 'unknown')}. "
            'Upgrade with: pip install -U "libreyolo[qnn]"'
        )
    if precision in {"w8a8", "w8a16"}:
        try:
            from onnxruntime.quantization import quantize  # noqa: F401
            from onnxruntime.quantization.execution_providers.qnn import (  # noqa: F401
                get_qnn_qdq_config,
                qnn_preprocess_model,
            )
        except ImportError as exc:
            raise ImportError(
                f"QNN {precision.upper()} export requires onnxruntime's QNN quantization utilities "
                "(onnxruntime>=1.24.1). "
                'Install with: pip install -U "libreyolo[qnn]"'
            ) from exc


def register_qnn_ep(ort_module: Any = None, qnn_ep_module: Any = None) -> list[Any]:
    """Register the QNN plugin execution provider once and return its devices."""
    global _QNN_EP_REGISTERED
    if ort_module is None:
        import onnxruntime as ort_module
    if qnn_ep_module is None:
        import onnxruntime_qnn as qnn_ep_module

    ep_name = (
        qnn_ep_module.get_ep_name()
        if hasattr(qnn_ep_module, "get_ep_name")
        else getattr(qnn_ep_module, "EP_NAME", QNN_EP_NAME)
    )
    if not _QNN_EP_REGISTERED:
        try:
            ort_module.register_execution_provider_library(
                ep_name, qnn_ep_module.get_library_path()
            )
        except Exception as exc:
            # Tolerate duplicate registration when the caller or another library
            # already registered QNNExecutionProvider in the current process.
            if "already registered" not in str(exc).lower():
                raise
        _QNN_EP_REGISTERED = True

    devices = [
        dev for dev in ort_module.get_ep_devices() if dev.ep_name == ep_name
    ]
    if not devices:
        raise RuntimeError(
            f"Registered {ep_name}, but onnxruntime.get_ep_devices() returned "
            "no matching QNN devices."
        )
    return devices


class _QnnCalibrationDataReader:
    """ONNX Runtime CalibrationDataReader feeding NHWC float32 calibration batches.

    Re-iterable loaders (such as :class:`CalibrationDataLoader`, ``list``, or
    ``tuple``) are streamed lazily on every pass without buffering samples in
    RAM, keeping memory usage ``O(1)`` batch even on large calibration sets.

    Single-use iterators/generators (which cannot be restarted directly if ORT
    peeks or calls ``rewind()``) are spooled to temporary ``.npy`` files on
    disk as batches are consumed, avoiding unbounded RAM growth while still
    supporting full replay on ``rewind()``.
    """

    def __init__(
        self,
        calibration_data: Iterable[np.ndarray],
        input_name: str,
        *,
        nhwc: bool = True,
        expected_hw: tuple[int, int] | None = None,
        spool_dir: str | Path | None = None,
    ) -> None:
        self.input_name = input_name
        self.nhwc = nhwc
        self.expected_hw = expected_hw
        self._is_reiterable = not isinstance(calibration_data, Iterator)
        self._source: Iterable[np.ndarray] | None = (
            calibration_data if self._is_reiterable else None
        )
        self._source_iter: Iterator[np.ndarray] = iter(calibration_data)
        self._spool_dir = Path(spool_dir) if spool_dir is not None else None
        self._spool_tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._spool_paths: list[Path] = []
        self._replay_index = 0
        self._exhausted = False

    def _prepare_batch(self, batch: Any) -> np.ndarray:
        array = np.asarray(batch, dtype=np.float32)
        if (
            self.expected_hw is not None
            and array.ndim == 4
            and (int(array.shape[2]), int(array.shape[3])) != self.expected_hw
        ):
            import torch
            import torch.nn.functional as F

            tensor = torch.from_numpy(np.ascontiguousarray(array))
            resized = F.interpolate(
                tensor,
                size=self.expected_hw,
                mode="bilinear",
                align_corners=False,
            )
            array = resized.numpy()
        if self.nhwc and array.ndim == 4:
            array = np.transpose(array, (0, 2, 3, 1))
        return np.ascontiguousarray(array, dtype=np.float32)

    def _ensure_spool_dir(self) -> Path:
        if self._spool_dir is not None:
            self._spool_dir.mkdir(parents=True, exist_ok=True)
            return self._spool_dir
        if self._spool_tmpdir is None:
            self._spool_tmpdir = tempfile.TemporaryDirectory(prefix="qnn_calib_spool_")
        return Path(self._spool_tmpdir.name)

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._is_reiterable:
            try:
                batch = next(self._source_iter)
            except StopIteration:
                return None
            return {self.input_name: self._prepare_batch(batch)}

        if self._replay_index < len(self._spool_paths):
            array = np.load(self._spool_paths[self._replay_index], allow_pickle=False)
            self._replay_index += 1
            return {self.input_name: array}
        if self._exhausted:
            return None
        try:
            batch = next(self._source_iter)
        except StopIteration:
            self._exhausted = True
            return None
        array = self._prepare_batch(batch)
        spool_file = self._ensure_spool_dir() / f"batch_{len(self._spool_paths):06d}.npy"
        np.save(spool_file, array, allow_pickle=False)
        self._spool_paths.append(spool_file)
        self._replay_index += 1
        return {self.input_name: array}

    def rewind(self) -> None:
        if self._is_reiterable:
            assert self._source is not None
            self._source_iter = iter(self._source)
        else:
            self._replay_index = 0

    def close(self) -> None:
        if self._spool_tmpdir is not None:
            self._spool_tmpdir.cleanup()
            self._spool_tmpdir = None
        elif self._spool_paths:
            for path in self._spool_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        self._spool_paths.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, AttributeError):
            pass


def build_nhwc_wrapper(nn_model: Any):
    """Wrap an NCHW ``torch.nn.Module`` so the traced ONNX graph takes NHWC input."""
    import torch

    class _NHWCInputWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.model = inner

        def forward(self, x: torch.Tensor):
            return self.model(x.permute(0, 3, 1, 2).contiguous())

    wrapper = _NHWCInputWrapper(nn_model)
    wrapper.eval()
    return wrapper


def _is_stride1_2x2_avgpool(node: Any) -> bool:
    if node.op_type != "AveragePool" or len(node.input) != 1 or len(node.output) != 1:
        return False
    attrs = {a.name: a for a in node.attribute}
    ks = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else []
    if ks != [2, 2]:
        return False
    strides = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
    if strides != [1, 1]:
        return False
    pads = list(attrs["pads"].ints) if "pads" in attrs else [0, 0, 0, 0]
    if pads != [0, 0, 0, 0]:
        return False
    ceil_mode = attrs["ceil_mode"].i if "ceil_mode" in attrs else 0
    if ceil_mode != 0:
        return False
    auto_pad = attrs["auto_pad"].s.decode("utf-8") if "auto_pad" in attrs else "NOTSET"
    return auto_pad in ("", "NOTSET")


def _rewrite_stride1_avgpool_to_dwconv(onnx_path: str) -> int:
    """Replace zero-padded 2x2 stride-1 ``AveragePool`` with an exact depthwise ``Conv``.

    On Qualcomm Hexagon HTP, ``AveragePool(kernel=2, stride=1, pad=0)`` (used by
    YOLO9's ``ADown`` blocks) hits a slow scalar HVX kernel — especially in W8A16
    mode — whereas an equivalent constant-``0.25`` depthwise 2x2 ``Conv`` maps
    onto the fast HTP convolution engine with zero mathematical error (``0.25``
    is exact in FP32, FP16, and INT8).
    """
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(_is_stride1_2x2_avgpool(n) for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    try:
        inferred = shape_inference.infer_shapes(model)
    except (ValueError, RuntimeError, TypeError, AttributeError, IndexError) as exc:
        logger.debug("Skipping stride-1 AvgPool rewrite (shape inference failed: %s)", exc)
        return 0

    shapes: dict[str, list[int]] = {}
    for vi in (
        list(inferred.graph.value_info)
        + list(inferred.graph.input)
        + list(inferred.graph.output)
    ):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

    used_names = (
        {init.name for init in model.graph.initializer}
        | {inp.name for inp in model.graph.input}
        | {out.name for out in model.graph.output}
        | {n for node in model.graph.node for n in (*node.input, *node.output)}
    )

    replaced = 0
    new_nodes = []
    for node in model.graph.node:
        if _is_stride1_2x2_avgpool(node):
            in_shape = shapes.get(node.input[0])
            if in_shape and len(in_shape) == 4 and in_shape[1] > 0:
                channels = int(in_shape[1])
                base = f"{node.name or 'avgpool'}_qnn_dwconv_w_{replaced}"
                w_name = base
                suffix = 0
                while w_name in used_names:
                    suffix += 1
                    w_name = f"{base}_{suffix}"
                used_names.add(w_name)
                weight = np.full((channels, 1, 2, 2), 0.25, dtype=np.float32)
                model.graph.initializer.append(numpy_helper.from_array(weight, name=w_name))
                new_nodes.append(
                    helper.make_node(
                        "Conv",
                        inputs=[node.input[0], w_name],
                        outputs=list(node.output),
                        name=f"{node.name}_qnn_dwconv" if node.name else f"qnn_dwconv_{replaced}",
                        kernel_shape=[2, 2],
                        strides=[1, 1],
                        pads=[0, 0, 0, 0],
                        group=channels,
                    )
                )
                replaced += 1
                continue
        new_nodes.append(node)

    if replaced == 0:
        return 0

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Rewrote %d stride-1 2x2 AveragePool node(s) to depthwise Conv for Hexagon HTP",
        replaced,
    )
    return replaced


def _is_dilated_conv_candidate(node: Any) -> bool:
    if node.op_type != "Conv" or len(node.input) < 2 or len(node.output) != 1:
        return False
    attrs = {a.name: a for a in node.attribute}
    dils = list(attrs["dilations"].ints) if "dilations" in attrs else [1, 1]
    if len(dils) != 2 or max(dils) <= 1:
        return False
    strides = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
    if strides != [1, 1]:
        return False
    auto_pad = attrs["auto_pad"].s.decode("utf-8") if "auto_pad" in attrs else "NOTSET"
    return auto_pad in ("", "NOTSET")


def _rewrite_degenerate_dilated_conv_to_1x1(onnx_path: str) -> int:
    """Fold degenerate dilated 2D ``Conv`` nodes into exact ``1x1`` ``Conv`` nodes.

    When a stride-1 odd-kernel dilated convolution has ``dilation >= input_dim``
    and symmetric zero-padding ``pad == (k // 2) * dilation``, every non-center
    tap falls strictly outside the feature map (on zero padding) for every output
    pixel. Folding such nodes (for example, DeepLabv3's ``dilation=36`` ASPP
    branch on a ``33x33`` feature map) to their center-tap ``1x1`` convolution
    is mathematically identical while avoiding an ultra-slow large-dilation
    Hexagon HTP kernel.
    """
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(_is_dilated_conv_candidate(n) for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    try:
        inferred = shape_inference.infer_shapes(model)
    except (ValueError, RuntimeError, TypeError, AttributeError, IndexError) as exc:
        logger.debug("Skipping dilated Conv rewrite (shape inference failed: %s)", exc)
        return 0

    shapes: dict[str, list[int]] = {}
    for vi in (
        list(inferred.graph.value_info)
        + list(inferred.graph.input)
        + list(inferred.graph.output)
    ):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

    initializers = {init.name: init for init in model.graph.initializer}
    input_ref_counts: dict[str, int] = {}
    for node in model.graph.node:
        for inp in node.input:
            input_ref_counts[inp] = input_ref_counts.get(inp, 0) + 1

    graph_input_names = {inp.name for inp in model.graph.input}
    used_names = (
        set(initializers)
        | graph_input_names
        | {out.name for out in model.graph.output}
        | {n for node in model.graph.node for n in (*node.input, *node.output)}
    )

    replaced = 0
    for node in model.graph.node:
        if not _is_dilated_conv_candidate(node):
            continue
        in_shape = shapes.get(node.input[0])
        w_name = node.input[1]
        if not in_shape or len(in_shape) != 4 or in_shape[2] <= 0 or in_shape[3] <= 0:
            continue
        if w_name not in initializers:
            continue

        weight = numpy_helper.to_array(initializers[w_name])
        if weight.ndim != 4:
            continue
        kh, kw = int(weight.shape[2]), int(weight.shape[3])
        if (kh == 1 and kw == 1) or kh % 2 == 0 or kw % 2 == 0:
            continue

        attrs = {a.name: a for a in node.attribute}
        dils = list(attrs["dilations"].ints) if "dilations" in attrs else [1, 1]
        pads = list(attrs["pads"].ints) if "pads" in attrs else [0, 0, 0, 0]
        if len(pads) != 4:
            continue

        h, w = int(in_shape[2]), int(in_shape[3])
        ch, cw = kh // 2, kw // 2
        h_ok = (pads[0] == 0 and pads[2] == 0) if kh == 1 else (
            dils[0] >= h and pads[0] == ch * dils[0] and pads[2] == ch * dils[0]
        )
        w_ok = (pads[1] == 0 and pads[3] == 0) if kw == 1 else (
            dils[1] >= w and pads[1] == cw * dils[1] and pads[3] == cw * dils[1]
        )
        if not (h_ok and w_ok):
            continue

        center_weight = np.ascontiguousarray(weight[:, :, ch : ch + 1, cw : cw + 1])
        if input_ref_counts.get(w_name, 0) == 1 and w_name not in graph_input_names:
            initializers[w_name].CopyFrom(
                numpy_helper.from_array(center_weight, name=w_name)
            )
        else:
            base = f"{w_name}_qnn_center1x1"
            new_w_name = base
            suffix = 0
            while new_w_name in used_names:
                suffix += 1
                new_w_name = f"{base}_{suffix}"
            used_names.add(new_w_name)
            new_init = numpy_helper.from_array(center_weight, name=new_w_name)
            model.graph.initializer.append(new_init)
            initializers[new_w_name] = new_init
            node.input[1] = new_w_name

        updated_attrs = []
        seen = set()
        for attr in node.attribute:
            if attr.name == "dilations":
                updated_attrs.append(helper.make_attribute("dilations", [1, 1]))
                seen.add("dilations")
            elif attr.name == "pads":
                updated_attrs.append(helper.make_attribute("pads", [0, 0, 0, 0]))
                seen.add("pads")
            elif attr.name == "kernel_shape":
                updated_attrs.append(helper.make_attribute("kernel_shape", [1, 1]))
                seen.add("kernel_shape")
            else:
                updated_attrs.append(attr)
        if "kernel_shape" not in seen:
            updated_attrs.append(helper.make_attribute("kernel_shape", [1, 1]))
        del node.attribute[:]
        node.attribute.extend(updated_attrs)
        replaced += 1

    if replaced == 0:
        return 0

    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Folded %d degenerate dilated Conv node(s) to 1x1 Conv for Hexagon HTP",
        replaced,
    )
    return replaced


def _rewrite_stack_reduce_sum_to_add(onnx_path: str) -> int:
    """Fold ``Unsqueeze -> Concat -> ReduceSum`` stacks into exact ``Add`` chains.

    Models such as EfficientDet's BiFPN fuse 2-3 feature maps via
    ``torch.stack(xs, dim=-1).sum(dim=-1)``, which exports as rank-5
    ``Unsqueeze -> Concat(axis=a) -> ReduceSum(axes=[a], keepdims=0)``. Hexagon
    HTP executes rank-5 ``ReduceSum`` far slower than 4D elementwise ``Add``.
    Replacing each matched stack with ``k - 1`` binary ``Add`` nodes is
    bit-exact (``0.0`` max abs diff) and keeps tensors 4D throughout.
    """
    import onnx
    from onnx import helper, numpy_helper

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(n.op_type == "ReduceSum" for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    init_arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    const_arrays: dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value":
                    const_arrays[node.output[0]] = numpy_helper.to_array(attr.t)

    def _int_axes_const(name: str) -> list[int] | None:
        arr = init_arrays.get(name)
        if arr is None:
            arr = const_arrays.get(name)
        if arr is None or arr.dtype.kind not in ("i", "u"):
            return None
        return [int(v) for v in arr.ravel()]

    by_out = {o: n for n in model.graph.node for o in n.output}
    graph_inputs = {inp.name for inp in model.graph.input}
    graph_outputs = {out.name for out in model.graph.output}
    consumer_cnt: dict[str, int] = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                consumer_cnt[inp] = consumer_cnt.get(inp, 0) + 1

    used_names = (
        set(init_arrays)
        | graph_inputs
        | graph_outputs
        | {n for node in model.graph.node for n in (*node.input, *node.output)}
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    remove_ids: set[int] = set()
    replace_map: dict[int, list[Any]] = {}
    candidate_dead_axes: set[str] = set()
    replaced = 0

    for node in model.graph.node:
        if node.op_type != "ReduceSum" or len(node.input) < 1 or len(node.output) != 1:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if int(attrs.get("keepdims", 1)) != 0:
            continue
        axes = attrs.get("axes")
        if axes is not None:
            axes = [int(v) for v in axes]
        elif len(node.input) >= 2 and node.input[1]:
            axes = _int_axes_const(node.input[1])
        if not axes or len(axes) != 1:
            continue
        r_axis = axes[0]

        cat_out = node.input[0]
        cat = by_out.get(cat_out)
        if (
            cat is None
            or cat.op_type != "Concat"
            or cat_out in graph_outputs
            or consumer_cnt.get(cat_out, 0) != 1
            or len(cat.input) < 2
        ):
            continue
        cat_attrs = {a.name: helper.get_attribute_value(a) for a in cat.attribute}
        if int(cat_attrs.get("axis", 0)) != r_axis:
            continue

        terms: list[str] = []
        unsqueezes: list[Any] = []
        ok = True
        for ci in cat.input:
            u = by_out.get(ci)
            if u is None or u.op_type != "Unsqueeze" or len(u.input) < 1 or not u.input[0]:
                ok = False
                break
            u_attrs = {a.name: helper.get_attribute_value(a) for a in u.attribute}
            u_axes = u_attrs.get("axes")
            if u_axes is not None:
                u_axes = [int(v) for v in u_axes]
            elif len(u.input) >= 2 and u.input[1]:
                u_axes = _int_axes_const(u.input[1])
            if u_axes != [r_axis]:
                ok = False
                break
            terms.append(u.input[0])
            unsqueezes.append(u)
        if not ok:
            continue

        add_nodes = []
        acc = terms[0]
        base = node.name or f"qnn_stack_sum_{replaced}"
        for step, term in enumerate(terms[1:]):
            is_last = step == len(terms) - 2
            out_name = node.output[0] if is_last else _fresh(f"{base}_add_{step}")
            add_nodes.append(
                helper.make_node(
                    "Add",
                    inputs=[acc, term],
                    outputs=[out_name],
                    name=_fresh(f"{base}_add_{step}_node"),
                )
            )
            acc = out_name

        replace_map[id(node)] = add_nodes
        remove_ids.add(id(cat))
        if len(node.input) >= 2 and node.input[1]:
            ax_name = node.input[1]
            consumer_cnt[ax_name] = consumer_cnt.get(ax_name, 1) - 1
            if consumer_cnt[ax_name] == 0:
                candidate_dead_axes.add(ax_name)
        for u in unsqueezes:
            u_out = u.output[0]
            consumer_cnt[u_out] = consumer_cnt.get(u_out, 1) - 1
            if consumer_cnt[u_out] == 0 and u_out not in graph_outputs:
                remove_ids.add(id(u))
                if len(u.input) >= 2 and u.input[1]:
                    u_ax = u.input[1]
                    consumer_cnt[u_ax] = consumer_cnt.get(u_ax, 1) - 1
                    if consumer_cnt[u_ax] == 0:
                        candidate_dead_axes.add(u_ax)
        replaced += 1

    if replaced == 0:
        return 0

    for ax_name in candidate_dead_axes:
        if ax_name in graph_inputs or ax_name in graph_outputs:
            continue
        ax_node = by_out.get(ax_name)
        if ax_node is not None and ax_node.op_type == "Constant":
            remove_ids.add(id(ax_node))

    new_nodes = []
    for node in model.graph.node:
        if id(node) in remove_ids:
            continue
        if id(node) in replace_map:
            new_nodes.extend(replace_map[id(node)])
        else:
            new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    live_inputs = {inp for node in model.graph.node for inp in node.input if inp}
    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name not in candidate_dead_axes
        or init.name in live_inputs
        or init.name in graph_inputs
        or init.name in graph_outputs
    ]
    if len(kept_inits) != len(model.graph.initializer):
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)

    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Folded %d Unsqueeze+Concat+ReduceSum stack(s) to 4D Add chains for Hexagon HTP",
        replaced,
    )
    return replaced


def _split_reducesum_keepdims0(onnx_path: str) -> int:
    """Rewrite ``ReduceSum(keepdims=0)`` as ``ReduceSum(keepdims=1) -> Squeeze``.

    At W8A16 Hexagon HTP v68 (QCS6490 class) computes a rank-dropping
    16-bit ``ReduceSum`` over the last axis wrongly: a ``Softmax -> Mul ->
    ReduceSum`` distribution integral (PicoDet / EC DFL heads) reaches cosine
    0.78 against CPU on v68 while v79 and every other reduce op (ReduceMean,
    ReduceMax, keepdims=1) stay exact. Keeping the reduced axis and squeezing
    it afterwards is the same computation (bit-exact in FP32) and compiles
    correctly on both targets. Only ReduceSum nodes with an explicit ``axes``
    input are rewritten (opset 13+); full reductions are left as is.
    """
    import onnx
    from onnx import helper

    model = onnx.load(onnx_path)
    graph = model.graph
    new_nodes = []
    rewritten = 0
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if (
            node.op_type != "ReduceSum"
            or node.domain not in ("", "ai.onnx")
            or int(attrs.get("keepdims", 1)) != 0
            or len(node.input) < 2
            or not node.input[1]
        ):
            new_nodes.append(node)
            continue
        kept_name = f"{node.output[0]}__keepdims"
        reduce = helper.make_node(
            "ReduceSum",
            list(node.input),
            [kept_name],
            name=f"{node.name or node.output[0]}__keepdims",
            keepdims=1,
            noop_with_empty_axes=int(attrs.get("noop_with_empty_axes", 0)),
        )
        squeeze = helper.make_node(
            "Squeeze",
            [kept_name, node.input[1]],
            [node.output[0]],
            name=f"{node.name or node.output[0]}__squeeze",
        )
        new_nodes.extend([reduce, squeeze])
        rewritten += 1
    if not rewritten:
        return 0
    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Split %d ReduceSum(keepdims=0) node(s) into ReduceSum + Squeeze for HTP v68",
        rewritten,
    )
    return rewritten


def _strip_identity_nodes(onnx_path: str) -> int:
    """Remove redundant ``Identity`` nodes that do not define a graph output.

    Un-simplified TorchScript ONNX exports occasionally leave ``Identity`` nodes
    referencing ``Conv`` bias initializers (e.g., in ``fomo``, ``l2cs``, and
    ``teed``), which both bloat the graph and trigger AIMET's shared-bias-scale
    error during W8A16 quantization. Rewiring non-output ``Identity`` nodes is
    bit-exact (``0.00e+00`` diff).
    """
    import onnx

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(n.op_type == "Identity" for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    graph_outputs = {o.name for o in model.graph.output}
    remap: dict[str, str] = {}
    kept_nodes = []
    removed = 0

    for node in model.graph.node:
        if (
            node.op_type == "Identity"
            and len(node.input) == 1
            and len(node.output) == 1
            and node.input[0]
            and node.output[0] not in graph_outputs
        ):
            src = node.input[0]
            while src in remap:
                src = remap[src]
            remap[node.output[0]] = src
            removed += 1
        else:
            kept_nodes.append(node)

    if removed == 0:
        return 0

    for node in kept_nodes:
        for idx, inp in enumerate(node.input):
            if inp in remap:
                node.input[idx] = remap[inp]

    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info("Stripped %d redundant Identity node(s) from ONNX graph", removed)
    return removed


def _onnx_constant_array(
    name: str, inits: dict[str, Any], const_nodes: dict[str, Any]
) -> np.ndarray | None:
    """Return the value of an initializer or ``Constant`` output, else ``None``."""
    from onnx import numpy_helper

    if name in inits:
        return numpy_helper.to_array(inits[name])
    node = const_nodes.get(name)
    if node is None:
        return None
    if node.op_type != "Constant":
        return None
    for attr in node.attribute:
        if attr.name == "value":
            return numpy_helper.to_array(attr.t)
        if attr.name == "value_float":
            return np.asarray(attr.f, dtype=np.float32)
        if attr.name == "value_floats":
            return np.asarray(attr.floats, dtype=np.float32)
        if attr.name == "value_ints":
            return np.asarray(attr.ints, dtype=np.int64)
    return None


def _eval_constant_subgraph(
    model_proto: Any,
    name: str,
    *,
    max_nodes: int = 64,
    static_shapes: dict[str, list[int]] | None = None,
) -> np.ndarray | None:
    """Evaluate ``name`` when it depends only on initializers and ``Constant`` nodes.

    Un-simplified exports leave small constant chains (``Constant -> Reshape ->
    Cast``) in front of shape-like inputs such as ``Pad`` pads. ``Shape`` of a
    tensor listed in ``static_shapes`` counts as a constant. Returns ``None``
    when the tensor depends on a graph input or the chain is larger than
    ``max_nodes``.
    """
    import onnx
    import onnxruntime as ort

    graph = model_proto.graph
    producers = {o: n for n in graph.node for o in n.output if o}
    inits = {i.name: i for i in graph.initializer}
    graph_inputs = {i.name for i in graph.input} - set(inits)
    needed: list[Any] = []
    seen: set[str] = set()
    stack = [name]
    while stack:
        cur = stack.pop()
        if cur in seen or cur in inits or not cur:
            continue
        seen.add(cur)
        if cur in graph_inputs:
            return None
        node = producers.get(cur)
        if node is None:
            return None
        if (
            node.op_type == "Shape"
            and static_shapes is not None
            and node.input[0] in static_shapes
        ):
            attrs = {a.name: a.i for a in node.attribute}
            dims = static_shapes[node.input[0]]
            start = attrs.get("start", 0)
            end = attrs.get("end", len(dims))
            node = onnx.helper.make_node(
                "Constant",
                [],
                [cur],
                value=onnx.numpy_helper.from_array(
                    np.asarray(dims[start:end], dtype=np.int64)
                ),
            )
            needed.append(node)
            continue
        if node not in needed:
            needed.append(node)
            if len(needed) > max_nodes:
                return None
        stack.extend(node.input)
    order = {o: i for i, n in enumerate(graph.node) for o in n.output}
    needed.sort(key=lambda n: order.get(n.output[0], -1))
    used_inits = [
        inits[i] for n in needed for i in n.input if i in inits
    ]
    sub = onnx.helper.make_graph(
        needed,
        "const_eval",
        [],
        [onnx.ValueInfoProto(name=name)],
        initializer=list({i.name: i for i in used_inits}.values()),
    )
    try:
        model = onnx.helper.make_model(sub, opset_imports=list(model_proto.opset_import))
        model.ir_version = model_proto.ir_version
        sess = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        return np.asarray(sess.run(None, {})[0])
    except Exception as exc:  # noqa: BLE001 - any failure means "not foldable"
        logger.debug("Constant sub-graph for %s is not evaluable (%s)", name, exc)
        return None


# A Pad value at or below the lowest finite FP16 number acts as -inf for a
# following MaxPool (no real activation is smaller), and is the sentinel that
# "same-size" stride-1 max-pools (Darknet yolov2/yolov3-tiny) pad with.
_MAXPOOL_PAD_SENTINEL = -float(np.finfo(np.float16).max)


def _fold_neg_inf_pad_into_maxpool(onnx_path: str) -> int:
    """Fold ``Pad(constant, value <= -65504) -> MaxPool`` into MaxPool ``pads``.

    ONNX ``MaxPool`` ignores padded cells, so a constant pad with a ``-inf``
    (or dtype-minimum) value in front of it is exactly MaxPool's own padding.
    Left as a separate ``Pad``, that sentinel becomes part of the tensor W8A16
    calibrates: Darknet tiny models pad with ``finfo(float32).min`` and the
    padded tensor gets the range ``[-3.4e38, max]``, so every activation after
    it quantizes to zero (yolov2/yolov3-tiny: 0 detections). Folding removes the
    sentinel from the graph. Only folds when every consumer of the ``Pad``
    output is a ``MaxPool`` with explicit (``NOTSET``) padding and
    ``ceil_mode=0``, the pad touches spatial axes only, and each resulting pad
    stays smaller than the kernel (the ONNX Runtime pool constraint).
    """
    import onnx

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(n.op_type == "Pad" for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    const_nodes = {
        n.output[0]: n for n in graph.node if n.op_type == "Constant" and n.output
    }
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    graph_outputs = {o.name for o in graph.output}

    def _attr(node: Any, name: str, default: Any) -> Any:
        for attr in node.attribute:
            if attr.name == name:
                return onnx.helper.get_attribute_value(attr)
        return default

    removed: set[int] = set()
    folded = 0
    for node in graph.node:
        if node.op_type != "Pad" or len(node.input) < 2:
            continue
        mode = _attr(node, "mode", b"constant")
        if isinstance(mode, bytes):
            mode = mode.decode()
        if mode != "constant" or (len(node.input) > 3 and node.input[3]):
            continue
        pads = _onnx_constant_array(node.input[1], inits, const_nodes)
        if pads is None:
            pads = _eval_constant_subgraph(model, node.input[1])
        if pads is None or pads.ndim != 1 or pads.size % 2 or pads.size < 6:
            continue
        if len(node.input) < 3 or not node.input[2]:
            continue
        value = _onnx_constant_array(node.input[2], inits, const_nodes)
        if value is None:
            value = _eval_constant_subgraph(model, node.input[2])
        if value is None or value.size != 1:
            continue
        if float(np.asarray(value, dtype=np.float64).reshape(())) > _MAXPOOL_PAD_SENTINEL:
            continue
        rank = pads.size // 2
        begin, end = [int(v) for v in pads[:rank]], [int(v) for v in pads[rank:]]
        if any(v < 0 for v in begin + end) or any(begin[:2]) or any(end[:2]):
            continue
        out = node.output[0]
        users = consumers.get(out, [])
        if not users or out in graph_outputs:
            continue
        ok = True
        for user in users:
            auto_pad = _attr(user, "auto_pad", b"NOTSET")
            if isinstance(auto_pad, bytes):
                auto_pad = auto_pad.decode()
            kernel = list(_attr(user, "kernel_shape", []))
            old = list(_attr(user, "pads", [0] * (2 * (rank - 2))))
            if (
                user.op_type != "MaxPool"
                or auto_pad != "NOTSET"
                or int(_attr(user, "ceil_mode", 0)) != 0
                or len(kernel) != rank - 2
                or len(old) != 2 * (rank - 2)
                or len(user.output) != 1
            ):
                ok = False
                break
            spatial = rank - 2
            new = [old[i] + begin[2 + i] for i in range(spatial)] + [
                old[spatial + i] + end[2 + i] for i in range(spatial)
            ]
            if any(new[i] >= kernel[i] or new[spatial + i] >= kernel[i] for i in range(spatial)):
                ok = False
                break
        if not ok:
            continue
        spatial = rank - 2
        for user in users:
            old = list(_attr(user, "pads", [0] * (2 * spatial)))
            new = [old[i] + begin[2 + i] for i in range(spatial)] + [
                old[spatial + i] + end[2 + i] for i in range(spatial)
            ]
            kept = [a for a in user.attribute if a.name != "pads"]
            del user.attribute[:]
            user.attribute.extend(kept)
            user.attribute.append(onnx.helper.make_attribute("pads", new))
            user.input[0] = node.input[0]
        removed.add(id(node))
        folded += 1

    if not folded:
        return 0
    kept_nodes = [n for n in graph.node if id(n) not in removed]
    del graph.node[:]
    graph.node.extend(kept_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info("Folded %d -inf Pad node(s) into MaxPool padding", folded)
    return folded


def _strip_identity_resize(onnx_path: str) -> int:
    """Remove ``Resize`` nodes whose static output shape equals their input shape.

    A same-size ``Resize`` samples every output pixel exactly at a source pixel
    centre, so for any interpolation mode (nearest / linear / cubic, without
    antialias) and any coordinate mode except ``tf_crop_and_resize`` it is the
    identity. Models that resize the input to a patch-size multiple (MoGe-2 /
    MoGe-3 DINOv2 encoders) emit one when the export canvas is already a
    multiple; HTP v68 rejects that Resize at W8A16, so the whole graph fails to
    compile there. Outputs that are graph outputs are kept.
    """
    import onnx

    probe = onnx.load(onnx_path, load_external_data=False)
    if not any(n.op_type == "Resize" for n in probe.graph.node):
        return 0

    model = onnx.load(onnx_path)
    graph = model.graph
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001 - shape inference failure means "leave as is"
        return 0
    shapes: dict[str, list[int]] = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(
        inferred.graph.output
    ):
        dims = vi.type.tensor_type.shape.dim
        if dims and all(d.dim_value > 0 for d in dims):
            shapes[vi.name] = [int(d.dim_value) for d in dims]
    inits = {i.name: i for i in graph.initializer}
    const_nodes = {
        n.output[0]: n for n in graph.node if n.op_type == "Constant" and n.output
    }
    graph_outputs = {o.name for o in graph.output}

    def _value(name: str) -> np.ndarray | None:
        if not name:
            return None
        arr = _onnx_constant_array(name, inits, const_nodes)
        if arr is not None:
            return arr
        return _eval_constant_subgraph(model, name, static_shapes=shapes)

    remap: dict[str, str] = {}
    kept = []
    for node in graph.node:
        if node.op_type != "Resize" or node.output[0] in graph_outputs:
            kept.append(node)
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        ctm = attrs.get("coordinate_transformation_mode", b"half_pixel")
        ctm = ctm.decode() if isinstance(ctm, bytes) else str(ctm)
        in_shape = shapes.get(node.input[0])
        identity = False
        if (
            ctm != "tf_crop_and_resize"
            and not int(attrs.get("antialias", 0))
            and "axes" not in attrs
        ):
            sizes = _value(node.input[3]) if len(node.input) > 3 else None
            scales = _value(node.input[2]) if len(node.input) > 2 else None
            if sizes is not None and sizes.size:
                identity = in_shape is not None and [
                    int(v) for v in sizes.ravel()
                ] == in_shape
            elif scales is not None and scales.size:
                identity = bool(np.all(np.asarray(scales, dtype=np.float64) == 1.0))
        if identity:
            src = node.input[0]
            while src in remap:
                src = remap[src]
            remap[node.output[0]] = src
        else:
            kept.append(node)

    if not remap:
        return 0
    for node in kept:
        for idx, inp in enumerate(node.input):
            if inp in remap:
                node.input[idx] = remap[inp]
    del graph.node[:]
    graph.node.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info("Removed %d identity (same-size) Resize node(s)", len(remap))
    return len(remap)


def _fold_conv_relu_affine_to_clip(onnx_path: str) -> int:
    """Fold ``Conv -> Relu -> [Mul(s >= 0)] -> [Add(c)]`` into ``Conv -> Clip``.

    HGNetv2 backbones (used by ``dfine``, ``deim``, ``deimv2``, ``rtdetr``,
    ``rtdetrv2``, ``riodetrv2``, and ``rtdetrv4``) append a scalar
    ``LearnableAffineBlock`` (``s * x + c``) after every ``Conv -> BN -> ReLU``.
    On Qualcomm Hexagon HTP, the trailing elementwise ``Mul`` and ``Add`` cannot
    fuse with ``Conv + ReLU`` and spend substantial HVX bandwidth on high-res
    feature maps. For any finite scalar ``s >= 0`` and finite scalar ``c``:

    ``s * ReLU(W * x + b) + c == Clip((s * W) * x + (s * b + c), min=c)``

    This fold is algebraically exact, eliminates up to 60 elementwise ops per
    HGNetv2 backbone, and cuts real-silicon ``LibreRTDETRv2n-obb`` latency on
    Galaxy S25 from ``13.41 ms`` to ``10.78 ms`` (-19.6%) with -20% peak RAM.
    """
    import onnx
    from onnx import numpy_helper

    probe = onnx.load(onnx_path, load_external_data=False)
    op_types = {n.op_type for n in probe.graph.node}
    if "Conv" not in op_types or "Relu" not in op_types or not ({"Mul", "Add"} & op_types):
        return 0

    model = onnx.load(onnx_path)
    inits = {init.name: init for init in model.graph.initializer}
    init_arrays: dict[str, np.ndarray] = {
        name: numpy_helper.to_array(init) for name, init in inits.items()
    }
    by_out = {n.output[0]: n for n in model.graph.node if n.output}
    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    graph_inputs = {inp.name for inp in model.graph.input}
    graph_outputs = {out.name for out in model.graph.output}
    used_names = (
        set(inits)
        | graph_inputs
        | graph_outputs
        | {o for n in model.graph.node for o in n.output if o}
    )

    def _fresh_name(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    def _const_scalar(name: str) -> float | None:
        if name in init_arrays:
            arr = init_arrays[name]
        else:
            cnode = by_out.get(name)
            if cnode is None or cnode.op_type != "Constant":
                return None
            val_attr = next((a for a in cnode.attribute if a.name == "value"), None)
            if val_attr is None:
                return None
            arr = numpy_helper.to_array(val_attr.t)
        if arr.size != 1 or not np.issubdtype(arr.dtype, np.floating):
            return None
        val = float(arr.ravel()[0])
        return val if np.isfinite(val) else None

    default_opset = next(
        (imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")),
        13,
    )
    can_use_clip_input = default_opset >= 11

    remove_ids: set[int] = set()
    candidate_dead_consts: set[str] = set()
    folded = 0

    for relu in list(model.graph.node):
        if relu.op_type != "Relu" or len(relu.input) != 1 or len(relu.output) != 1:
            continue
        conv_out = relu.input[0]
        relu_out = relu.output[0]
        if conv_out in graph_outputs or len(consumers.get(conv_out, [])) != 1:
            continue
        conv = by_out.get(conv_out)
        if conv is None or conv.op_type != "Conv" or len(conv.input) < 2:
            continue
        w_name = conv.input[1]
        if (
            w_name not in init_arrays
            or len(consumers.get(w_name, [])) != 1
            or init_arrays[w_name].dtype not in (np.float32, np.float16)
        ):
            continue
        has_bias = len(conv.input) >= 3 and bool(conv.input[2])
        b_name = conv.input[2] if has_bias else None
        if has_bias and (
            b_name not in init_arrays
            or len(consumers.get(b_name, [])) != 1
            or init_arrays[b_name].dtype not in (np.float32, np.float16)
        ):
            continue

        mul_node = None
        scale_val: float | None = None
        scale_const_name: str | None = None
        tail_out = relu_out

        if tail_out not in graph_outputs and len(consumers.get(tail_out, [])) == 1:
            cand = consumers[tail_out][0]
            if cand.op_type == "Mul" and len(cand.input) == 2 and len(cand.output) == 1:
                other = cand.input[1] if cand.input[0] == tail_out else cand.input[0]
                s_val = _const_scalar(other)
                if s_val is not None and s_val >= 0.0:
                    mul_node = cand
                    scale_val = s_val
                    scale_const_name = other
                    tail_out = cand.output[0]

        add_node = None
        bias_val: float | None = None
        bias_const_name: str | None = None
        if tail_out not in graph_outputs and len(consumers.get(tail_out, [])) == 1:
            cand = consumers[tail_out][0]
            if cand.op_type == "Add" and len(cand.input) == 2 and len(cand.output) == 1:
                other = cand.input[1] if cand.input[0] == tail_out else cand.input[0]
                c_val = _const_scalar(other)
                if c_val is not None and (c_val == 0.0 or can_use_clip_input):
                    add_node = cand
                    bias_val = c_val
                    bias_const_name = other
                    tail_out = cand.output[0]

        if mul_node is None and add_node is None:
            continue

        w_arr = init_arrays[w_name]
        w_dtype = w_arr.dtype
        if scale_val is not None:
            w_arr = (w_arr.astype(np.float64) * scale_val).astype(w_dtype)
            inits[w_name].CopyFrom(numpy_helper.from_array(w_arr, name=w_name))
            init_arrays[w_name] = w_arr
            if b_name is not None:
                b_arr = (init_arrays[b_name].astype(np.float64) * scale_val).astype(
                    init_arrays[b_name].dtype
                )
                inits[b_name].CopyFrom(numpy_helper.from_array(b_arr, name=b_name))
                init_arrays[b_name] = b_arr
            remove_ids.add(id(mul_node))
            if scale_const_name is not None:
                candidate_dead_consts.add(scale_const_name)

        if add_node is not None and bias_val is not None:
            if bias_val != 0.0:
                if b_name is not None:
                    b_arr = (init_arrays[b_name].astype(np.float64) + bias_val).astype(
                        init_arrays[b_name].dtype
                    )
                    inits[b_name].CopyFrom(numpy_helper.from_array(b_arr, name=b_name))
                    init_arrays[b_name] = b_arr
                else:
                    new_b_name = _fresh_name(f"{conv.name or 'conv'}_affine_bias")
                    b_arr = np.full((w_arr.shape[0],), bias_val, dtype=w_dtype)
                    new_b = numpy_helper.from_array(b_arr, name=new_b_name)
                    model.graph.initializer.append(new_b)
                    inits[new_b_name] = new_b
                    init_arrays[new_b_name] = b_arr
                    if len(conv.input) >= 3:
                        conv.input[2] = new_b_name
                    else:
                        conv.input.append(new_b_name)
                    b_name = new_b_name

                min_name = _fresh_name(f"{relu.name or 'relu'}_clip_min")
                min_init = numpy_helper.from_array(
                    np.array(bias_val, dtype=w_dtype), name=min_name
                )
                model.graph.initializer.append(min_init)
                inits[min_name] = min_init
                relu.op_type = "Clip"
                relu.input.append(min_name)
            remove_ids.add(id(add_node))
            if bias_const_name is not None:
                candidate_dead_consts.add(bias_const_name)

        relu.output[0] = tail_out
        folded += 1

    if folded == 0:
        return 0

    new_nodes = [n for n in model.graph.node if id(n) not in remove_ids]
    live_inputs = {inp for n in new_nodes for inp in n.input if inp}
    pruned_nodes = [
        n
        for n in new_nodes
        if not (
            n.op_type == "Constant"
            and len(n.output) == 1
            and n.output[0] in candidate_dead_consts
            and n.output[0] not in live_inputs
            and n.output[0] not in graph_outputs
        )
    ]
    del model.graph.node[:]
    model.graph.node.extend(pruned_nodes)

    live_inputs = {inp for n in model.graph.node for inp in n.input if inp}
    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name not in candidate_dead_consts
        or init.name in live_inputs
        or init.name in graph_inputs
        or init.name in graph_outputs
    ]
    if len(kept_inits) != len(model.graph.initializer):
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)

    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Folded %d Conv+ReLU scalar affine block(s) into Conv+Clip for Hexagon HTP",
        folded,
    )
    return folded


def _fold_1x1_depthwise_conv_to_mul_add(onnx_path: str) -> int:
    """Fold degenerate ``1x1`` depthwise ``Conv`` nodes into exact ``Mul`` (+ ``Add``).

    A ``1x1`` depthwise convolution (``group == C``, ``kernel_shape == [1, 1]``,
    ``strides == [1, 1]``, ``pads == [0, 0, 0, 0]``, ``dilations == [1, 1]``)
    is mathematically identical to per-channel broadcast multiplication plus
    optional bias addition (``0.0`` max abs diff). On Qualcomm Hexagon HTP
    W8A16, ``1x1`` depthwise ``Conv`` (for example, ZipDepth's strip-pooling
    ``gate_conv``) hits a slow fallback kernel (~77 ms HVX time for a single
    op), whereas elementwise ``Mul`` + ``Add`` executes in sub-millisecond time.
    """
    import onnx
    from onnx import helper, numpy_helper

    probe = onnx.load(onnx_path, load_external_data=False)
    has_candidate = False
    for n in probe.graph.node:
        if n.op_type == "Conv" and len(n.input) in (2, 3) and len(n.output) == 1:
            attrs = {a.name: a for a in n.attribute}
            grp = attrs["group"].i if "group" in attrs else 1
            if grp > 1:
                has_candidate = True
                break
    if not has_candidate:
        return 0

    model = onnx.load(onnx_path)
    init_arrays: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    graph_inputs = {inp.name for inp in model.graph.input}
    graph_outputs = {out.name for out in model.graph.output}
    used_names = (
        set(init_arrays)
        | graph_inputs
        | graph_outputs
        | {n for node in model.graph.node for n in (*node.input, *node.output) if n}
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    replaced = 0
    candidate_dead_inits: set[str] = set()
    new_nodes = []

    for node in model.graph.node:
        if node.op_type == "Conv" and len(node.input) in (2, 3) and len(node.output) == 1:
            attrs = {a.name: a for a in node.attribute}
            group = attrs["group"].i if "group" in attrs else 1
            strides = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
            pads = list(attrs["pads"].ints) if "pads" in attrs else [0, 0, 0, 0]
            dils = list(attrs["dilations"].ints) if "dilations" in attrs else [1, 1]
            auto_pad = (
                attrs["auto_pad"].s.decode("utf-8") if "auto_pad" in attrs else "NOTSET"
            )
            w_name = node.input[1]
            w_arr = init_arrays.get(w_name)
            has_bias = len(node.input) == 3 and bool(node.input[2])
            b_name = node.input[2] if has_bias else None
            b_arr = init_arrays.get(b_name) if b_name is not None else None

            if (
                group > 1
                and strides == [1, 1]
                and pads == [0, 0, 0, 0]
                and dils == [1, 1]
                and auto_pad in ("", "NOTSET")
                and w_arr is not None
                and w_arr.shape == (group, 1, 1, 1)
                and w_arr.dtype in (np.float32, np.float16)
                and (
                    not has_bias
                    or (
                        b_arr is not None
                        and b_arr.shape == (group,)
                        and b_arr.dtype == w_arr.dtype
                    )
                )
            ):
                stem = node.name or f"dw1x1_{replaced}"
                w_1c11_name = _fresh(f"{stem}_qnn_mul_w")
                w_1c11 = np.ascontiguousarray(w_arr.reshape(1, group, 1, 1))
                model.graph.initializer.append(
                    numpy_helper.from_array(w_1c11, name=w_1c11_name)
                )
                candidate_dead_inits.add(w_name)

                if has_bias and b_arr is not None and b_name is not None:
                    mul_out = _fresh(f"{stem}_qnn_mul_out")
                    b_1c11_name = _fresh(f"{stem}_qnn_add_b")
                    b_1c11 = np.ascontiguousarray(b_arr.reshape(1, group, 1, 1))
                    model.graph.initializer.append(
                        numpy_helper.from_array(b_1c11, name=b_1c11_name)
                    )
                    candidate_dead_inits.add(b_name)
                    new_nodes.append(
                        helper.make_node(
                            "Mul",
                            inputs=[node.input[0], w_1c11_name],
                            outputs=[mul_out],
                            name=_fresh(f"{stem}_qnn_mul"),
                        )
                    )
                    new_nodes.append(
                        helper.make_node(
                            "Add",
                            inputs=[mul_out, b_1c11_name],
                            outputs=list(node.output),
                            name=_fresh(f"{stem}_qnn_add"),
                        )
                    )
                else:
                    new_nodes.append(
                        helper.make_node(
                            "Mul",
                            inputs=[node.input[0], w_1c11_name],
                            outputs=list(node.output),
                            name=_fresh(f"{stem}_qnn_mul"),
                        )
                    )
                replaced += 1
                continue
        new_nodes.append(node)

    if replaced == 0:
        return 0

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    live_inputs = {inp for n in model.graph.node for inp in n.input if inp}
    kept_inits = [
        init
        for init in model.graph.initializer
        if init.name not in candidate_dead_inits
        or init.name in live_inputs
        or init.name in graph_inputs
        or init.name in graph_outputs
    ]
    if len(kept_inits) != len(model.graph.initializer):
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)

    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Folded %d 1x1 depthwise Conv node(s) into elementwise Mul/Add for Hexagon HTP",
        replaced,
    )
    return replaced


def _parse_mask_einsum_order(equation: str) -> tuple[int, int] | None:
    """Return ``(me_idx, mf_idx)`` if ``equation`` is a 3D×4D mask dot product.

    Matches both ``bqc,bchw->bqhw`` (returns ``(0, 1)``) and
    ``bchw,bnc->bnhw`` (returns ``(1, 0)``) for any 5 distinct index symbols.
    """
    eq = "".join(equation.split())
    if "->" not in eq:
        return None
    lhs, rhs = eq.split("->", 1)
    parts = lhs.split(",")
    if len(parts) != 2 or len(rhs) != 4 or len(set(rhs)) != 4:
        return None
    b, q, h, w = rhs
    a0, a1 = parts
    # Case A: (b, q, c), (b, c, h, w) -> (b, q, h, w)
    if (
        len(a0) == 3
        and len(a1) == 4
        and a0[0] == b
        and a0[1] == q
        and a1[0] == b
        and a1[2] == h
        and a1[3] == w
        and a0[2] == a1[1]
        and a0[2] not in rhs
    ):
        return (0, 1)
    # Case B: (b, c, h, w), (b, q, c) -> (b, q, h, w)
    if (
        len(a0) == 4
        and len(a1) == 3
        and a0[0] == b
        and a0[2] == h
        and a0[3] == w
        and a1[0] == b
        and a1[1] == q
        and a0[1] == a1[2]
        and a0[1] not in rhs
    ):
        return (1, 0)
    return None


def _infer_tensor_shapes_via_ort(
    model: Any, tensor_names: Sequence[str]
) -> dict[str, list[int]]:
    """Probe static intermediate tensor shapes via a single ORT CPU pass.

    ONNX static ``shape_inference`` frequently drops intermediate shapes across
    deformable-attention / ``GridSample`` / ``Gather`` subgraphs (for example in
    D-FINE and RF-DETR segmentation decoders). When graph inputs are static, a
    single zero-input ``CPUExecutionProvider`` run recovers exact tensor shapes
    in milliseconds.
    """
    if not tensor_names:
        return {}
    try:
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
    except ImportError:
        return {}

    dtype_map = {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE: np.float64,
        TensorProto.INT64: np.int64,
        TensorProto.INT32: np.int32,
        TensorProto.UINT8: np.uint8,
        TensorProto.INT8: np.int8,
        TensorProto.BOOL: np.bool_,
    }
    init_names = {init.name for init in model.graph.initializer}
    feed: dict[str, np.ndarray] = {}
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        if not (
            inp.type.HasField("tensor_type")
            and inp.type.tensor_type.HasField("shape")
        ):
            return {}
        dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        if not dims or any(d <= 0 for d in dims):
            return {}
        np_dtype = dtype_map.get(inp.type.tensor_type.elem_type)
        if np_dtype is None:
            return {}
        feed[inp.name] = np.zeros(dims, dtype=np_dtype)

    if not feed:
        return {}

    try:
        probe_model = onnx.ModelProto()
        probe_model.CopyFrom(model)
        existing_outs = {o.name for o in probe_model.graph.output}
        targets = list(dict.fromkeys(tensor_names))
        for name in targets:
            if name not in existing_outs:
                probe_model.graph.output.append(
                    helper.make_empty_tensor_value_info(name)
                )
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = ort.InferenceSession(
            probe_model.SerializeToString(),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        outs = sess.run(targets, feed)
        return {
            name: [int(d) for d in np.asarray(val).shape]
            for name, val in zip(targets, outs)
        }
    except Exception as exc:  # noqa: BLE001 — best-effort fallback
        logger.debug("ORT shape probe failed during mask Einsum rewrite: %s", exc)
        return {}


def _rewrite_mask_einsum_to_nhwc_matmul(onnx_path: str) -> int:
    """Rewrite mask-dot ``Einsum`` (+ optional scalar ``Add`` / ``Sigmoid``) to NHWC ``MatMul``.

    Instance segmentation heads (``dfine-seg``, ``ec-seg``, ``rfdetr-seg``,
    ``gtr-seg``, ``loopdvr-seg``) compute ``bqc,bchw->bqhw`` (or
    ``bchw,bnc->bnhw``) mask logits, often followed by a scalar bias ``Add``
    and/or ``Sigmoid``. On Qualcomm Hexagon HTP, leaving the mask dot product
    and ``Sigmoid`` in NCHW ``[B, Q, H*W]`` layout forces layout conversion off
    NHWC feature maps and executes ``Sigmoid`` along a wide spatial axis.
    Rewriting to NHWC order ``MatMul([B, H*W, C], [B, C, Q]) -> [B, H*W, Q]``,
    running trailing scalar ``Add`` / ``Sigmoid`` over contiguous ``Q`` channels,
    and transposing back to ``[B, Q, H, W]`` is mathematically identical and cuts
    real-silicon ``LibreDFINEn-seg`` FP16 latency by 33% on Galaxy S25
    (``22.87 -> 15.35 ms``) and 36% on Arduino VENTUNO Q (``43.22 -> 27.80 ms``).
    """
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    probe = onnx.load(onnx_path, load_external_data=False)
    has_candidate = False
    for n in probe.graph.node:
        if n.op_type == "Einsum" and len(n.input) == 2 and len(n.output) == 1:
            eq = next(
                (a.s.decode("utf-8") for a in n.attribute if a.name == "equation"),
                "",
            )
            if _parse_mask_einsum_order(eq) is not None:
                has_candidate = True
                break
    if not has_candidate:
        return 0

    model = onnx.load(onnx_path)
    shapes: dict[str, list[int]] = {}
    try:
        inferred = shape_inference.infer_shapes(model)
        for vi in (
            list(inferred.graph.value_info)
            + list(inferred.graph.input)
            + list(inferred.graph.output)
        ):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    except (ValueError, RuntimeError, TypeError, AttributeError, IndexError) as exc:
        logger.debug("ONNX shape inference failed for mask Einsum rewrite: %s", exc)

    missing_tensors: list[str] = []
    for n in model.graph.node:
        if n.op_type == "Einsum" and len(n.input) == 2 and len(n.output) == 1:
            eq = next(
                (a.s.decode("utf-8") for a in n.attribute if a.name == "equation"),
                "",
            )
            order = _parse_mask_einsum_order(eq)
            if order is not None:
                me_idx, mf_idx = order
                for name, expected_rank in (
                    (n.input[me_idx], 3),
                    (n.input[mf_idx], 4),
                ):
                    sh = shapes.get(name)
                    if not (sh and len(sh) == expected_rank and all(d > 0 for d in sh)):
                        missing_tensors.append(name)
    if missing_tensors:
        shapes.update(_infer_tensor_shapes_via_ort(model, missing_tensors))

    init_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(init.dims) for init in model.graph.initializer
    }
    graph_inputs = {inp.name for inp in model.graph.input}
    graph_outputs = {out.name for out in model.graph.output}
    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    used_names = (
        set(init_shapes)
        | graph_inputs
        | graph_outputs
        | {n for node in model.graph.node for n in (*node.input, *node.output) if n}
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    def _is_scalar_init(name: str) -> bool:
        sh = init_shapes.get(name)
        return sh is not None and (sh == () or sh == (1,))

    replaced = 0
    skip_ids: set[int] = set()
    new_nodes = []
    for node in model.graph.node:
        if id(node) in skip_ids:
            continue
        if node.op_type == "Einsum" and len(node.input) == 2 and len(node.output) == 1:
            eq = next(
                (a.s.decode("utf-8") for a in node.attribute if a.name == "equation"),
                "",
            )
            order = _parse_mask_einsum_order(eq)
            if order is not None:
                me_idx, mf_idx = order
                me_name = node.input[me_idx]
                mf_name = node.input[mf_idx]
                me_sh = shapes.get(me_name)
                mf_sh = shapes.get(mf_name)
                if (
                    me_sh
                    and len(me_sh) == 3
                    and mf_sh
                    and len(mf_sh) == 4
                    and all(d > 0 for d in me_sh)
                    and all(d > 0 for d in mf_sh)
                    and me_sh[0] == mf_sh[0]
                    and me_sh[2] == mf_sh[1]
                ):
                    b, q, c = (int(d) for d in me_sh)
                    _, _, h, w = (int(d) for d in mf_sh)
                    stem = node.name or f"mask_einsum_{replaced}"

                    # Absorb immediately following single-consumer scalar Add / Sigmoid
                    # so they execute in NHWC [B, H*W, Q] layout before transposing back.
                    tail_ops: list[tuple[str, str | None]] = []
                    final_out = node.output[0]
                    while final_out not in graph_outputs:
                        cons = consumers.get(final_out, [])
                        if len(cons) != 1:
                            break
                        cnode = cons[0]
                        if cnode.op_type == "Sigmoid" and len(cnode.output) == 1:
                            tail_ops.append(("Sigmoid", None))
                            skip_ids.add(id(cnode))
                            final_out = cnode.output[0]
                        elif (
                            cnode.op_type == "Add"
                            and len(cnode.input) == 2
                            and len(cnode.output) == 1
                        ):
                            other = (
                                cnode.input[1]
                                if cnode.input[0] == final_out
                                else cnode.input[0]
                            )
                            if _is_scalar_init(other):
                                tail_ops.append(("Add", other))
                                skip_ids.add(id(cnode))
                                final_out = cnode.output[0]
                            else:
                                break
                        else:
                            break

                    sh_hwc_name = _fresh(f"{stem}_qnn_mf_hwc_sh")
                    sh_out_name = _fresh(f"{stem}_qnn_out_4d_sh")
                    model.graph.initializer.append(
                        numpy_helper.from_array(
                            np.array([b, h * w, c], dtype=np.int64), name=sh_hwc_name
                        )
                    )
                    model.graph.initializer.append(
                        numpy_helper.from_array(
                            np.array([b, q, h, w], dtype=np.int64), name=sh_out_name
                        )
                    )

                    mf_nhwc = _fresh(f"{stem}_qnn_mf_nhwc")
                    mf_hwc = _fresh(f"{stem}_qnn_mf_hwc")
                    me_cq = _fresh(f"{stem}_qnn_me_cq")
                    mm_hwq = _fresh(f"{stem}_qnn_mm_hwq")
                    new_nodes.extend(
                        [
                            helper.make_node(
                                "Transpose",
                                [mf_name],
                                [mf_nhwc],
                                name=_fresh(f"{stem}_qnn_mf_to_nhwc"),
                                perm=[0, 2, 3, 1],
                            ),
                            helper.make_node(
                                "Reshape",
                                [mf_nhwc, sh_hwc_name],
                                [mf_hwc],
                                name=_fresh(f"{stem}_qnn_mf_hwc_r"),
                            ),
                            helper.make_node(
                                "Transpose",
                                [me_name],
                                [me_cq],
                                name=_fresh(f"{stem}_qnn_me_to_cq"),
                                perm=[0, 2, 1],
                            ),
                            helper.make_node(
                                "MatMul",
                                [mf_hwc, me_cq],
                                [mm_hwq],
                                name=_fresh(f"{stem}_qnn_mask_mm_hwq"),
                            ),
                        ]
                    )

                    cur = mm_hwq
                    for idx_t, (op, other) in enumerate(tail_ops):
                        nxt = _fresh(f"{stem}_qnn_tail_{idx_t}")
                        if op == "Sigmoid":
                            new_nodes.append(
                                helper.make_node(
                                    "Sigmoid",
                                    [cur],
                                    [nxt],
                                    name=_fresh(f"{stem}_qnn_mask_sig_hwq"),
                                )
                            )
                        else:
                            assert other is not None
                            new_nodes.append(
                                helper.make_node(
                                    "Add",
                                    [cur, other],
                                    [nxt],
                                    name=_fresh(f"{stem}_qnn_mask_add_hwq"),
                                )
                            )
                        cur = nxt

                    qhw = _fresh(f"{stem}_qnn_mask_qhw")
                    new_nodes.extend(
                        [
                            helper.make_node(
                                "Transpose",
                                [cur],
                                [qhw],
                                name=_fresh(f"{stem}_qnn_mask_to_qhw"),
                                perm=[0, 2, 1],
                            ),
                            helper.make_node(
                                "Reshape",
                                [qhw, sh_out_name],
                                [final_out],
                                name=_fresh(f"{stem}_qnn_mask_unflat"),
                            ),
                        ]
                    )
                    replaced += 1
                    continue
        new_nodes.append(node)

    if replaced == 0:
        return 0

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    logger.info(
        "Rewrote %d mask-dot Einsum node(s) to NHWC-layout MatMul for Hexagon HTP",
        replaced,
    )
    return replaced


def _resolve_qnn_calibrate_method(name: str):
    from onnxruntime.quantization import CalibrationMethod

    normalized = str(name).strip().lower()
    if normalized == "minmax":
        return CalibrationMethod.MinMax
    if normalized == "entropy":
        return CalibrationMethod.Entropy
    if normalized == "percentile":
        return CalibrationMethod.Percentile
    raise ValueError(
        f"Unsupported QNN calibration method: {name!r}. "
        "Use 'MinMax', 'Entropy', or 'Percentile'."
    )


def _first_input_spatial_hw(
    onnx_path: str, *, nhwc: bool
) -> tuple[int, int] | None:
    """Return static ``(H, W)`` of the first 4D graph input, or ``None``."""
    try:
        import onnx

        proto = onnx.load(str(onnx_path), load_external_data=False)
    except (ImportError, OSError, ValueError, RuntimeError):
        return None
    init_names = {init.name for init in proto.graph.initializer}
    for inp in proto.graph.input:
        if inp.name in init_names:
            continue
        dims = inp.type.tensor_type.shape.dim
        if len(dims) != 4:
            return None
        h_dim, w_dim = (dims[1], dims[2]) if nhwc else (dims[2], dims[3])
        if h_dim.dim_value > 0 and w_dim.dim_value > 0:
            return (int(h_dim.dim_value), int(w_dim.dim_value))
        return None
    return None


def _collect_layernorm_overrides(
    onnx_path: str,
    *,
    excluded_nodes: set[str] | None = None,
    activation_type=None,
) -> dict[str, list[dict[str, Any]]]:
    """Match LayerNormalization scale/bias precision to the activation type.

    Upstream ONNX Runtime's ``QDQNormalization`` / ``get_qnn_qdq_config`` leaves
    ``LayerNormalization`` scale as ``QInt8`` (triggering a rank-1 axis-1
    per-channel warning) and quantizes its bias to ``INT32`` under W8A16.
    Qualcomm Hexagon HTP's ``LayerNorm`` op rejects that combination with
    validation error ``3110``, forcing every ``LayerNormalization`` back to CPU
    and fragmenting transformer graphs into 10–30+ ``EPContext`` subgraphs.
    Overriding unshared static scale/bias initializers to per-tensor ``QUInt16``
    avoids this split on HTP v69+. W8A8 uses QUInt8 for the same reason.
    """
    import onnx
    from onnxruntime.quantization import QuantType

    proto = onnx.load(str(onnx_path), load_external_data=False)
    init_names = {init.name for init in proto.graph.initializer}
    if not init_names:
        return {}

    other_consumers: set[str] = set()
    ln_nodes = []
    for node in proto.graph.node:
        if node.op_type == "LayerNormalization" and (
            not excluded_nodes or node.name not in excluded_nodes
        ):
            ln_nodes.append(node)
        else:
            for inp in node.input:
                if inp:
                    other_consumers.add(inp)

    if not ln_nodes:
        return {}

    overrides: dict[str, list[dict[str, Any]]] = {}
    for node in ln_nodes:
        for idx in (1, 2):
            if idx >= len(node.input):
                continue
            name = node.input[idx]
            if name and name in init_names and name not in other_consumers:
                overrides[name] = [{"quant_type": activation_type or QuantType.QUInt16}]

    if overrides:
        logger.debug(
            "Applied precision overrides to %d LayerNormalization parameter(s) across %d node(s)",
            len(overrides),
            len(ln_nodes),
        )
    return overrides


# Families whose quantized graphs concatenate pure layout chains with different
# activation ranges (RF-DETR's DINOv2 multi-layer feature Concat). QNN HTP fuses
# those layout chains into the Concat and drops the requantization, so the
# inputs must share one range. Opt-in per family so already-validated W8A16
# graphs keep their calibrated scales.
_QNN_SHARED_CONCAT_QPARAM_FAMILIES = frozenset({"rfdetr"})
_QNN_LAYOUT_OPS = frozenset(
    {"Reshape", "Transpose", "Slice", "Flatten", "Squeeze", "Unsqueeze"}
)


def _concat_layout_chain_groups(onnx_path: str) -> list[list[str]]:
    """Return tensor groups that must share activation qparams.

    Each group is a ``Concat`` output plus, for every ``Concat`` input reached
    through one or more pure layout ops, every tensor along that chain down to
    the first non-layout producer's output. ``Concat`` nodes without any layout
    chain input are skipped, as are chains rooted at graph inputs, initializers
    or ``Split`` outputs (sharing a range across ``Split`` siblings changes the
    producer's scale and its downstream ``Conv`` bias scales).
    """
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=False)
    graph = proto.graph
    by_out = {o: n for n in graph.node for o in n.output if o}
    consumers: dict[str, int] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers[inp] = consumers.get(inp, 0) + 1
    init_names = {i.name for i in graph.initializer}
    graph_inputs = {i.name for i in graph.input}

    groups: list[list[str]] = []
    for node in graph.node:
        if node.op_type != "Concat" or len(node.input) < 2:
            continue
        group = [node.output[0]]
        has_layout_chain = False
        valid = True
        for inp in node.input:
            if not inp or inp in init_names:
                valid = False
                break
            chain = [inp]
            cur = inp
            while True:
                prod = by_out.get(cur)
                if prod is None or prod.op_type not in _QNN_LAYOUT_OPS:
                    break
                src = prod.input[0]
                if consumers.get(cur, 0) != 1 or src in init_names:
                    break
                chain.append(src)
                cur = src
                has_layout_chain = True
            root = by_out.get(cur)
            if cur in graph_inputs or (root is not None and root.op_type == "Split"):
                valid = False
                break
            group.extend(chain)
        if valid and has_layout_chain:
            groups.append(group)
    return groups


def _qdq_activation_qparams(qdq_path: str) -> dict[str, tuple[float, int]]:
    """Map each quantized activation tensor to its ``(scale, zero_point)``."""
    import onnx
    from onnx import numpy_helper

    proto = onnx.load(str(qdq_path), load_external_data=False)
    inits = {i.name: i for i in proto.graph.initializer}
    out: dict[str, tuple[float, int]] = {}
    for node in proto.graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 3:
            continue
        s, z = inits.get(node.input[1]), inits.get(node.input[2])
        if s is None or z is None:
            continue
        s_arr, z_arr = numpy_helper.to_array(s), numpy_helper.to_array(z)
        if s_arr.size != 1 or z_arr.size != 1:
            continue
        out[node.input[0]] = (float(s_arr.reshape(())), int(z_arr.reshape(())))
    return out


def _shared_concat_range_overrides(
    groups: list[list[str]],
    qparams: dict[str, tuple[float, int]],
    *,
    qmax: int = 65535,
) -> dict[str, list[dict[str, Any]]]:
    """Give every tensor of a mismatched layout-chain ``Concat`` group one range.

    Overlapping groups are merged (union-find) so a tensor shared by two
    ``Concat`` nodes gets a single range. Ranges are the union of each tensor's
    calibrated unsigned range, so no value saturates.
    """
    parent: dict[str, str] = {}

    def find(t: str) -> str:
        parent.setdefault(t, t)
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for group in groups:
        known = [t for t in group if t in qparams]
        if len({qparams[t] for t in known}) <= 1:
            continue
        for t in known[1:]:
            parent[find(t)] = find(known[0])

    members: dict[str, list[str]] = {}
    for t in list(parent):
        members.setdefault(find(t), []).append(t)

    overrides: dict[str, list[dict[str, Any]]] = {}
    for tensors in members.values():
        lo = min(qparams[t][0] * (0 - qparams[t][1]) for t in tensors)
        hi = max(qparams[t][0] * (qmax - qparams[t][1]) for t in tensors)
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        for t in tensors:
            overrides[t] = [{"rmin": np.float32(lo), "rmax": np.float32(hi)}]
    return overrides


# Elementwise operator inputs that ORT quantizes as weights rather than with
# the activation type. Every other float initializer follows the activation
# type of the operator that consumes it.
_QNN_WEIGHT_INPUTS = frozenset(
    {
        ("Conv", 1),
        ("Conv", 2),
        ("Gemm", 1),
        ("Gemm", 2),
        ("MatMul", 1),
        ("LayerNormalization", 1),
        ("LayerNormalization", 2),
    }
)
_RFDETR_W8A8_RESIDUAL = re.compile(r"/encoder/layer\.\d+/(Add|Add_1|layer_scale\d/Mul)$")


def _rfdetr_w8a8_wide_nodes(onnx_path: str) -> set[str]:
    """RF-DETR nodes that keep 16-bit activations in a W8A8 export.

    Eight-bit activations erase the DINOv2 patch embedding, the residual
    stream (residual Adds, layer-scale Muls, LayerNorms and the output norms
    feeding the projector), the decoder and the detection heads. The decoder
    sine position encoding divides by constants up to about 8660, which an
    8-bit constant rounds to zero below about 17. The backbone linears,
    attention and MLPs, the projector and the query selection stay 8-bit.
    A 16-bit attention softmax made the Galaxy S25 graph slower than W8A16.
    """
    import onnx

    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    graph_inputs = {i.name for i in graph.input}
    producer = {o: n for n in graph.node for o in n.output if o}
    consumers: dict[str, list[Any]] = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)

    # ORT fuses some exported nodes into generically named ones (Gemm_12).
    # They inherit the module scope of an output tensor or of their producer.
    scope: dict[str, str] = {}
    for node in graph.node:
        name = node.name if "/" in node.name else ""
        name = name or next((o for o in node.output if "/" in o), "")
        if not name:
            name = next(
                (scope[producer[i].name] for i in node.input if i in producer), ""
            )
        scope[node.name] = name

    seeds = set()
    wide = set()
    for node in graph.node:
        if any(i in graph_inputs for i in node.input):
            continue
        name = node.name
        if "/encoder/encoder/embeddings/" in name or _RFDETR_W8A8_RESIDUAL.search(name):
            seeds.add(name)
        elif node.op_type == "LayerNormalization" and "/encoder/encoder/layernorm" in name:
            seeds.add(name)
        elif "/transformer/decoder/" in scope[name] or (
            scope[name] and "/backbone/" not in scope[name] and "/transformer/" not in scope[name]
        ):
            wide.add(name)

    # Keep each seed's output 16-bit up to the next compute operator.
    by_name = {n.name: n for n in graph.node}
    stack = list(seeds)
    wide |= seeds
    while stack:
        node = by_name[stack.pop()]
        for out in node.output:
            for user in consumers.get(out, []):
                if user.name not in wide:
                    wide.add(user.name)
                    if user.op_type in _QNN_LAYOUT_OPS:
                        stack.append(user.name)
    return wide


def _clone_shared_constants(onnx_path: str, output_path: str) -> bool:
    """Give each elementwise consumer its own copy of a shared float constant.

    ORT quantizes such a constant with the activation type of its consumer,
    so an 8-bit and a 16-bit consumer cannot share one initializer.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    graph = model.graph
    floats = {
        i.name: i for i in graph.initializer if i.data_type == onnx.TensorProto.FLOAT
    }
    seen: dict[str, int] = {}
    clones = []
    for node in graph.node:
        for idx, name in enumerate(node.input):
            if name not in floats or (node.op_type, idx) in _QNN_WEIGHT_INPUTS:
                continue
            seen[name] = seen.get(name, 0) + 1
            if seen[name] > 1:
                clone = onnx.TensorProto()
                clone.CopyFrom(floats[name])
                clone.name = f"{name}__copy{seen[name]}"
                clones.append(clone)
                node.input[idx] = clone.name
    if not clones:
        return False
    graph.initializer.extend(clones)
    onnx.save(model, str(output_path))
    return True


def _mixed_activation_overrides(
    onnx_path: str, wide: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Overrides that run exactly the ``wide`` nodes with 16-bit activations.

    Every activation takes the type of its producer. Consumers of the other
    width receive a converted copy. Float constants and LayerNorm parameters
    follow their consumer, so each 16-bit node sees only 16-bit inputs.
    """
    import onnx
    from onnxruntime.quantization import QuantType

    u8, u16 = QuantType.QUInt8, QuantType.QUInt16
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    inits = {i.name: i for i in graph.initializer}
    producer = {o: n for n in graph.node for o in n.output if o}
    users: dict[str, list[str]] = {}
    for node in graph.node:
        for name in node.input:
            if name and name not in inits:
                users.setdefault(name, []).append(node.name)
    outputs = {o.name for o in graph.output}

    overrides: dict[str, list[dict[str, Any]]] = {}
    for tensor, src in producer.items():
        if src.op_type == "Constant":
            continue
        produced_wide = src.name in wide
        other = {u for u in users.get(tensor, []) if (u in wide) != produced_wide}
        if not produced_wide and not other:
            continue
        if tensor not in users and tensor not in outputs:
            continue
        entry: dict[str, Any] = {"quant_type": u16 if produced_wide else u8}
        if other:
            entry["convert"] = {
                "quant_type": u8 if produced_wide else u16,
                "recv_nodes": other,
            }
        overrides[tensor] = [entry]
    for node in graph.node:
        for idx, name in enumerate(node.input):
            init = inits.get(name)
            if init is None or init.data_type != onnx.TensorProto.FLOAT:
                continue
            if node.name in wide and (
                (node.op_type, idx) not in _QNN_WEIGHT_INPUTS
                or (node.op_type == "LayerNormalization" and idx in (1, 2))
            ):
                overrides[name] = [{"quant_type": u16}]
    return overrides


# Families whose W8A8 export keeps selected nodes at 16-bit activations.
_QNN_W8A8_WIDE_NODES = {"rfdetr": _rfdetr_w8a8_wide_nodes}


def _sanitize_nonfinite_constants_for_qnn(
    onnx_path: str,
    output_path: str | None = None,
    *,
    clip_value: float = 15.0,
) -> int:
    """Replace non-finite (``±inf`` / ``NaN``) floating constants before W8A16 QDQ.

    DETR-family decoders (``rtdetr``, ``rtdetrv2``, ``rtdetrv4``, ``dfine``,
    ``deim``, ``deimv2``, ``ec``) mark out-of-bounds anchor coordinates with
    literal ``+inf`` / ``-inf`` constants. During QDQ calibration those sentinel
    values produce ``scale = inf`` / ``NaN`` and fail QNN ``ComposeQnnGraph``
    with error code ``6007``. Replacing ONLY non-finite elements with
    ``±clip_value`` (``±15.0``, where ``sigmoid(15.0) = 0.9999997``) leaves all
    finite constants (such as ``10000.0`` sinusoidal positional encodings)
    untouched while keeping QNN quantization scales well-conditioned.
    """
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load(onnx_path)
    float_types = {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE}
    replaced = 0

    for init in model.graph.initializer:
        if init.data_type not in float_types:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size == 0 or np.all(np.isfinite(arr)):
            continue
        cleaned = np.nan_to_num(
            arr, nan=0.0, posinf=clip_value, neginf=-clip_value
        ).astype(arr.dtype, copy=False)
        init.CopyFrom(numpy_helper.from_array(cleaned, name=init.name))
        replaced += 1

    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.t.data_type in float_types:
                arr = numpy_helper.to_array(attr.t)
                if arr.size == 0 or np.all(np.isfinite(arr)):
                    continue
                cleaned = np.nan_to_num(
                    arr, nan=0.0, posinf=clip_value, neginf=-clip_value
                ).astype(arr.dtype, copy=False)
                attr.t.CopyFrom(numpy_helper.from_array(cleaned, name=attr.t.name))
                replaced += 1
            elif attr.name == "value_float" and not np.isfinite(attr.f):
                attr.f = float(
                    np.nan_to_num(
                        attr.f, nan=0.0, posinf=clip_value, neginf=-clip_value
                    )
                )
                replaced += 1
            elif attr.name == "value_floats":
                vals = np.asarray(attr.floats, dtype=np.float32)
                if vals.size > 0 and not np.all(np.isfinite(vals)):
                    cleaned = np.nan_to_num(
                        vals, nan=0.0, posinf=clip_value, neginf=-clip_value
                    )
                    del attr.floats[:]
                    attr.floats.extend(float(v) for v in cleaned)
                    replaced += 1

    if replaced == 0:
        return 0

    onnx.checker.check_model(model)
    onnx.save(model, output_path or onnx_path)
    logger.info(
        "Sanitized %d non-finite floating constant(s) for QNN quantization",
        replaced,
    )
    return replaced


def _rewrite_log_div_to_sub_log(
    onnx_path: str,
    output_path: str | None = None,
) -> int:
    """Rewrite ``Log(Div(a, b))`` to ``Sub(Log(a), Log(b))`` for positive ``a, b``.

    DETR-family ``inverse_sigmoid(x, eps=1e-5)`` computes
    ``Log(Div(Clip(x, eps), Clip(1 - x, eps)))``. Under W8A16 quantization, the
    intermediate ``Div`` spans ``[1e-5, 1e5]`` (``scale ≈ 1.53``), collapsing
    all coordinates ``x <= 0.43`` to ``0`` before ``Log`` and producing invalid
    bounding-box coordinates on Hexagon HTP. Rewriting to
    ``Sub(Log(a), Log(b))`` is mathematically identical for strictly positive
    ``a, b`` while shrinking the intermediate dynamic range by 10,000x
    (``1e5 -> 11.5``).
    """
    import onnx
    from onnx import helper, numpy_helper

    probe = onnx.load(onnx_path, load_external_data=False)
    op_types = {n.op_type for n in probe.graph.node}
    if "Log" not in op_types or "Div" not in op_types:
        return 0

    model = onnx.load(onnx_path)
    init_arrays: dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in model.graph.initializer
    }
    const_arrays: dict[str, np.ndarray] = {}
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value":
                    const_arrays[node.output[0]] = numpy_helper.to_array(attr.t)
                elif attr.name == "value_float":
                    const_arrays[node.output[0]] = np.array(attr.f, dtype=np.float32)

    by_out = {o: n for n in model.graph.node for o in n.output if o}
    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    graph_inputs = {inp.name for inp in model.graph.input}
    graph_outputs = {out.name for out in model.graph.output}
    used_names = (
        set(init_arrays)
        | graph_inputs
        | graph_outputs
        | {n for node in model.graph.node for n in (*node.input, *node.output) if n}
    )

    def _fresh(base: str) -> str:
        cand = base
        idx = 0
        while cand in used_names:
            idx += 1
            cand = f"{base}_{idx}"
        used_names.add(cand)
        return cand

    def _const_array(name: str) -> np.ndarray | None:
        arr = init_arrays.get(name)
        return arr if arr is not None else const_arrays.get(name)

    def _positive_scalar(name: str) -> bool:
        arr = _const_array(name)
        if arr is None or arr.size != 1 or not np.issubdtype(arr.dtype, np.floating):
            return False
        val = float(arr.reshape(()))
        return bool(np.isfinite(val) and val > 0.0)

    def _is_strictly_positive(name: str) -> bool:
        arr = _const_array(name)
        if arr is not None:
            return bool(
                arr.size > 0
                and np.issubdtype(arr.dtype, np.floating)
                and np.all(np.isfinite(arr))
                and np.all(arr > 0.0)
            )
        prod = by_out.get(name)
        if prod is None:
            return False
        if prod.op_type == "Clip":
            if len(prod.input) >= 2 and prod.input[1]:
                return _positive_scalar(prod.input[1])
            for attr in prod.attribute:
                if attr.name == "min":
                    return bool(np.isfinite(attr.f) and attr.f > 0.0)
            return False
        if prod.op_type == "Max" and len(prod.input) == 2:
            return _positive_scalar(prod.input[0]) or _positive_scalar(prod.input[1])
        return False

    remove_ids: set[int] = set()
    replace_map: dict[int, list[Any]] = {}
    replaced = 0

    for node in model.graph.node:
        if node.op_type != "Log" or len(node.input) != 1 or len(node.output) != 1:
            continue
        div_out = node.input[0]
        if div_out in graph_outputs or len(consumers.get(div_out, [])) != 1:
            continue
        div_node = by_out.get(div_out)
        if (
            div_node is None
            or div_node.op_type != "Div"
            or len(div_node.input) != 2
            or len(div_node.output) != 1
        ):
            continue
        num, den = div_node.input[0], div_node.input[1]
        if not (_is_strictly_positive(num) and _is_strictly_positive(den)):
            continue

        stem = node.name or f"qnn_log_div_{replaced}"
        log_num = _fresh(f"{stem}_log_num")
        log_den = _fresh(f"{stem}_log_den")
        replace_map[id(node)] = [
            helper.make_node(
                "Log",
                inputs=[num],
                outputs=[log_num],
                name=_fresh(f"{stem}_log_num_node"),
            ),
            helper.make_node(
                "Log",
                inputs=[den],
                outputs=[log_den],
                name=_fresh(f"{stem}_log_den_node"),
            ),
            helper.make_node(
                "Sub",
                inputs=[log_num, log_den],
                outputs=list(node.output),
                name=_fresh(f"{stem}_sub_node"),
            ),
        ]
        remove_ids.add(id(div_node))
        replaced += 1

    if replaced == 0:
        return 0

    new_nodes = []
    for node in model.graph.node:
        if id(node) in remove_ids:
            continue
        if id(node) in replace_map:
            new_nodes.extend(replace_map[id(node)])
        else:
            new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, output_path or onnx_path)
    logger.info(
        "Rewrote %d Log(Div(a, b)) node(s) to Sub(Log(a), Log(b)) for QNN quantization",
        replaced,
    )
    return replaced


def _round_qnn_kernels(values: np.ndarray) -> np.ndarray:
    """Round each spatial kernel to int8 while preserving its sum to the nearest unit.

    For a constant input patch the convolution depends only on the kernel sum.
    Independent nearest rounding can accumulate an error of half a unit per tap.
    Starting from the floors, round up the largest fractional parts first. This
    minimizes squared error subject to the rounded sum.
    """
    taps = values.clip(-127, 127).reshape(-1, 9)
    rounded = np.floor(taps)
    remainder = taps - rounded
    count = np.rint(remainder.sum(axis=1)).astype(int)
    order = np.argsort(-remainder, axis=1, kind="stable")
    rows, ranks = np.nonzero(np.arange(9) < count[:, None])
    rounded[rows, order[rows, ranks]] += 1
    return rounded.astype(np.int8).reshape(values.shape)


def _balance_qnn_conv_weights(source_path: str, qdq_path: str) -> int:
    """Refine only symmetric, per-output-channel 3x3 Conv weights emitted by ORT."""
    import onnx
    from onnx import numpy_helper

    source = onnx.load(source_path)
    graph = onnx.load(qdq_path)
    originals = {t.name: t for t in source.graph.initializer}
    tensors = {t.name: t for t in graph.graph.initializer}
    conv_weights = {n.input[1] for n in graph.graph.node if n.op_type == "Conv"}
    changed = 0
    for node in graph.graph.node:
        if node.op_type != "DequantizeLinear" or node.output[0] not in conv_weights:
            continue
        if len(node.input) != 3 or not all(k in tensors for k in node.input):
            continue
        weight, scale, zero = (tensors[k] for k in node.input)
        if weight.data_type != onnx.TensorProto.INT8 or list(weight.dims[2:]) != [3, 3]:
            continue
        axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
        if axis != 0 or list(scale.dims) != [weight.dims[0]]:
            continue
        original = originals.get(weight.name.removesuffix("_quantized"))
        if original is None or list(original.dims) != list(weight.dims):
            continue
        scales = numpy_helper.to_array(scale)
        if np.any(numpy_helper.to_array(zero)) or not np.all(scales > 0):
            continue
        values = numpy_helper.to_array(original) / scales[:, None, None, None]
        current = numpy_helper.to_array(weight)
        # A renamed, fused or otherwise different initializer must be left alone.
        if not np.array_equal(np.rint(values).clip(-127, 127), current):
            continue
        balanced = _round_qnn_kernels(values)
        if not np.array_equal(current, balanced):
            weight.CopyFrom(numpy_helper.from_array(balanced, weight.name))
            changed += 1
    if changed:
        onnx.save(graph, qdq_path)
    return changed


def _quantize_qnn_int8(
    fp32_onnx_path: str,
    quantized_onnx_path: str,
    *,
    calibration_data: Iterable[np.ndarray],
    nhwc: bool = True,
    calibrate_method: str = "MinMax",
    per_channel: bool = True,
    nodes_to_exclude: Sequence[str] | None = None,
    share_concat_layout_qparams: bool = False,
    balance_kernels: bool = False,
    precision: str = "w8a16",
    wide_activation_nodes: Callable[[str], set[str]] | None = None,
) -> str:
    """Quantize an FP32 ONNX graph with signed weights and unsigned activations.

    For W8A8, ``wide_activation_nodes`` maps the graph to quantize to the node
    names that keep 16-bit activations.
    """
    from onnxruntime.quantization import QuantType, quantize
    from onnxruntime.quantization.execution_providers.qnn import (
        get_qnn_qdq_config,
        qnn_preprocess_model,
    )

    from .onnx import _first_input_name

    fp32_path = Path(fp32_onnx_path)

    # Prepare a working FP32 graph for quantization without mutating the
    # caller's FP32 artifact: replace non-finite DETR anchor sentinels (±inf)
    # and rewrite inverse_sigmoid Log(Div(a, b)) -> Sub(Log(a), Log(b)).
    quant_input = fp32_path
    sanitized_path = fp32_path.with_name(f"{fp32_path.stem}_{precision}_sanitized.onnx")
    try:
        if _sanitize_nonfinite_constants_for_qnn(str(quant_input), str(sanitized_path)):
            quant_input = sanitized_path
        rewritten_path = fp32_path.with_name(f"{fp32_path.stem}_{precision}_logdiv.onnx")
        if _rewrite_log_div_to_sub_log(str(quant_input), str(rewritten_path)):
            quant_input = rewritten_path
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logger.debug("Skipping QNN pre-quantization graph rewrites (%s)", exc)

    # Run ORT's quantization shape-inference and graph optimization pass first
    # so dynamic/resize shapes are resolved before calibration and QNN HTP
    # partitioning (prevents Resize/Concat CPU fallback and score collapse).
    # Some transformer/deformable-attention graphs trigger TypeError inside
    # symbolic shape inference; fall back to skip_symbolic_shape=True first.
    pre_input = quant_input
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError:
        quant_pre_process = None
    if quant_pre_process is not None:
        qpp_path = fp32_path.with_name(f"{fp32_path.stem}_qpp.onnx")
        for skip_sym in (False, True):
            try:
                quant_pre_process(
                    str(quant_input), str(qpp_path), skip_symbolic_shape=skip_sym
                )
                if qpp_path.exists():
                    pre_input = qpp_path
                    break
            except Exception as exc:  # noqa: BLE001 — ORT symbolic_shape_infer raises bare Exception
                logger.debug(
                    "quant_pre_process(skip_symbolic_shape=%s) failed (%s)",
                    skip_sym,
                    exc,
                )
                pre_input = quant_input

    # Work around an upstream onnxruntime 1.32 bug in qnn_preprocess_model's
    # save_and_reload_optimize_model (ret_metaprops.update(ret_model.metadata_props)),
    # which raises TypeError whenever metadata_props is non-empty (including
    # metadata added by quant_pre_process). Full metadata is re-embedded onto
    # the final EPContext artifact in compile_qnn_context().
    preprocess_input = pre_input
    try:
        import onnx

        proto = onnx.load(str(pre_input), load_external_data=False)
        if proto.metadata_props:
            del proto.metadata_props[:]
            preprocess_input = fp32_path.with_name(f"{fp32_path.stem}_nometa.onnx")
            onnx.save(proto, str(preprocess_input))
    except (ImportError, OSError, ValueError, RuntimeError):
        preprocess_input = pre_input

    preprocessed_path = fp32_path.with_name(f"{fp32_path.stem}_preproc.onnx")
    try:
        changed = qnn_preprocess_model(str(preprocess_input), str(preprocessed_path))
    except Exception as exc:  # noqa: BLE001 — ORT symbolic_shape_infer raises bare Exception
        logger.debug(
            "qnn_preprocess_model failed on %s (%s); continuing with pre-processed graph",
            preprocess_input,
            exc,
        )
        changed = False
    source_path = (
        str(preprocessed_path)
        if changed and preprocessed_path.exists()
        else str(preprocess_input)
    )

    wide: set[str] = set()
    if precision == "w8a8" and wide_activation_nodes is not None:
        cloned = fp32_path.with_name(f"{fp32_path.stem}_w8a8_constants.onnx")
        if _clone_shared_constants(source_path, str(cloned)):
            source_path = str(cloned)
        wide = wide_activation_nodes(source_path)
    groups = _concat_layout_chain_groups(source_path) if share_concat_layout_qparams else []
    wide_groups: list[list[str]] = []
    if wide and groups:
        # HTP gives a layout-chain Concat group one encoding, so its producers
        # share one activation width.
        import onnx

        graph = onnx.load(source_path, load_external_data=False).graph
        producer = {o: n.name for n in graph.node for o in n.output if o}
        members = [{producer[t] for t in group if t in producer} for group in groups]
        changed = True
        while changed:
            changed = False
            for names in members:
                if names & wide and not names <= wide:
                    wide |= names
                    changed = True
        wide_groups = [g for g, names in zip(groups, members) if names & wide]

    input_name = _first_input_name(source_path)
    expected_hw = _first_input_spatial_hw(source_path, nhwc=nhwc)
    excluded_list = list(nodes_to_exclude) if nodes_to_exclude else None
    activation_type = QuantType.QUInt8 if precision == "w8a8" else QuantType.QUInt16
    ln_overrides = _collect_layernorm_overrides(
        source_path,
        excluded_nodes=set(excluded_list) if excluded_list else None,
        activation_type=activation_type,
    )
    if wide:
        logger.info(
            "Keeping %d of the W8A8 graph's nodes at 16-bit activations", len(wide)
        )
        ln_overrides.update(_mixed_activation_overrides(source_path, wide))
    with _QnnCalibrationDataReader(
        calibration_data,
        input_name=input_name,
        nhwc=nhwc,
        expected_hw=expected_hw,
        spool_dir=fp32_path.parent / "_calib_spool",
    ) as reader:

        def quantize_with(overrides):
            config = get_qnn_qdq_config(
                source_path,
                reader,
                calibrate_method=_resolve_qnn_calibrate_method(calibrate_method),
                activation_type=activation_type,
                weight_type=QuantType.QInt8,
                per_channel=bool(per_channel),
                init_overrides=overrides or None,
                nodes_to_exclude=excluded_list,
                keep_removable_activations=True,
            )
            quantize(source_path, quantized_onnx_path, config)

        quantize_with(ln_overrides)

        if groups:
            qparams = _qdq_activation_qparams(quantized_onnx_path)
            concat_overrides: dict[str, list[dict[str, Any]]] = {}
            narrow_qmax = 255 if precision == "w8a8" else 65535
            for subset, qmax in (
                ([g for g in groups if g not in wide_groups], narrow_qmax),
                (wide_groups, 65535),
            ):
                if subset:
                    concat_overrides.update(
                        _shared_concat_range_overrides(subset, qparams, qmax=qmax)
                    )
            if concat_overrides:
                logger.info(
                    "Re-quantizing with one shared range for %d layout-chain "
                    "Concat tensor(s) (QNN HTP drops their requantization)",
                    len(concat_overrides),
                )
                merged = dict(ln_overrides)
                for tensor, value in concat_overrides.items():
                    merged[tensor] = [{**merged.get(tensor, [{}])[0], **value[0]}]
                reader.rewind()
                quantize_with(merged)

    if balance_kernels and per_channel:
        count = _balance_qnn_conv_weights(source_path, quantized_onnx_path)
        logger.info("Balanced spatial kernel sums in %d QNN convolutions", count)
    return quantized_onnx_path


def _build_htp_provider_options(
    *,
    htp_path: str,
    target: QnnTarget,
    precision: str,
    optimization_mode: int = DEFAULT_QNN_OPTIMIZATION_MODE,
    extra_options: dict[str, str] | None = None,
) -> dict[str, str]:
    options: dict[str, str] = {
        "backend_path": htp_path,
        "soc_model": target.soc_model,
        "htp_graph_finalization_optimization_mode": str(int(optimization_mode)),
    }
    if target.htp_arch is not None:
        options["htp_arch"] = target.htp_arch
    if precision == "fp16":
        options["enable_htp_fp16_precision"] = "1"
    if extra_options:
        for key, value in extra_options.items():
            options[str(key)] = str(value)
    return options


def compile_qnn_context(
    source_onnx_path: str,
    output_path: str,
    *,
    target: QnnTarget,
    precision: str,
    metadata: dict[str, str],
    optimization_mode: int = DEFAULT_QNN_OPTIMIZATION_MODE,
    provider_options: dict[str, str] | None = None,
) -> str:
    """AOT-compile an ONNX graph into an embedded QNN EPContext ``.onnx`` file.

    Compiles into a sibling temporary path first, embeds LibreYOLO metadata,
    validates with ``onnx.checker.check_model``, and atomically replaces
    ``output_path`` so re-exports overwrite cleanly and failed compilations
    leave no partial artifact behind.
    """
    import onnxruntime as ort
    import onnxruntime_qnn as qnn_ep

    from .onnx import embed_onnx_metadata

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # ORT refuses to overwrite an existing ep.context_file_path, so stage in a
    # fresh unlinked temp path in output.parent and atomically replace on success.
    with tempfile.NamedTemporaryFile(
        prefix=f".{output.stem}.",
        suffix=".onnx",
        dir=str(output.parent),
        delete=False,
    ) as handle:
        staged_output = Path(handle.name)
    staged_output.unlink(missing_ok=True)

    try:
        devices = register_qnn_ep(ort, qnn_ep)
        ep_opts = _build_htp_provider_options(
            htp_path=qnn_ep.get_qnn_htp_path(),
            target=target,
            precision=precision,
            optimization_mode=optimization_mode,
            extra_options=provider_options,
        )
        sess_options = ort.SessionOptions()
        sess_options.add_session_config_entry("ep.context_enable", "1")
        sess_options.add_session_config_entry("ep.context_embed_mode", "1")
        sess_options.add_session_config_entry(
            "ep.context_file_path", str(staged_output)
        )
        sess_options.add_provider_for_devices(devices, ep_opts)

        # Creating the session triggers AOT HTP compilation and writes the
        # embedded EPContext model to ``staged_output``.
        ort.InferenceSession(str(source_onnx_path), sess_options=sess_options)

        if not staged_output.is_file():
            if sys.platform.startswith("linux"):
                import ctypes

                try:
                    ctypes.CDLL("libatomic.so.1")
                except OSError as exc:
                    raise RuntimeError(
                        "QNN compilation produced no context and libatomic.so.1 "
                        "is unavailable. Install libatomic1 on Debian or Ubuntu."
                    ) from exc
            raise RuntimeError(
                f"QNN EPContext compilation completed without creating {staged_output}."
            )

        embed_onnx_metadata(str(staged_output), metadata)
        _cap_onnx_ir_version(str(staged_output))
        staged_output.replace(output)
        return str(output)
    finally:
        staged_output.unlink(missing_ok=True)


# On-device ONNX Runtime builds (Qualcomm AI Hub, Android/Windows-on-Snapdragon
# app runtimes) lag the host release and reject newer IR versions ("Unsupported
# model IR version: 14, max supported IR version: 13"). IR 10 covers opset 21,
# the highest opset an EPContext wrapper graph carries.
_QNN_MAX_IR_VERSION = 10


def _cap_onnx_ir_version(onnx_path: str, max_ir_version: int = _QNN_MAX_IR_VERSION) -> bool:
    """Lower ``ir_version`` of an EPContext model so older ORT builds can load it."""
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    if model.ir_version <= max_ir_version:
        return False
    model.ir_version = max_ir_version
    onnx.save(model, onnx_path)
    return True


@contextmanager
def _prefer_native_grid_sample(enabled: bool = True) -> Iterator[None]:
    """Prefer native ONNX ``GridSample`` over gather-based decomposition for QNN.

    Qualcomm Hexagon HTP implements ONNX ``GridSample`` (opset >= 16) as a fast
    native NPU op (~1 ms), whereas the gather-based manual decomposition used
    for TensorRT expands each ``F.grid_sample`` into 40+ ``Clip`` /
    ``GatherElements`` / ``Cast`` ops that dominate deformable-attention latency.
    """
    import sys as _sys

    tokens = []
    if enabled:
        for mod_name in (
            "libreyolo.models.dfine.ms_deform",
            "libreyolo.models.deim.ms_deform",
            "libreyolo.models.ec.utils",
        ):
            mod = _sys.modules.get(mod_name)
            flag = (
                getattr(mod, "_PREFER_NATIVE_GRID_SAMPLE", None)
                if mod is not None
                else None
            )
            if flag is not None:
                tokens.append((flag, flag.set(True)))

    # Loop-free pure-4D chunk-wise GLA + Hillis-Steele scan for GTR models
    # (eliminates ONNX Loop / SequenceEmpty ops that Hexagon HTP rejects).
    gtr_attn_mod = _sys.modules.get("libreyolo.models.gtr.attention")
    gla_flag = (
        getattr(gtr_attn_mod, "_PREFER_PARALLEL_GLA", None)
        if gtr_attn_mod is not None
        else None
    )
    if gla_flag is not None:
        tokens.append((gla_flag, gla_flag.set(True)))

    try:
        yield
    finally:
        for flag, token in reversed(tokens):
            flag.reset(token)


def _fuse_reparam_copy(nn_model: Any) -> Any:
    """Return a deep-copied model with re-parameterized blocks fused, if any.

    Architectures with multi-branch re-parameterizable blocks such as
    ``yolonas`` (``QARepVGGBlock`` with ``branch_3x3``, ``branch_1x1``,
    identity, and ``post_bn``) and ``ppyoloe`` (``RepVGGBlock``) expose
    ``fuse_reparam()`` to collapse each block into a single deployment
    convolution.  Fusing on a deep copy leaves the caller's live model
    untouched while eliminating ~68% of Hexagon HTP HVX runtime on YOLO-NAS.
    """
    modules_fn = getattr(nn_model, "modules", None)
    if not callable(modules_fn):
        return nn_model
    if not any(callable(getattr(mod, "fuse_reparam", None)) for mod in modules_fn()):
        return nn_model

    fused = copy.deepcopy(nn_model)
    eval_fn = getattr(fused, "eval", None)
    if callable(eval_fn):
        eval_fn()

    fused_count = 0
    for mod in list(fused.modules()):
        fuse_fn = getattr(mod, "fuse_reparam", None)
        if not callable(fuse_fn):
            continue
        try:
            params = inspect.signature(fuse_fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "full_fusion" in params:
            fuse_fn(full_fusion=True)
        else:
            fuse_fn()
        fused_count += 1

    if fused_count:
        logger.info(
            "Fused re-parameterized deployment branches (fuse_reparam) for QNN export"
        )
    return fused


def export_qnn(
    nn_model: Any,
    dummy: Any,
    *,
    output_path: str,
    target: QnnTarget,
    precision: str,
    opset: int = DEFAULT_QNN_OPSET,
    simplify: bool = True,
    metadata: dict[str, str],
    calibration_data: Iterable[np.ndarray] | None = None,
    nhwc: bool = True,
    calibrate_method: str = "MinMax",
    per_channel: bool = True,
    optimization_mode: int = DEFAULT_QNN_OPTIMIZATION_MODE,
    nodes_to_exclude: Sequence[str] | None = None,
    provider_options: dict[str, str] | None = None,
) -> str:
    """Export a PyTorch model to a Qualcomm QNN embedded EPContext ``.onnx`` file."""
    if precision == "w8a8":
        _check_w8a8_support(
            metadata.get("model_family"),
            metadata.get("task"),
            metadata.get("size"),
            target,
        )
    elif precision not in {"fp16", "w8a16"}:
        raise ValueError(f"Unsupported QNN precision {precision!r}.")
    check_qnn_export_available(precision=precision)
    if precision != "fp16" and calibration_data is None:
        raise ValueError(
            f"QNN {precision.upper()} export requires calibration data. Pass data='path/to/data.yaml' "
            "or omit data to use the default calibration dataset."
        )

    from .onnx import export_onnx

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    family = metadata.get("model_family")
    raw = None
    if precision == "w8a8" and family != "rfdetr":
        # ADR 0034: keep pixel coordinates and class scores off the same scale.
        from .exporter import (
            _PicoDetRawHeadsWrapper,
            _PPYOLOERawHeadsWrapper,
            _YOLO9RawHeadsWrapper,
            _YOLONASExportWrapper,
            _YOLONASRawHeadsWrapper,
        )

        trace_model = (
            nn_model.model if isinstance(nn_model, _YOLONASExportWrapper) else nn_model
        )
        # The PP-YOLOE wrapper already fuses RepVGG blocks on its own copy.
        if family != "ppyoloe":
            trace_model = _fuse_reparam_copy(trace_model)
        if family == "yolonas":
            raw = _YOLONASRawHeadsWrapper(trace_model, "detect")
        elif family == "ppyoloe":
            raw = _PPYOLOERawHeadsWrapper(trace_model)
        elif family == "picodet":
            raw = _PicoDetRawHeadsWrapper(trace_model)
        elif family == "yolo9_e2e":
            raw = _YOLO9RawHeadsWrapper(
                trace_model,
                towers=("one_to_one_anchor_convs", "one_to_one_class_convs"),
            )
        elif family == "yolo9":
            raw = _YOLO9RawHeadsWrapper(trace_model)
        else:
            raise ValueError(f"No QNN W8A8 raw head layout for {family}.")
        offset = (
            raw.model.heads.grid_cell_offset
            if family == "yolonas"
            else raw.grid_cell_offset
        )
        trace_model = raw.eval()
    else:
        trace_model = _fuse_reparam_copy(nn_model)
    trace_dummy = dummy
    if nhwc and getattr(dummy, "ndim", 0) == 4:
        trace_model = build_nhwc_wrapper(trace_model)
        trace_dummy = dummy.permute(0, 2, 3, 1).contiguous()

    qnn_metadata = dict(metadata)
    qnn_metadata.update(
        {
            "format": "qnn",
            "input_layout": "nhwc" if nhwc else "nchw",
            "precision": precision,
            "qnn_precision": precision,
            "qnn_target": target.name,
            "qnn_soc_model": target.soc_model,
            "qnn_htp_arch": target.htp_arch or "",
            "half": str(precision == "fp16"),
            "dynamic": "False",
        }
    )

    if raw is not None:
        qnn_metadata.update(
            output_layout=raw.output_layout,
            strides=json.dumps(raw.strides),
            reg_max=str(raw.reg_max),
            grid_cell_offset=str(offset),
            output_names=json.dumps(raw.output_names),
            output_windows=json.dumps(raw.output_windows),
        )

    with tempfile.TemporaryDirectory(
        prefix=f".{output.stem}_qnn_",
        dir=str(output.parent),
    ) as tmpdir:
        tmp = Path(tmpdir)
        fp32_onnx = str(tmp / "model_fp32.onnx")
        logger.info("Step 1/3: Exporting static FP32 ONNX graph (%s)", fp32_onnx)
        with _prefer_native_grid_sample(enabled=int(opset) >= 16):
            trace = export_onnx
            options = {"dynamic": False}
            if raw is not None:
                from .onnx import _export_onnx_graph

                trace = _export_onnx_graph
                options = {
                    "input_names": ["images"],
                    "output_names": list(raw.output_names),
                    "dynamic_axes": None,
                }
            trace(
                trace_model,
                trace_dummy,
                output_path=fp32_onnx,
                opset=opset,
                simplify=simplify,
                half=False,
                metadata=qnn_metadata,
                **options,
            )
        _strip_identity_nodes(fp32_onnx)
        _fold_neg_inf_pad_into_maxpool(fp32_onnx)
        _strip_identity_resize(fp32_onnx)
        _rewrite_stride1_avgpool_to_dwconv(fp32_onnx)
        _rewrite_degenerate_dilated_conv_to_1x1(fp32_onnx)
        _rewrite_stack_reduce_sum_to_add(fp32_onnx)
        if precision == "fp16":
            # Folding Conv->ReLU->Mul->Add into Conv->Clip(min=c) cuts S25 FP16
            # latency by ~20%, but under QNN quantized (W8A16/W8A8) QDQ, ORT
            # copies Clip's range onto Conv and Hexagon HTP then fuses
            # Conv->Clip->Concat using Concat's wider floor, silently dropping
            # the activation clamp on HGNetv2 backbones.
            _fold_conv_relu_affine_to_clip(fp32_onnx)
        _fold_1x1_depthwise_conv_to_mul_add(fp32_onnx)
        _rewrite_mask_einsum_to_nhwc_matmul(fp32_onnx)

        compile_input = fp32_onnx
        if precision != "fp16":
            _split_reducesum_keepdims0(fp32_onnx)
            assert calibration_data is not None
            qdq_onnx = str(tmp / f"model_{precision}_qdq.onnx")
            logger.info(
                "Step 2/3: Quantizing ONNX graph to QNN %s (QDQ)", precision.upper()
            )
            compile_input = _quantize_qnn_int8(
                fp32_onnx,
                qdq_onnx,
                precision=precision,
                calibration_data=calibration_data,
                nhwc=nhwc,
                calibrate_method=calibrate_method,
                per_channel=per_channel,
                nodes_to_exclude=nodes_to_exclude,
                share_concat_layout_qparams=(
                    metadata.get("model_family") in _QNN_SHARED_CONCAT_QPARAM_FAMILIES
                ),
                balance_kernels=(
                    metadata.get("model_family"),
                    metadata.get("size"),
                    metadata.get("task"),
                )
                in {("yolo9", "t", "detect"), ("dfine", "n", "segment")},
                wide_activation_nodes=(
                    _QNN_W8A8_WIDE_NODES.get(metadata.get("model_family"))
                    if metadata.get("task", "detect") == "detect"
                    else None
                ),
            )
        else:
            logger.info("Step 2/3: Skipping quantization (QNN FP16 mode)")

        logger.info(
            "Step 3/3: Compiling QNN EPContext binary for %s (%s, %s)",
            target.name,
            target.description,
            precision.upper(),
        )
        return compile_qnn_context(
            compile_input,
            str(output),
            target=target,
            precision=precision,
            metadata=qnn_metadata,
            optimization_mode=optimization_mode,
            provider_options=provider_options,
        )


__all__ = [
    "DEFAULT_QNN_OPSET",
    "DEFAULT_QNN_OPTIMIZATION_MODE",
    "DEFAULT_QNN_PRECISION",
    "DEFAULT_QNN_TARGET",
    "QNN_EP_NAME",
    "QNN_TARGETS",
    "QNN_TARGET_ALIASES",
    "QnnTarget",
    "build_nhwc_wrapper",
    "check_qnn_export_available",
    "compile_qnn_context",
    "export_qnn",
    "register_qnn_ep",
    "resolve_qnn_precision",
    "resolve_qnn_target",
]
