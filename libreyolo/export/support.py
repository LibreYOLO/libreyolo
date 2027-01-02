"""Canonical export support tiers for model, task, and format combinations."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Optional

from ..tasks import TASKS

Tier = Literal["validated", "available", "blocked"]
EXPORT_FORMATS = (
    "onnx",
    "torchscript",
    "executorch",
    "tensorrt",
    "openvino",
    "paddle",
    "mnn",
    "rknn",
    "axelera",
    "qnn",
    "ncnn",
    "tflite",
    "coreml",
    "coreai",
)


@dataclass(frozen=True)
class SupportEntry:
    """Support status and user-facing context for one export combination."""

    tier: Tier
    reason: str = ""
    #: The major.minor release LINE in which the capability first ships, not
    #: an exact tag: "1.5" covers 1.5.0 and its point releases, so rows that
    #: land between the .0 tag and the next point release stay truthful.
    since: str | None = None
    constraint: str | None = None


SUPPORT: dict[tuple[str, str, str], SupportEntry] = {}


def _add(
    tier: Tier,
    families: tuple[str, ...],
    tasks: tuple[str, ...],
    formats: tuple[str, ...],
    *,
    reason: str = "",
    since: str | None = None,
    constraint: str | None = None,
) -> None:
    entry = SupportEntry(tier, reason, since, constraint)
    keys = [
        (family, task, fmt) for family in families for task in tasks for fmt in formats
    ]
    seen: set[tuple[str, str, str]] = set()
    duplicates = []
    for key in keys:
        if key in SUPPORT or key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        rendered = ", ".join(repr(key) for key in duplicates)
        raise ValueError(f"Duplicate export support entries: {rendered}")
    for key in keys:
        SUPPORT[key] = entry


_add("available", ("gtr",), ("detect", "pose"), ("onnx", "torchscript"),
     reason="Portable gated recurrence with fixed input resolution.",
     constraint="FP32; static square input; no custom CUDA plugin")

_add("blocked", ("gtr",), ("detect", "pose"),
     tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "axelera", "qnn")),
     reason="GTR currently implements only portable ONNX, TorchScript, and QNN export.")

_add("available", ("gtr",), ("obb",), ("onnx", "torchscript"),
     reason="Portable gated recurrence with fixed 1024px input; NMS-free rotated boxes.",
     constraint="FP32; static square input; no custom CUDA plugin")

_add("blocked", ("gtr",), ("obb",),
     tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "axelera", "qnn")),
     reason="GTR currently implements only portable ONNX, TorchScript, and QNN export.")

_add("available", ("gtr",), ("depth",), ("onnx", "torchscript"),
     reason="Portable gated recurrence emitting a fixed-canvas inverse-depth map.",
     constraint="FP32; static square input; batch 1; no custom CUDA plugin")

_add("blocked", ("gtr",), ("depth",),
     tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "axelera", "qnn")),
     reason="GTR currently implements only portable ONNX, TorchScript, and QNN export.")

_add("available", ("gtr",), ("semantic",), ("onnx", "torchscript"),
     reason="Portable gated recurrence; the graph slides 1024px windows over a fixed canvas.",
     constraint="FP32; static 1024x2048 canvas; images are letterboxed into it")

_add("blocked", ("gtr",), ("semantic",),
     tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "axelera", "qnn")),
     reason="GTR currently implements only portable ONNX, TorchScript, and QNN export.")

_add("available", ("gtr",), ("segment",), ("onnx", "torchscript"),
     reason="Portable gated recurrence with fixed input resolution; raw mask logits.",
     constraint="FP32; static square input; no custom CUDA plugin")

_add("blocked", ("gtr",), ("segment",),
     tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "axelera", "qnn")),
     reason="GTR currently implements only portable ONNX, TorchScript, and QNN export.")

_add("blocked", ("gtr",), ("detect", "pose", "obb", "depth", "semantic", "segment"), ("axelera",),
     reason=(
         "Out of scope for Metis: GTR's backbone is a ViT (host only), and its "
         "multi-scale neck (the only convolutional share, at most ~48% of GTR-s "
         "detect's MACs) puts a channel LayerNorm after every convolution "
         "(GTR-s: 30 convolutions, 30 LayerNorm2d). LayerNorm does not quantize "
         "with SDK 1.9, so a hybrid would need ~30 single-convolution parts with "
         "the host in between."
     ))

_add(
    "validated",
    ("loopdvr",),
    ("detect", "segment", "pose"),
    ("onnx", "torchscript"),
    reason=(
        "Looped ViT + recurrent decoder with fixed 640x640 input; native and "
        "exported detect/segment/pose parity is covered by test_loopdvr.py."
    ),
    constraint="FP32; static square input; no custom CUDA plugin",
)

_add(
    "blocked",
    ("loopdvr",),
    ("detect", "segment", "pose"),
    tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "torchscript", "qnn")),
    reason="LoopDVR currently implements only portable ONNX, TorchScript, and QNN export.",
)

_LIBREYOLO26_TASKS = ("detect", "segment", "pose", "obb", "classify")
_add(
    "validated",
    ("libreyolo26",),
    _LIBREYOLO26_TASKS,
    ("onnx", "torchscript", "openvino"),
    reason=(
        "Decoded outputs before NMS. The released n weights find the same objects as "
        "PyTorch in all five tasks (tests/e2e/test_libreyolo26.py)."
    ),
    since="1.10",
    constraint=(
        "Fixed input size. Pose decodes the keypoints of the 300 best candidates "
        "inside the graph"
    ),
)
_add(
    "validated",
    ("libreyolo26",),
    _LIBREYOLO26_TASKS,
    ("tensorrt",),
    reason=(
        "The released n weights find the same objects as PyTorch in all five tasks "
        "(tests/e2e/test_libreyolo26.py). On COCO subsets, FP16 costs detection and "
        "pose at most 0.15 mAP."
    ),
    since="1.10",
    constraint="TensorRT 10.16 FP16 on RTX 5070 Ti, batch 1, fixed input size",
)
_add(
    "validated",
    ("libreyolo26",),
    ("detect", "classify"),
    ("ncnn",),
    reason="The released n weights give the same results as PyTorch within 0.01 px on CPU.",
    since="1.10",
    constraint="CPU, batch 1, fixed input size",
)
_add(
    "available",
    ("libreyolo26",),
    _LIBREYOLO26_TASKS,
    ("coreml",),
    reason="ML Program conversion tested on Linux. Apple runtime parity unverified.",
    constraint="Fixed RGB image, batch 1, nms=False",
)
_add(
    "blocked",
    ("libreyolo26",),
    ("segment", "pose", "obb"),
    ("ncnn",),
    reason="The heads of these tasks use operations that PNNX does not convert. Use ONNX or OpenVINO.",
)
_add(
    "blocked",
    ("libreyolo26",),
    _LIBREYOLO26_TASKS,
    ("rknn", "axelera", "qnn", "coreai"),
    reason="Not tested yet for LibreYOLO26. Use ONNX, OpenVINO, TorchScript, TensorRT or TFLite.",
)
_add(
    "validated",
    ("libreyolo26",),
    _LIBREYOLO26_TASKS,
    ("tflite", "executorch", "mnn"),
    reason="CPU predictions match PyTorch on released n weights (tests/e2e/test_libreyolo26.py).",
    since="1.10",
    constraint="FP32, batch 1, fixed input size",
)
_add(
    "validated",
    ("libreyolo26",),
    ("detect", "segment", "classify"),
    ("paddle",),
    reason="CPU predictions match PyTorch on released n weights (tests/e2e/test_libreyolo26.py).",
    since="1.10",
    constraint="Windows CPU, Python 3.11, PaddlePaddle 2.6.2, X2Paddle 1.6.0, ONNX 1.17, FP32, batch 1, fixed input size",
)
_add(
    "blocked",
    ("libreyolo26",),
    ("pose",),
    ("paddle",),
    reason="X2Paddle produces incompatible batch and candidate axes at the pose concatenation.",
)
_add(
    "blocked",
    ("libreyolo26",),
    ("obb",),
    ("paddle",),
    reason="X2Paddle 1.6.0 does not support Atan in the oriented box decoder.",
)

# Existing parity-backed paths. New validated rows must land with a parity test.
_add(
    "validated",
    ("convnextv2",),
    ("classify",),
    ("onnx", "torchscript"),
    reason=(
        "Native and exported logits, probabilities, labels, and preprocessing "
        "are covered by test_convnextv2_export.py."
    ),
    since="1.5",
    constraint="FP32; 224px ImageNet-1K classifiers; Atto CPU runtime parity",
)
_add(
    "validated",
    ("convnextv2",),
    ("classify",),
    ("ncnn",),
    reason=(
        "A random Atto classifier with nonzero GRN parameters is covered by "
        "two-input raw logit parity, factory reload, metadata, and public "
        "probability parity in tests/e2e/test_ncnn_round17.py."
    ),
    since="1.10",
    constraint=(
        "PNNX/NCNN 20261020 CPU FP32, batch 1, fixed 224x224 input; two-input "
        "raw parity, factory reload, metadata, and public predict parity"
    ),
)
_add(
    "validated",
    ("convnextv2",),
    ("classify",),
    ("openvino",),
    reason=(
        "Native and exported logits, probabilities, labels, and preprocessing "
        "are covered by test_convnextv2_export.py, with nonzero GRN parameters."
    ),
    since="1.10",
    constraint="OpenVINO 2026.5 CPU FP32, batch 1, fixed square input",
)
_add(
    "validated",
    ("convnextv2",),
    ("classify",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture with nonzero GRN parameters "
        "covers XNNPACK conversion, runtime execution, per-output logits "
        "parity, metadata, and public probability cosine plus top-1 parity "
        "in tests/e2e/test_executorch.py."
    ),
    since="1.10",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("onnx", "torchscript", "tflite"),
    since="1.3",
)
_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("paddle",),
    reason=(
        "The trained LibreYOLO9t checkpoint is covered by raw-output, "
        "metadata, factory reload, and public detection parity in "
        "tests/e2e/test_paddle.py."
    ),
    since="1.5",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; WSL2 Ubuntu 22.04"
    ),
)
_add(
    "blocked",
    ("rfdetr",),
    ("detect", "segment", "pose", "obb"),
    ("paddle",),
    reason=(
        "RF-DETR requires ONNX opset 17 and GridSample, while X2Paddle 1.6.0 "
        "accepts opset 15 or lower and has no GridSample mapper."
    ),
)
_add(
    "validated",
    ("yolo9_e2e", "ec", "rtdetrv4", "dfine", "deim", "deimv2"),
    ("detect",),
    ("paddle",),
    reason=(
        "Representative trained checkpoints have Paddle conversion, CPU "
        "runtime reload, raw-output parity, and matched public detection "
        "parity in tests/e2e/test_paddle.py."
    ),
    since="1.5",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; WSL2 Ubuntu 22.04"
    ),
)
_add(
    "validated",
    ("yolo9_p2",),
    ("detect",),
    ("paddle",),
    reason=(
        "A YOLO9-P2-T conversion initialized from the SHA-256-pinned trained "
        "LibreYOLO9t checkpoint has raw-output and public detection parity; "
        "tests/e2e/test_paddle.py validates conversion, not P2 task accuracy."
    ),
    since="1.5",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; WSL2 Ubuntu 22.04"
    ),
)
_add(
    "validated",
    ("ec",),
    ("pose", "segment"),
    ("paddle",),
    reason=(
        "Trained LibreECs pose and segmentation checkpoints have Paddle CPU "
        "raw-output parity plus task-aware public keypoint or mask parity in "
        "tests/e2e/test_paddle.py."
    ),
    since="1.5",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; WSL2 Ubuntu 22.04"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("detect", "pose"),
    ("paddle",),
    reason=(
        "Paddle CPU conversion, multi-output raw parity, and task-aware "
        "public detection/keypoint parity are covered in "
        "tests/e2e/test_paddle.py."
    ),
    since="1.5",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; WSL2 Ubuntu 22.04"
    ),
)
_add(
    "validated",
    ("yolox",),
    ("detect",),
    ("paddle",),
    reason=(
        "The trained LibreYOLOXt and LibreYOLOXs checkpoints have Paddle CPU "
        "raw-output parity on a random probe and a real image, metadata, "
        "factory reload, and public detection parity in tests/e2e/test_paddle.py."
    ),
    since="1.10",
    constraint=(
        "X2Paddle 1.6.0, PaddlePaddle 2.6.2 CPU on Python 3.11 or earlier, ONNX 1.17/opset 15, FP32, "
        "batch 1, fixed square input; measured on YOLOX-t at 416 and YOLOX-s at 640; "
        "YOLOX-n misses raw parity on near-black input, as ONNX Runtime does; native Windows 11"
    ),
)
_add(
    "blocked",
    ("rtdetr", "rtdetrv2"),
    ("detect",),
    ("paddle",),
    reason=(
        "The trained graphs require ONNX GridSample at opset 16 or newer, "
        "while X2Paddle 1.6.0 accepts opset 15 or lower."
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("segment",),
    ("paddle",),
    reason=(
        "The trained LibreDFINEn segmentation graph converts and reloads, "
        "but mask-logit relative RMS error is 3.52% and minimum matched-mask "
        "IoU is only 0.582."
    ),
)
_add(
    "validated",
    ("efficientdet",),
    ("detect",),
    ("onnx", "torchscript"),
    reason=(
        "The official Apache-2.0 D0 checkpoint is covered by one-output "
        "artifact reload, metadata, runtime execution, and matched public "
        "post-NMS detection parity in tests/e2e/test_efficientdet_export.py."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed per-variant square input",
)
_add(
    "validated",
    ("efficientdet",),
    ("detect",),
    ("openvino",),
    reason=(
        "The official Apache-2.0 D0 checkpoint is covered by one-output "
        "artifact reload, metadata, OpenVINO CPU execution, and matched public "
        "post-NMS detection parity in tests/e2e/test_efficientdet_export.py."
    ),
    since="1.5",
    constraint=(
        "OpenVINO 2026.2, FP32, batch 1, fixed per-variant square input on CPU"
    ),
)
_add(
    "validated",
    ("efficientdet",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "The official Apache-2.0 D0 checkpoint is covered by engine build, "
        "artifact reload, metadata, runtime execution, and matched public "
        "post-NMS detection parity in tests/e2e/test_efficientdet_export.py."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16, FP32, batch 1, fixed per-variant square input; "
        "TensorRT's ITopK limit uses 3840 candidates instead of the native "
        "5000-candidate budget"
    ),
)
_add(
    "validated",
    ("yolo9", "rfdetr"),
    ("detect",),
    ("executorch",),
    reason=(
        "Runtime and raw-output parity are covered in "
        "tests/e2e/test_executorch.py; trained-checkpoint detection parity is "
        "covered by its external-data flagship test."
    ),
    since="1.3",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("yolo9", "rfdetr"),
    ("detect",),
    ("mnn",),
    reason=(
        "Trained-checkpoint conversion, fresh artifact reload, MNN CPU "
        "execution, metadata, and matched post-NMS detection parity are "
        "covered in tests/e2e/test_mnn.py."
    ),
    since="1.5",
    constraint="MNN 3.6.1, CPU, FP32, batch 1, fixed NCHW input shape",
)
_add(
    "validated",
    (
        "yolo9_e2e",
        "ec",
        "rtdetr",
        "rtdetrv2",
        "rtdetrv4",
        "dfine",
        "deim",
        "yolonas",
    ),
    ("detect",),
    ("mnn",),
    reason=(
        "Trained-checkpoint conversion, fresh artifact reload, MNN CPU "
        "execution, metadata, and matched post-NMS detection parity are "
        "covered in tests/e2e/test_mnn.py."
    ),
    since="1.5",
    constraint="MNN 3.6.1, CPU, FP32, batch 1, fixed NCHW input shape",
)
_add(
    "validated",
    ("yolo9_p2",),
    ("detect",),
    ("mnn",),
    reason=(
        "Conversion, fresh artifact reload, MNN CPU execution, metadata, and "
        "one-to-one public detection parity are covered with a deterministic "
        "strengthened-head fixture in tests/e2e/test_mnn.py."
    ),
    since="1.5",
    constraint="MNN 3.6.1, CPU, FP32, batch 1, fixed NCHW input shape",
)
_add(
    "available",
    ("deimv2",),
    ("detect",),
    ("mnn",),
    reason=(
        "The trained atto checkpoint converts, reloads, executes on MNN CPU, "
        "and preserves post-NMS detections, but the intermediate ONNX route "
        "has incomplete query-level score parity."
    ),
    since="1.5",
    constraint="MNN 3.6.1, CPU, FP32, batch 1, fixed NCHW input shape",
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("onnx", "torchscript"),
    reason=(
        "The raw graph emits the decoded (boxes, scores) pair. TorchScript "
        "reproduces eager output exactly and ONNX to ~1e-3 px on boxes and "
        "~1e-7 on scores; public post-NMS detections match on batch 1 and 2 "
        "(tests/e2e/test_ppyoloe_export.py)."
    ),
    since="1.5",
    constraint="Fixed 640 canvas, FP32, batch 1 and 2",
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "Real engine build and inference, not an ONNX parse. A fixed-shape "
        "FP32 engine matches native post-NMS boxes to ~3e-02 px. Two "
        "limitations are deliberate: FP16 engines drift box localization "
        "materially on this head, and a dynamic-batch profile diverges at "
        "batch 2, so the validated claim is FP32 at fixed batch 1. OpenVINO "
        "carries the batch-1-and-2 compiled-backend coverage."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16, FP32 engine (half=False), fixed 640 canvas, fixed batch 1"
    ),
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("openvino",),
    reason=(
        "CPU FP32 conversion, raw two-tensor parity, factory reload and "
        "matching public post-NMS detections."
    ),
    since="1.5",
    constraint="OpenVINO CPU FP32, fixed 640 canvas, batch 1 and 2",
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("executorch",),
    reason=(
        "The published s checkpoint converts through XNNPACK, reloads, keeps "
        "raw boxes within 1e-2 px and scores within 5e-5 with a 100x "
        "two-input signal margin, and matches public post-NMS detections; a "
        "4-class head sliced from it matches too "
        "(tests/e2e/test_ppyoloe_export.py)."
    ),
    since="1.10",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, fixed 640 canvas, batch 1; "
        "SHA-pinned source-hosted s checkpoint"
    ),
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("ncnn",),
    reason=(
        "The published s checkpoint converts through PNNX, reloads, keeps raw "
        "boxes within 1e-2 px and scores within 5e-5 with a 20x two-input "
        "signal margin, and matches public post-NMS detections; a 4-class "
        "head sliced from it matches too (tests/e2e/test_ppyoloe_export.py)."
    ),
    since="1.10",
    constraint=(
        "PNNX/NCNN 20261020 CPU FP32, fixed 640 canvas, batch 1; SHA-pinned "
        "source-hosted s checkpoint"
    ),
)
_add(
    "available",
    ("yolo9", "yolo9_e2e", "yolonas", "picodet"),
    ("detect",),
    ("rknn",),
    reason=(
        "Exact small variants passed RKNN Toolkit2 2.3.2 compilation, "
        "RK3588 PC-simulator raw-output gates, and matched post-NMS "
        "detections on a real image. Support is limited to YOLO9-t, "
        "YOLO9-E2E-t, YOLO-NAS-s, and PicoDet-s; on-device latency and "
        "parity have not been measured."
    ),
    constraint=(
        "RKNN Toolkit2 2.3.2, RK3588 PC simulator, vendor floating build, "
        "batch 1, fixed square input"
    ),
)
_add(
    "validated",
    (
        "ec",
        "picodet",
        "rtdetr",
        "rtdetrv2",
        "rtdetrv4",
        "yolo1",
        "yolo2",
        "yolo3",
        "yolo4",
        "yolo7",
        "yolo9_e2e",
        "yolox",
    ),
    ("detect",),
    ("executorch",),
    reason=(
        "Trained-checkpoint XNNPACK export, runtime execution, and matched "
        "post-NMS detection parity are covered by the external-data flagship "
        "test in tests/e2e/test_executorch.py."
    ),
    since="1.3",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "blocked",
    ("dfine",),
    ("detect",),
    ("executorch",),
    reason=(
        "Strict capture reaches an unsupported ContextVar read in deformable "
        "attention. Forcing the manual exported grid-sample path permits "
        "serialization, but ExecuTorch 1.2 runtime execution still fails with "
        "an invalid delegated tensor dimension order."
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("segment",),
    ("executorch",),
    reason=(
        "Strict capture reaches the same untraceable deformable-attention "
        "ContextVar read as detection. Forcing the manual capture path permits "
        "serialization, but ExecuTorch 1.2 runtime execution fails with an "
        "invalid delegated tensor dimension order."
    ),
)
_add(
    "blocked",
    ("deim",),
    ("detect",),
    ("executorch",),
    reason=(
        "The trained nano model captures, lowers, and serializes, but "
        "ExecuTorch 1.2 runtime execution fails with an invalid delegated "
        "tensor dimension order."
    ),
)
_add(
    "available",
    ("rtmdet",),
    ("detect",),
    ("executorch",),
    reason=(
        "The export-only graph unshares RTMDet's cross-level head convolutions "
        "to avoid duplicate XNNPACK batch-norm fusion parameter names. Full "
        "conversion, runtime execution, input sensitivity, deterministic "
        "random-weight raw parity, and detection parsing are covered."
    ),
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "blocked",
    ("deimv2",),
    ("detect",),
    ("executorch",),
    reason=(
        "The trained atto model captures, lowers, and serializes, but the "
        "ExecuTorch 1.2 runtime process terminates while executing forward."
    ),
)
_add(
    "validated",
    ("yolo9_p2", "yolonas"),
    ("detect",),
    ("executorch",),
    reason=(
        "Deterministic input-sensitive fixtures cover XNNPACK conversion, "
        "runtime execution, per-output raw parity, metadata, and matched "
        "public post-NMS detection parity."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("ec",),
    ("pose",),
    ("executorch",),
    reason=(
        "Deterministic input-sensitive fixtures cover XNNPACK conversion, "
        "runtime execution, per-output raw parity, metadata, and public "
        "postprocessing parity for boxes plus keypoints."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("ec",),
    ("segment",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, per-output raw parity, metadata, and public "
        "postprocessing parity for boxes plus masks."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1; fixed input shape large "
        "enough for the top-300 query selection"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("pose",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, per-output raw parity, metadata, and matched "
        "public box and keypoint parity."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("convnext",),
    ("classify",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, per-output logits parity, metadata, and public "
        "probability cosine plus top-1 parity."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("nafnet", "realesrgan"),
    ("restore",),
    ("executorch",),
    reason=(
        "Deterministic input-sensitive fixtures cover XNNPACK conversion, "
        "runtime execution, per-output image parity, metadata, and public "
        "restored-image parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, per-output heatmap parity, metadata, and matched "
        "public point-coordinate and confidence parity."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed square input shape"
    ),
)
_add(
    "validated",
    ("efficientnetv2", "mobilenetv4", "resnet"),
    ("classify",),
    ("executorch",),
    reason=(
        "Trained-checkpoint XNNPACK logits cosine and top-1 parity are covered "
        "by the external-data flagship test in tests/e2e/test_executorch.py."
    ),
    since="1.3",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("pidnet",),
    ("semantic",),
    ("executorch",),
    reason=(
        "Trained-checkpoint XNNPACK semantic-mask parity is covered by the "
        "external-data flagship test in tests/e2e/test_executorch.py."
    ),
    since="1.3",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("lingbotvision",),
    ("semantic",),
    ("executorch",),
    reason=(
        "Trained-checkpoint XNNPACK semantic-mask parity is covered by the "
        "external-data flagship test in tests/e2e/test_executorch.py."
    ),
    since="1.4",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("dinov2",),
    ("semantic",),
    ("executorch",),
    reason=(
        "The real pretrained DINOv2 backbone has full XNNPACK conversion, "
        "runtime execution, input sensitivity, deterministic random-head raw "
        "parity, and public semantic-mask parity above 95% pixel agreement. "
        "This validates conversion compatibility, not trained task accuracy."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed 518x518 input shape"
    ),
)
_add(
    "available",
    ("dinov2",),
    ("embed",),
    ("executorch",),
    reason=(
        "The real pretrained DINOv2 backbone has full XNNPACK conversion, "
        "runtime execution, input sensitivity, embedding-vector parity, "
        "normalization, and result parsing coverage."
    ),
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed 224x224 input shape"
    ),
)
_add(
    "validated",
    ("segformer",),
    ("semantic",),
    ("executorch",),
    reason=(
        "The b0 graph has full XNNPACK conversion, runtime execution, input "
        "sensitivity, deterministic random-weight logits parity, and public "
        "semantic-mask parity above 95% pixel agreement. This validates "
        "conversion compatibility, not trained task accuracy; published "
        "pretrained weights are non-commercial and are not used."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape divisible by 32"
    ),
)
_add(
    "validated",
    ("depth_anything3",),
    ("depth",),
    ("executorch",),
    reason=(
        "The fixed-canvas graph exports raw depth and sky maps so LibreYOLO's "
        "runtime can apply the tensor-dependent sky correction and inverse-depth "
        "contract outside the portable graph. Conversion, runtime execution, "
        "raw-map parity, input sensitivity, and public depth-map parity above "
        "40 dB PSNR are covered."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed square input shape "
        "divisible by 14"
    ),
)
_add(
    "validated",
    ("depth_anything3",),
    ("depth",),
    ("onnx", "torchscript", "openvino", "tensorrt"),
    reason=(
        "A deterministic input-sensitive fixture covers opset-17 conversion, "
        "artifact reload, two-image raw depth/sky parity with a 20x "
        "signal/error guard, metadata, and public depth-map parity above "
        "40 dB PSNR."
    ),
    since="1.5",
    constraint=(
        "FP32, batch 1, fixed square input divisible by 14; TensorRT evidence "
        "uses TensorRT 10.16 and OpenVINO evidence uses OpenVINO 2026.2"
    ),
)
_add(
    "blocked",
    ("eomt",),
    ("semantic",),
    ("executorch",),
    reason=(
        "Strict torch.export capture fails on a data-dependent symbolic "
        "expression in the mask path before XNNPACK lowering."
    ),
)
_add(
    "validated",
    ("moge2",),
    ("normal",),
    ("executorch",),
    reason=(
        "Trained-checkpoint XNNPACK angular normal-map parity is covered by "
        "the external-data flagship test in tests/e2e/test_executorch.py."
    ),
    since="1.4",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed square input shape"
    ),
)
_add(
    "available",
    ("moge2",),
    ("normal",),
    ("ncnn",),
    reason=(
        "PNNX/NCNN 20260526 exports, reloads, and runs, but the measured "
        "two-image raw signal is only 4.5x conversion error; validation "
        "requires more than 20x."
    ),
)
_add(
    "blocked",
    ("moge2",),
    ("normal",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 flatbuffer-direct lowering cannot lower the encoder's "
        "cubic Resize because its input C/H/W signature remains dynamic."
    ),
)
_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("ncnn",),
    since="1.3",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed export canvas; trained MIT "
        "checkpoint covered by two-input raw parity, factory reload, metadata, "
        "and non-square public predict parity"
    ),
)
_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("tensorrt", "openvino"),
    reason=(
        "Runtime parity coverage lives in tests/e2e/test_tensorrt.py and "
        "tests/e2e/test_openvino.py."
    ),
    since="1.3",
)
_add(
    "blocked",
    ("yolo9",),
    ("segment",),
    EXPORT_FORMATS,
    reason="YOLO9 segmentation export is not supported; YOLO9 is detection-only in LibreYOLO.",
)
_add("validated", ("yolo9_p2",), ("detect",), ("onnx",), since="1.3")
_add(
    "validated",
    ("rfdetr",),
    ("detect",),
    ("onnx", "torchscript"),
    since="1.3",
)
_add(
    "validated",
    ("rfdetr",),
    ("detect",),
    ("tensorrt", "openvino"),
    reason=(
        "Runtime parity coverage lives in tests/e2e/test_tensorrt.py and "
        "tests/e2e/test_openvino.py."
    ),
    since="1.3",
)
_add(
    "blocked",
    ("rfdetr",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf emits a flatbuffer at the native 384x384 canvas, but LiteRT "
        "cannot allocate it because STRIDED_SLICE receives an input above its "
        "supported 5-D rank."
    ),
)
_add(
    "blocked",
    ("yolo1",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 emits an ONNX_EINSUM custom operation that LiteRT "
        "2.1.2 cannot prepare at the native 448x448 canvas."
    ),
)
_add(
    "validated",
    ("yolo9_e2e",),
    ("detect",),
    ("tflite",),
    reason=(
        "The trained LibreYOLO9E2Et checkpoint has raw-output and public "
        "predict parity in tests/e2e/test_tflite_round13.py (measured "
        "2026-11-01 on Linux)."
    ),
    since="1.7",
    constraint="onnx2tf 2.6.9 or newer, LiteRT 2.1.2, fixed 128x128 export canvas",
)
_add(
    "blocked",
    ("yolo9_p2",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.9 exports a runnable artifact, but public top-k class "
        "membership changes after LiteRT 2.1.2 conversion."
    ),
)
_add(
    "blocked",
    ("rtmdet",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 exports, reloads, and preserves raw output parity, but "
        "at the native 640x640 canvas public boxes fall to 0.911 IoU with "
        "29.9 px coordinate drift."
    ),
)
_add(
    "blocked",
    ("picodet",),
    ("detect",),
    ("tflite",),
    reason=(
        "LiteRT 2.1.2 cannot prepare the onnx2tf 2.6.7 artifact because a "
        "RESHAPE maps 19,200 input elements to 9,600 output elements."
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf flatbuffer-direct lowering crashes in GatherElements shape "
        "handling with an axis IndexError."
    ),
)
_add(
    "blocked",
    ("ec",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 emits an ONNX_LAYERNORMALIZATION custom operation that "
        "LiteRT 2.1.2 cannot prepare."
    ),
)
_add(
    "blocked",
    ("rtdetr",),
    ("detect",),
    ("tflite",),
    reason=(
        "LiteRT 2.1.2 rejects the onnx2tf 2.6.7 graph because a CONCATENATION "
        "receives incompatible 256 and 1 dimensions."
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("detect",),
    ("tflite",),
    since="1.5",
    constraint="fixed export canvas",
)
_add(
    "blocked",
    ("yolonas",),
    ("pose",),
    ("tflite",),
    reason=(
        "LiteRT rejects the converted pose graph because a CONCATENATION "
        "input has an unsupported/invalid tensor type."
    ),
)
_add(
    "validated",
    ("mobilenetv4", "convnext", "efficientnetv2", "resnet"),
    ("classify",),
    ("onnx", "torchscript"),
    since="1.3",
)
_add(
    "validated",
    ("vit",),
    ("classify",),
    ("onnx",),
    reason=(
        "A real AugReg ImageNet-1k checkpoint is covered by raw-logit and "
        "public probability parity in tests/unit/test_vit_export.py."
    ),
    since="1.5",
    constraint="FP32, fixed 224x224 input",
)
_add(
    "validated",
    ("deit",),
    ("classify",),
    ("onnx",),
    reason=(
        "The official DeiT-tiny checkpoint preserves upstream/native logits, "
        "exported raw logits, public probabilities, and top-1/top-5 results."
    ),
    since="1.5",
    constraint="CPU FP32, fixed 224x224 input; ONNX uses opset 17",
)
_add(
    "validated",
    ("deit",),
    ("classify",),
    ("torchscript",),
    reason=(
        "The official DeiT-tiny checkpoint preserves upstream/native logits, "
        "bit-exact exported raw logits and probabilities, and top-1/top-5 results."
    ),
    since="1.5",
    constraint="CPU FP32 with fixed 224x224 input",
)
_add(
    "validated",
    ("alexnet",),
    ("classify",),
    ("onnx",),
    reason=(
        "Tests cover raw logits plus ONNX Runtime artifact reload, public "
        "probabilities, metadata, and top-1 parity."
    ),
    since="1.5",
    constraint=(
        "FP32 at the native 224x224 input resolution; ONNX supports a dynamic "
        "batch axis"
    ),
)
_add(
    "validated",
    ("alexnet",),
    ("classify",),
    ("torchscript",),
    reason=(
        "Tests cover TorchScript artifact reload, public probabilities, "
        "metadata, and top-1 parity."
    ),
    since="1.5",
    constraint="FP32 at the native 224x224 input resolution",
)
_add(
    "validated",
    ("alexnet",),
    ("classify",),
    ("openvino",),
    reason=(
        "Official-checkpoint and deterministic-fixture runtime tests preserve "
        "probability cosine agreement and ordered top-k predictions."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32 at the fixed native 224x224 resolution",
)
_add(
    "validated",
    ("alexnet",),
    ("classify",),
    ("tensorrt",),
    reason=(
        "Official-checkpoint and deterministic-fixture runtime tests preserve "
        "probability cosine agreement and ordered top-k predictions."
    ),
    since="1.5",
    constraint="TensorRT 10.16 FP32 at the fixed native 224x224 resolution",
)
_add(
    "validated",
    ("swin",),
    ("classify",),
    ("onnx", "torchscript"),
    reason=(
        "The released Tiny ImageNet checkpoint is covered by artifact reload, "
        "trained-logit probability parity, metadata, and public top-1 parity "
        "in tests/e2e/test_swin_export.py."
    ),
    since="1.5",
    constraint="Swin V1 at its fixed 224x224 native input resolution",
)
_add(
    "validated",
    ("mobilenetv4", "convnext", "efficientnetv2", "resnet"),
    ("classify",),
    ("openvino",),
    since="1.5",
    constraint="fixed family-native input resolution",
)
_add(
    "validated",
    ("deit",),
    ("classify",),
    ("openvino",),
    reason=(
        "The official DeiT-tiny checkpoint preserves raw-logit and probability "
        "cosine above 0.999 with identical top-1/top-5 results."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32 with fixed 224x224 input",
)
_add(
    "validated",
    ("swin",),
    ("classify",),
    ("openvino",),
    reason=(
        "The released Tiny ImageNet checkpoint is covered by FP32 OpenVINO IR "
        "reload, trained probability cosine parity, metadata, and public "
        "top-1 parity in tests/e2e/test_swin_export.py."
    ),
    since="1.5",
    constraint="FP32 with a fixed 224x224 input resolution",
)
_add(
    "validated",
    ("mobilenetv4", "convnext", "efficientnetv2", "resnet"),
    ("classify",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with fixed family-native input resolution",
)
_add(
    "validated",
    ("deit",),
    ("classify",),
    ("tensorrt",),
    reason=(
        "The official DeiT-tiny checkpoint preserves finite raw logits, "
        "probability cosine above 0.999, and identical top-1/top-5 results."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16 FP16 on RTX 5070 Ti, fixed 224x224 batch-1 input, "
        "0.25 GiB tactic workspace"
    ),
)
_add(
    "validated",
    ("vgg",),
    ("classify",),
    ("onnx", "torchscript"),
    reason=(
        "A small-artifact PR-gate fixture covers conversion and raw-logit "
        "parity, while the official trained VGG-16 checkpoint covers native "
        "and backend probability/top-1 parity."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 224x224 input",
)
_add(
    "validated",
    ("vgg",),
    ("classify",),
    ("openvino", "tensorrt"),
    reason=(
        "The official trained VGG-16 checkpoint is covered by fixed-224 FP32 "
        "backend probability parity and identical public top-1 output."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 224x224 input",
)
_add(
    "validated",
    ("swin",),
    ("classify",),
    ("tensorrt",),
    reason=(
        "The released Tiny ImageNet checkpoint is covered by FP32 TensorRT "
        "engine reload, trained probability cosine parity, metadata, and "
        "public top-1 parity in tests/e2e/test_swin_export.py."
    ),
    since="1.5",
    constraint="FP32, batch 1, and a fixed 224x224 input resolution",
)
_add(
    "validated",
    ("clip", "siglip2"),
    ("classify",),
    ("onnx",),
    since="1.3",
    constraint="frozen-class labels and fixed input resolution",
)
_add(
    "validated",
    ("clip", "siglip2"),
    ("classify",),
    ("torchscript", "executorch", "tensorrt", "openvino"),
    reason=(
        "A deterministic input-sensitive frozen-class fixture covers artifact "
        "reload, two-input raw-logit parity with a 20x signal/error guard, "
        "metadata, class names, and public softmax/top-1 parity."
    ),
    since="1.5",
    constraint=(
        "batch 1, fixed square input, class set frozen at export time; "
        "SigLIP2 uses single-label softmax mode"
    ),
)
_add(
    "validated",
    ("siglip2",),
    ("classify",),
    ("tflite",),
    reason=(
        "A deterministic input-sensitive frozen-class fixture covers onnx2tf "
        "conversion, LiteRT reload, two-input raw-logit parity with a 20x "
        "signal/error guard, metadata, class names, and public softmax/top-1 parity."
    ),
    since="1.5",
    constraint=(
        "onnx2tf 2.6.7, LiteRT 2.1.2 CPU FP32, batch 1, fixed square input, "
        "class set frozen at export time, single-label softmax mode"
    ),
)
_add(
    "validated",
    ("pe",),
    ("classify", "embed"),
    ("onnx", "torchscript"),
    reason=(
        "Fixed-input graphs are compared against native PyTorch in "
        "tests/unit/test_pe_export.py: TorchScript reproduces native exactly "
        "(max_abs_diff 0.0) for the image-embed, frozen-class and fixed-frame "
        "video graphs; ONNX matches to 4.3e-07 (embed), 1.3e-07 (video) and "
        "1.5e-05 (classify, on logit_scale-amplified logits)."
    ),
    since="1.5",
    constraint=(
        "fixed square input; dynamic batch only. Video graphs have a static "
        "frame count -- a dynamic F is not advertised. The classify graph "
        "freezes the class set present at export time."
    ),
)
_add(
    "blocked",
    ("pe",),
    ("classify", "embed"),
    ("ncnn", "coreml", "coreai", "tflite", "paddle", "rknn"),
    reason=(
        "No parity-validated PE artifact exists for this runtime; the family "
        "ships only the ONNX and TorchScript graphs it was tested in."
    ),
)
_add(
    "blocked",
    ("clip",),
    ("classify",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 emits a LiteRT graph whose TRANSPOSE receives a rank-5 "
        "permutation for a rank-4 tensor."
    ),
)
_add(
    "blocked",
    ("clip", "siglip2"),
    ("classify",),
    ("ncnn", "coreml"),
    reason="No parity-valid frozen-class artifact is available for this runtime.",
)
_add(
    "blocked",
    ("dinov2",),
    ("classify",),
    ("ncnn", "tflite", "coreml"),
    reason="LibreDINOv2 classify export is not implemented for this format.",
)
_add(
    "validated",
    ("dinov2",),
    ("classify",),
    ("openvino",),
    reason=(
        "A deterministic input-sensitive fixture covers conversion, artifact "
        "reload, raw-logit parity, metadata, and public probability cosine "
        "plus top-1 parity."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32, batch 1, fixed 224x224 input",
)
_add(
    "available",
    ("dinov2",),
    ("classify",),
    ("tensorrt",),
    reason=(
        "A deterministic input-sensitive fixture exports, reloads, and runs, "
        "but changed-input logits carry only 2.2x more native signal than "
        "TensorRT 10.16 FP32 conversion error; validation requires more than 20x."
    ),
)
_add(
    "validated",
    ("dinov2",),
    ("classify",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, raw-logit parity, metadata, and public probability "
        "cosine plus top-1 parity."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "validated",
    ("clip", "siglip2"),
    ("embed",),
    ("onnx", "torchscript", "openvino", "tensorrt", "executorch"),
    reason=(
        "Deterministic input-sensitive image-tower fixtures cover artifact "
        "reload, two-input raw embedding parity with a 20x signal/error guard, "
        "metadata, normalization, and public embedding parity."
    ),
    since="1.5",
    constraint=(
        "FP32, batch 1, fixed family-native square input; ExecuTorch uses "
        "1.2/XNNPACK, TensorRT uses 10.16, and OpenVINO uses 2026.2"
    ),
)
_add(
    "blocked",
    ("clip",),
    ("embed",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 leaves unsupported pnnx.Expression nodes in the CLIP "
        "attention graph, so the generated NCNN network has no runnable input."
    ),
)
_add(
    "blocked",
    ("clip",),
    ("embed",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 emits a LiteRT graph whose TRANSPOSE receives a rank-5 "
        "permutation for a rank-4 tensor."
    ),
)
_add(
    "blocked",
    ("siglip2",),
    ("embed",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 leaves unsupported pnnx.Expression nodes in the SigLIP2 "
        "attention graph, so the generated NCNN network has no runnable input."
    ),
)
_add(
    "validated",
    ("siglip2",),
    ("embed",),
    ("tflite",),
    reason=(
        "A deterministic input-sensitive image-tower fixture covers onnx2tf "
        "conversion, LiteRT reload, two-input raw embedding parity with a 20x "
        "signal/error guard, metadata, normalization, and public embedding parity."
    ),
    since="1.5",
    constraint="onnx2tf 2.6.7, LiteRT 2.1.2 CPU FP32, batch 1, fixed square input",
)
_add(
    "blocked",
    ("clip", "siglip2"),
    ("embed",),
    ("coreml", "coreai"),
    reason="No parity-valid embedding artifact is available for this runtime.",
)
_add(
    "validated",
    ("dinov2",),
    ("embed",),
    ("onnx", "torchscript"),
    reason=(
        "The pretrained Apache-2.0 backbone covers artifact reload, two-input "
        "raw embedding parity with a 20x signal/error guard, metadata, "
        "normalization, and public embedding parity."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 224x224 input",
)
_add(
    "available",
    ("dinov2",),
    ("embed",),
    ("openvino",),
    reason=(
        "OpenVINO 2026.2 exports, reloads, and predicts, but 11.2% of embedding "
        "elements miss strict tolerance with maximum error 0.0124."
    ),
)
_add(
    "available",
    ("dinov2",),
    ("embed",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 exports, reloads, and predicts, but 0.52% of embedding "
        "elements miss strict tolerance with maximum error 0.00782."
    ),
)
_add(
    "blocked",
    ("dinov2",),
    ("embed",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 cannot lower the DINOv2 attention graph's batch-axis "
        "broadcasts and leaves an unsupported pnnx.Expression node."
    ),
)
_add(
    "validated",
    ("dinov2",),
    ("embed",),
    ("tflite",),
    reason=(
        "The pretrained Apache-2.0 backbone covers onnx2tf conversion, LiteRT "
        "reload, two-input raw embedding parity with a 20x signal/error guard, "
        "metadata, normalization, and public embedding parity."
    ),
    since="1.5",
    constraint="onnx2tf 2.6.7, LiteRT 2.1.2 CPU FP32, batch 1, fixed square input",
)
_add(
    "blocked",
    ("dinov2",),
    ("embed",),
    ("coreml", "coreai"),
    reason="No parity-valid embedding artifact is available for this runtime.",
)
_add(
    "blocked",
    ("birefnet", "feynobg"),
    ("matte",),
    ("ncnn",),
    reason=(
        "BiRefNet's decoder requires torchvision deformable convolution, "
        "which PNNX/NCNN cannot lower to a runnable graph."
    ),
)
_add(
    "blocked",
    ("birefnet",),
    ("matte",),
    ("executorch",),
    reason=(
        "Strict capture succeeds at the fixed 1024x1024 canvas, but ExecuTorch "
        "1.2 lowering has no out variant for torchvision::deform_conv2d."
    ),
)
_add(
    "blocked",
    ("feynobg",),
    ("matte",),
    ("executorch",),
    reason=(
        "The fixed 1024x1024 large graph exceeded the local conversion "
        "timebox while its working set grew past 4.7 GB; no .pte artifact was "
        "produced, so runtime parity remains untested."
    ),
)

# Explicitly permitted but not yet parity-validated combinations.
_add(
    "blocked",
    ("rfdetr",),
    ("segment",),
    ("tflite",),
    reason=(
        "onnx2tf 2.4.x assigns an invalid NHWC layout to the segmentation-head "
        "Einsum (78 channels versus the required 256), so conversion fails."
    ),
)
_add(
    "available",
    ("birefnet", "feynobg"),
    ("matte",),
    ("onnx",),
    reason=(
        "The opset-19 DeformConv graph exports, but ONNX Runtime's CPU "
        "provider has no DeformConv implementation for runtime parity."
    ),
)
_add(
    "blocked",
    ("birefnet", "feynobg"),
    ("matte",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 reaches the shared ONNX DeformConv node but cannot "
        "parse it because ModulatedDeformConv2d is absent from the plugin "
        "registry."
    ),
)
_add(
    "validated",
    ("birefnet",),
    ("matte",),
    ("torchscript",),
    since="1.4",
    constraint="fixed 1024x1024 input",
)
_add(
    "validated",
    ("feynobg",),
    ("matte",),
    ("torchscript",),
    since="1.5",
    constraint="fixed 1024x1024 input",
)
_add(
    "validated",
    ("ben2",),
    ("matte",),
    ("onnx", "torchscript"),
    reason=(
        "The trained MIT checkpoint is covered by fixed-shape export, CPU "
        "runtime reload, raw-logit parity, and public matte preprocessing."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 1024x1024 input",
)
_add(
    "blocked",
    ("rfdetr",),
    ("pose",),
    ("tflite",),
    reason=(
        "RF-DETR pose-x TFLite conversion exceeded the CPU timebox and 8 GB "
        "working memory without producing an artifact on this toolchain."
    ),
)
_add(
    "available",
    ("yolox", "yolo9", "yolo9_p2", "yolo9_e2e", "rtdetr", "rfdetr"),
    ("detect",),
    ("coreml",),
    reason="Conversion is available, but runtime parity requires a macOS runner.",
)
_add(
    "validated",
    ("dinov2", "eomt", "lingbotvision"),
    ("semantic",),
    ("openvino",),
    since="1.5",
    constraint="fixed family-native export canvas",
)
_add(
    "validated",
    ("dinov2", "eomt"),
    ("semantic",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed family-native export canvas",
)
_add(
    "available",
    ("lingbotvision",),
    ("semantic",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 FP32 exports, reloads, and predicts, but repeated "
        "builds produced raw-logit cosine as low as 0.9842, below the 0.999 "
        "promotion gate."
    ),
)
_add(
    "available",
    ("pidnet",),
    ("semantic",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 FP32 exports and runs, but repeated builds produced "
        "raw-logit cosine as low as 0.9970, below the 0.999 promotion gate."
    ),
)
_add(
    "validated",
    ("pidnet",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("pidnet",),
    ("semantic",),
    ("openvino",),
    since="1.5",
    constraint="fixed square input",
)
_add(
    "validated",
    ("ddrnet",),
    ("semantic",),
    ("onnx",),
    since="1.9",
    constraint=(
        "FP32 dense logits at a fixed canvas (stride 8; the backend resizes "
        "them bilinearly to the source and takes the argmax, as predict())"
    ),
)
_add(
    "available",
    ("ddrnet",),
    ("semantic",),
    ("openvino",),
    reason=(
        "OpenVINO CPU FP32 IR from the ONNX graph; predict() labels matched "
        "the native model on COCO images (s at 1024x1024, m at 1024x2048), "
        "not yet in the runtime parity suite."
    ),
    constraint="FP32, fixed canvas",
)
_add(
    "validated",
    ("unet",),
    ("semantic",),
    ("onnx",),
    since="1.7",
    constraint=(
        "fixed rectangle. Measured at the 512x1024 training crop: UNet-s "
        "exported and run through the factory reload at batch 1 gives raw-logit "
        "cosine 1.000000 vs eager and identical semantic masks on 3 COCO "
        "val2017 images. The 1024x2048 frame exports the same graph at a "
        "larger canvas but was not run here (host memory)"
    ),
)
_add(
    "validated",
    ("ppliteseg",),
    ("semantic",),
    ("onnx", "torchscript", "openvino", "tensorrt"),
    since="1.5",
    constraint=(
        "fixed native rectangle per size (512x1024 for t50/b50, 768x1536 for "
        "t75/b75). All four sizes were exported and run in each format: "
        "raw-logit cosine vs eager >= 0.999994 at batch 1 and batch 2 (ONNX is "
        "exact to 8e-05 max abs diff), and original-canvas semantic-mask "
        "agreement >= 99.6% through the factory reload. TensorRT 10.x FP32 "
        "engines were built and executed, not just parsed"
    ),
)
_add(
    "validated",
    ("l2cs",),
    ("gaze",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="head-only contract: each input image is one face crop",
)
_add(
    "validated",
    ("l2cs",),
    ("gaze",),
    ("executorch",),
    reason=(
        "A deterministic input-sensitive fixture covers XNNPACK conversion, "
        "runtime execution, two-head raw-logit parity, metadata, and public "
        "pitch/yaw parity for the fixed face-crop contract."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed 448x448 face crop"),
)
_add(
    "validated",
    ("depth_anything", "zipdepth"),
    ("depth",),
    ("executorch",),
    reason=(
        "Input-sensitive fixtures cover XNNPACK conversion, runtime execution, "
        "raw-depth parity with a 100x signal/error margin, metadata, and public "
        "depth-map parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape; "
        "Depth Anything uses the Apache-2.0 Small checkpoint"
    ),
)
_add(
    "validated",
    ("rfdetr",),
    ("segment", "pose", "obb"),
    ("executorch",),
    reason=(
        "Input-sensitive fixtures cover XNNPACK conversion, runtime execution, "
        "query-aligned raw-output parity with a 100x signal/error margin, "
        "metadata, and task-aware public boxes plus masks, keypoints, or OBB "
        "geometry parity."
    ),
    since="1.5",
    constraint=(
        "ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed task-native input "
        "shape; segment and pose use Apache-2.0 trained checkpoints"
    ),
)
_add(
    "validated",
    ("nafnet",),
    ("restore",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("nafnet",),
    ("restore",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed-resolution export canvas; "
        "two-input raw parity, factory reload, metadata, and public predict "
        "parity"
    ),
)
_add(
    "validated",
    ("nafnet",),
    ("restore",),
    ("openvino",),
    since="1.5",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("nafnet",),
    ("restore",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed-resolution export canvas",
)
_add(
    "blocked",
    ("nafnet",),
    ("restore",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 converts the fixed-canvas graph, but LiteRT 2.1.2 fails "
        "at invoke time because input tensor 4539 lacks data."
    ),
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("onnx",),
    since="1.4",
    constraint="dynamic spatial input",
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("torchscript",),
    since="1.4",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed-resolution export canvas; "
        "two-input raw parity, factory reload, metadata, and public predict "
        "parity"
    ),
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("openvino",),
    since="1.5",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed-resolution export canvas",
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("tflite",),
    since="1.4",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("quicksrnet",),
    ("restore",),
    ("onnx",),
    reason=(
        "A deterministic input-sensitive fixture covers dynamic-shape export, "
        "runtime reload, scale metadata, and native-versus-runtime pixel parity."
    ),
    since="1.5",
    constraint="FP32, dynamic spatial input",
)
_add(
    "validated",
    ("quicksrnet",),
    ("restore",),
    ("torchscript",),
    reason=(
        "A deterministic input-sensitive fixture covers fixed-canvas export, "
        "runtime reload, scale metadata, and native-versus-runtime pixel parity."
    ),
    since="1.5",
    constraint="FP32, fixed-resolution export canvas",
)
_add(
    "blocked",
    ("depth_anything",),
    ("depth",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 converts the DINOv2 depth graph, but LiteRT 2.1.2 "
        "cannot broadcast [1,3,3,32] and [1,72,72,32] in a generated ADD."
    ),
)
_add(
    "validated",
    ("yolox",),
    ("detect",),
    ("tflite",),
    since="1.4",
)
_add(
    "validated",
    ("pidnet",),
    ("semantic",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed export canvas; two-input raw "
        "parity, factory reload, metadata, and public predict parity"
    ),
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed 96x96 input; two-input raw "
        "parity, factory reload, metadata, and public predict parity"
    ),
)
_add(
    "validated",
    ("picosam3",),
    ("segment",),
    ("onnx",),
    since="1.4",
    constraint="raw fixed-96 ROI contract: roi_image -> mask_logits",
)
_add(
    "available",
    ("picosam3",),
    ("segment",),
    ("axelera",),
    since="1.7",
    reason=(
        "INT8 export of the raw ROI CNN compiled with Axelera's toolchain, under the "
        "same contract as ONNX (roi_image [1,3,96,96] -> mask_logits [1,1,96,96]); "
        "cutting the ROI from a box and pasting the logits back stay in Python. The "
        "stem's depthwise 3x3 on the image runs as an exact dense 3->3 conv. "
        "Supported, not validated: there are no ground-truth masks in the pairing, so "
        "the device is measured against FP32 (fidelity): on 2360 ground-truth-box "
        "ROIs of 297 COCO val2017 images, mask IoU vs FP32 0.968 and pixel "
        "agreement 0.992 (docs/axelera.md)."
    ),
    constraint=(
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed 96x96 ROI input; calibration ROIs cut from the dataset's "
        "ground-truth boxes (2 per image, 128 in total)"
    ),
)
_add(
    "blocked",
    ("picosam3",),
    ("segment",),
    tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "axelera")),
    reason="PicoSAM3 exports its raw ROI CNN through ONNX and Axelera only.",
)
_add(
    "validated",
    ("instanthmr",),
    ("mesh",),
    ("onnx",),
    since="1.7",
    constraint=(
        "raw fixed-288 person-crop contract: image, cliff_cond -> mhr_params, "
        "shape_params, cam_trans, joints_2d, joints_3d, vertices; mesh faces "
        "in metadata"
    ),
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed 96x96 input",
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("openvino",),
    since="1.5",
    constraint="fixed square input",
)
_add(
    "validated",
    ("zipdepth",),
    ("depth",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed-resolution export canvas",
)
_add(
    "validated",
    ("zipdepth",),
    ("depth",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a fixed-resolution export canvas; "
        "two-input raw parity, factory reload, metadata, and public predict "
        "parity"
    ),
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("onnx",),
    since="1.5",
    constraint="fixed-resolution batch-1 edge-probability canvas",
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("executorch",),
    reason=(
        "Deterministic input-sensitive fixtures cover XNNPACK conversion, "
        "runtime execution, two-image edge-probability parity, and metadata."
    ),
    since="1.5",
    constraint=("ExecuTorch 1.2, XNNPACK, CPU, FP32, batch 1, fixed input shape"),
)
_add(
    "blocked",
    ("teed", "dexined"),
    ("edge",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 leaves an unsupported Tensor.index channel-reversal node, "
        "so the generated NCNN network has no runnable input."
    ),
)
_add(
    "blocked",
    ("teed", "dexined"),
    ("edge",),
    ("coreai", "coreml"),
    reason=("This edge runtime has no parity-valid artifact for the requested format."),
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 and LiteRT 2.1.2 cover artifact reload, two-image raw "
        "edge-probability parity with a 20x signal/error guard, metadata, and "
        "public edge-map parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint="LiteRT 2.1.2 CPU FP32, batch 1, fixed input shape",
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("torchscript",),
    reason=(
        "Deterministic input-sensitive fixtures cover conversion, artifact "
        "reload, two-image raw edge-probability parity, metadata, and public "
        "edge-map parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint="TorchScript CPU FP32, batch 1, fixed input shape",
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("openvino",),
    reason=(
        "Deterministic input-sensitive fixtures cover conversion, artifact "
        "reload, two-image raw edge-probability parity, metadata, and public "
        "edge-map parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32, batch 1, fixed input shape",
)
_add(
    "validated",
    ("teed", "dexined"),
    ("edge",),
    ("tensorrt",),
    reason=(
        "Deterministic input-sensitive fixtures cover conversion, artifact "
        "reload, two-image raw edge-probability parity, metadata, and public "
        "edge-map parity above 40 dB PSNR."
    ),
    since="1.5",
    constraint="TensorRT 10.16 FP32, batch 1, fixed input shape",
)
_add(
    "validated",
    ("zipdepth",),
    ("depth",),
    ("openvino",),
    since="1.5",
    constraint="fixed-resolution export canvas",
)
_add(
    "available",
    ("zipdepth",),
    ("depth",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 FP32 exports, reloads, and predicts, but repeated "
        "builds produced raw depth PSNR as low as 30.27 dB, below the 40 dB "
        "promotion gate."
    ),
)
_add(
    "blocked",
    ("zipdepth",),
    ("depth",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 flatbuffer-direct conversion does not support the "
        "edge-mode Pad operation in ZipDepth's convex upsampler."
    ),
)
_add(
    "validated",
    ("picodet",),
    ("detect",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("picodet",),
    ("detect",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a permissively licensed trained "
        "checkpoint; two-input raw parity, factory reload, metadata, and "
        "public predict parity"
    ),
)
_add(
    "validated",
    (
        "picodet",
        "rtmdet",
        "yolo1",
        "yolo2",
        "yolo3",
        "yolo4",
        "yolo7",
        "yolo9_e2e",
        "yolo9_p2",
        "yolox",
    ),
    ("detect",),
    ("openvino",),
    since="1.5",
    constraint="fixed export canvas; YOLO1 requires 448x448",
)
_add(
    "validated",
    ("yolo2", "yolo3", "yolo4"),
    ("detect",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed export canvas",
)
_add(
    "validated",
    ("yolo1", "picodet", "rtmdet"),
    ("detect",),
    ("tensorrt",),
    since="1.5",
    constraint="TensorRT 10.16 FP32 with a fixed canvas; YOLO1 requires 448x448",
)
_add(
    "available",
    ("yolo7",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 FP32 exports and reloads, but the permissively licensed "
        "trained checkpoint changes the public top-k class membership."
    ),
)
_add(
    "available",
    ("yolo9_e2e",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "Repeated TensorRT 10.16 FP32 engine builds with the permissively "
        "licensed trained checkpoint alternate between public top-k class "
        "drift and parity."
    ),
)
_add(
    "available",
    ("yolo9_p2",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "TensorRT 10.16 FP32 exports and reloads, but the pinned permissive "
        "YOLO9 transfer fixture changes the public top-k class membership."
    ),
)
_add(
    "available",
    ("yolox",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "The permissively licensed trained checkpoint exports, reloads, and "
        "passes public predict parity, but normalized raw error is 1.6% and "
        "image signal is only 2.1 times the conversion error."
    ),
)
_add(
    "available",
    ("rtdetr",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "The permissively licensed trained checkpoint exports, reloads, and "
        "passes public predict parity, but normalized raw outputs drift by "
        "17% to 38% after TensorRT 10.16 conversion."
    ),
)
_add(
    "available",
    ("yolonas",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A deterministic synthetic trained fixture exports, reloads, and "
        "passes public predict parity, but image signal is only 4 to 5 times "
        "the TensorRT conversion error."
    ),
)
_add(
    "available",
    ("yolonas",),
    ("pose",),
    ("tensorrt",),
    reason=(
        "A deterministic synthetic trained fixture exports, reloads, and "
        "passes public predict parity, but image signal is only 2 to 6 times "
        "the TensorRT conversion error."
    ),
)
_add(
    "available",
    ("dfine",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained checkpoint exports and reloads, but "
        "public top-k class membership changes after TensorRT 10.16 FP32 "
        "conversion."
    ),
)
_add(
    "available",
    ("dfine",),
    ("segment",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained segmentation checkpoint exports and "
        "reloads, but public top-k class membership changes after TensorRT "
        "10.16 FP32 conversion."
    ),
)
_add(
    "available",
    ("deim",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained checkpoint exports, reloads, and "
        "passes public predict parity, but normalized raw output error is "
        "0.41%, above the 0.1% promotion gate."
    ),
)
_add(
    "available",
    ("rtdetrv2",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A deterministic synthetic fixture exports and reloads, but matched "
        "public boxes drift by at least 8 pixels and fall to 0.231 IoU."
    ),
)
_add(
    "available",
    ("rtdetrv4",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A deterministic synthetic fixture exports, reloads, and predicts, "
        "but repeated TensorRT 10.16 FP32 builds change public top-k class "
        "membership or box geometry; a measured reconstruction reached "
        "0 IoU with 50.4-pixel coordinate drift."
    ),
)
_add(
    "available",
    ("ec",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained checkpoint exports, reloads, and "
        "passes public predict parity, but normalized raw output error is "
        "1.2%, above the 0.1% promotion gate."
    ),
)
_add(
    "available",
    ("ec",),
    ("pose",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained pose checkpoint exports and reloads, "
        "but matched public boxes fall to 0.920 IoU with 1.43-pixel "
        "coordinate drift."
    ),
)
_add(
    "available",
    ("ec",),
    ("segment",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained segmentation checkpoint exports and "
        "reloads, but public top-k class membership changes."
    ),
)
_add(
    "available",
    ("rfdetr",),
    ("segment",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained segmentation checkpoint exports and "
        "reloads, but public top-k class membership changes."
    ),
)
_add(
    "available",
    ("rfdetr",),
    ("pose",),
    ("tensorrt",),
    reason=(
        "A published Apache-2.0 trained pose checkpoint exports and reloads, "
        "but matched public boxes fall to 0.704 IoU with 41.4-pixel "
        "coordinate drift."
    ),
)
_add(
    "available",
    ("rfdetr",),
    ("obb",),
    ("tensorrt",),
    reason=(
        "A deterministic synthetic OBB fixture exports and reloads, but "
        "public top-k class membership changes."
    ),
)
_add(
    "validated",
    ("yolo3", "yolo4"),
    ("detect",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with public-domain trained checkpoints; "
        "two-input raw parity, factory reload, metadata, and public predict "
        "parity"
    ),
)
_add(
    "blocked",
    ("yolo2",),
    ("detect",),
    ("ncnn",),
    reason=(
        "The public-domain trained checkpoint exports through PNNX 20260526, "
        "but NCNN 20260526 on Windows terminates the runtime with a native "
        "integer divide-by-zero during output extraction."
    ),
)
_add(
    "blocked",
    ("yolo2",),
    ("detect",),
    ("tflite",),
    reason=(
        "LiteRT 2.1.2 cannot prepare the onnx2tf 2.6.7 artifact because a "
        "RESHAPE maps 4,225 input elements to one output element."
    ),
)
_add(
    "blocked",
    ("yolo3",),
    ("detect",),
    ("tflite",),
    reason=(
        "A public-domain trained checkpoint exports, reloads, and preserves "
        "normalized raw parity, but public top-k class membership changes."
    ),
)
_add(
    "blocked",
    ("yolo4",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 exports and runs, but public boxes fall to 0 IoU with "
        "176 px coordinate drift on the deterministic full model."
    ),
)
_add(
    "validated",
    ("yolo7",),
    ("detect",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with a permissively licensed trained "
        "checkpoint; two-input raw parity, factory reload, metadata, and "
        "public predict parity"
    ),
)
_add(
    "blocked",
    ("yolo7",),
    ("detect",),
    ("tflite",),
    reason=(
        "The converted LiteRT graph changes decoded box coordinates beyond "
        "the detector parity tolerance."
    ),
)
_add(
    "validated",
    ("yolo9_e2e", "yolox"),
    ("detect",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with permissively licensed trained "
        "checkpoints; two-input raw parity, factory reload, metadata, and "
        "public predict parity"
    ),
)
_add(
    "available",
    ("yolo9_p2",),
    ("detect",),
    ("ncnn",),
    reason=(
        "The SHA-pinned MIT YOLO9 transfer fixture exports, reloads, and "
        "preserves raw NCNN parity, but changes near-noise public top-k "
        "classes and produces no detections above 0.05 on the bundled real "
        "image."
    ),
)
_add(
    "validated",
    ("yolo1",),
    ("detect",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "fixed 448x448 input; PNNX/NCNN 20260526 CPU FP32 with a public-domain "
        "trained checkpoint; two-input raw parity, factory reload, metadata, "
        "and public predict parity"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("detect", "pose"),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 with deterministic synthetic trained "
        "fixtures; two-input raw parity, factory reload, metadata, and public "
        "predict parity; pose additionally validates matched keypoints; this "
        "validates conversion, not task accuracy"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("detect", "pose"),
    ("openvino",),
    since="1.5",
    constraint="fixed export canvas",
)
_add(
    "validated",
    ("yolo2", "yolo3", "yolo4"),
    ("detect",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("yolo1", "yolo7", "yolo9_e2e", "yolox"),
    ("detect",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("yolo9_p2",),
    ("detect",),
    ("torchscript",),
    since="1.4",
)
_add(
    "validated",
    ("yolonas",),
    ("detect", "pose"),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "blocked",
    ("rtmdet",),
    ("detect",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 reports an unregistered nn.Conv2d layer and leaves the "
        "RTMDet NCNN graph without usable input blobs."
    ),
)
_add(
    "validated",
    ("rtmdet",),
    ("detect",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "blocked",
    ("rtmdet",),
    ("segment",),
    tuple(fmt for fmt in EXPORT_FORMATS if fmt != "axelera"),
    reason=(
        "RTMDet-Ins export is not supported yet; the dynamic-kernel mask "
        "decode has no exported-runtime contract. Use native PyTorch "
        "inference for task='segment'."
    ),
)
_add(
    "validated",
    ("swinir",),
    ("restore",),
    ("onnx", "torchscript", "openvino", "tflite"),
    since="1.5",
    constraint=(
        "fixed export canvas; raw-output and predict parity are validated when "
        "the source dimensions exactly match that canvas. Smaller sources are "
        "padded to the canvas before the exported transformer and can diverge "
        "from native variable-size inference."
    ),
)
_add(
    "validated",
    ("swinir",),
    ("restore",),
    ("tensorrt",),
    since="1.5",
    constraint=(
        "FP32 with a fixed export canvas; raw-output and predict parity are "
        "validated when the source dimensions exactly match that canvas."
    ),
)
_add(
    "blocked",
    ("swinir",),
    ("restore",),
    ("ncnn",),
    reason=(
        "PNNX writes NCNN artifacts after reporting unsupported 5-rank "
        "Permute operations, but the NCNN runtime process exits while loading "
        "or executing the resulting graph."
    ),
)
_add(
    "blocked",
    ("swinir",),
    ("restore",),
    ("executorch",),
    reason=(
        "The fixed-canvas graph captures, lowers, serializes, and reloads, but "
        "ExecuTorch 1.2 runtime execution fails in aten::alias_copy.out because "
        "the source and destination tensors have different dimension orders."
    ),
)
_add(
    "blocked",
    ("birefnet", "feynobg"),
    ("matte",),
    ("openvino",),
    reason=(
        "OpenVINO 2026.2 cannot lower the shared matte decoder's standard "
        "ONNX DeformConv-19 operation."
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("segment",),
    ("tflite",),
    reason=(
        "onnx2tf flatbuffer-direct lowering crashes in GatherElements shape "
        "handling with an axis IndexError."
    ),
)
_add(
    "blocked",
    ("rtdetrv4",),
    ("detect",),
    ("tflite",),
    reason=(
        "onnx2tf flatbuffer-direct lowering crashes in GatherElements shape "
        "handling with an axis IndexError at the native 640x640 canvas."
    ),
)
_add(
    "validated",
    ("dfine", "deim", "deimv2", "ec", "rtdetr", "rtdetrv2", "rtdetrv4"),
    ("detect",),
    ("torchscript",),
    since="1.4",
)
_add(
    "validated",
    ("dfine", "ec", "rtdetr"),
    ("detect",),
    ("onnx",),
    since="1.4",
)
_add(
    "validated",
    ("detr",),
    ("detect",),
    ("onnx", "torchscript"),
    reason=(
        "Official-checkpoint raw outputs and public predict results are covered "
        "by native, ONNX Runtime, and TorchScript parity tests."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed square input",
)
_add(
    "validated",
    ("deformable_detr",),
    ("detect",),
    ("onnx",),
    reason=(
        "All five official ResNet-50 variants preserve raw-logit, box, and "
        "public prediction parity through ONNX Runtime at a fixed square canvas."
    ),
    since="1.5",
    constraint="FP32, fixed square input, ONNX opset 17",
)
_add(
    "validated",
    ("dinodetr",),
    ("detect",),
    ("onnx",),
    reason=(
        "All three official ResNet-50 and Swin-L variants preserve raw-logit, "
        "box, and public prediction parity through ONNX Runtime."
    ),
    since="1.5",
    constraint="FP32, fixed square input, ONNX opset 17",
)
_add(
    "validated",
    ("lwdetr",),
    ("detect",),
    ("onnx", "torchscript"),
    reason=(
        "Runtime parity checked against native PyTorch on the same device: "
        "identical class ids and detection counts, scores within 3e-6 (ONNX) "
        "and 6e-8 (TorchScript)."
    ),
    since="1.5",
)
for _fmt, _constraint in (
    ("onnx", "FP32, fixed 800x800 input, ONNX opset 17"),
    ("torchscript", "FP32, fixed 800x800 input"),
):
    _add(
        "validated",
        ("ppdoclayoutv3",),
        ("detect",),
        (_fmt,),
        reason=(
            "Raw logits, boxes and reading-order votes match native PyTorch "
            "(TorchScript exactly, ONNX Runtime within fp32 noise); "
            "exported-backend predict returns the same regions, labels and "
            "reading order."
        ),
        since="1.7",
        constraint=_constraint,
    )
del _fmt, _constraint
_add(
    "validated",
    ("centernet",),
    ("detect",),
    ("onnx", "torchscript"),
    reason=(
        "Both official checkpoints preserve baked top-100 detections and public "
        "prediction parity through the portable grid-sample DCN graph."
    ),
    since="1.5",
    constraint="FP32, fixed square input; ONNX Runtime CPU or TorchScript",
)
_add(
    "blocked",
    ("centernet",),
    ("detect",),
    ("ncnn",),
    reason=(
        "NCNN cannot lower CenterNet's portable deformable sampling plus "
        "baked top-k decode contract. Use ONNX or TorchScript."
    ),
)
_add(
    "validated",
    ("faster_rcnn",),
    ("detect",),
    ("onnx",),
    reason=(
        "Official trained-checkpoint parity covers graph outputs and unified "
        "ONNX-backend detections against native PyTorch."
    ),
    since="1.5",
    constraint=(
        "ONNX Runtime, FP32, opset 18, batch 1, dynamic source H/W; upstream "
        "aspect resize and final class-wise NMS are embedded in the graph"
    ),
)
_add(
    "validated",
    ("ssd",),
    ("detect",),
    ("onnx",),
    reason=(
        "The official trained checkpoint preserves the decoded raw grid and "
        "public post-NMS predictions through ONNX Runtime."
    ),
    since="1.5",
    constraint="ONNX Runtime, FP32, opset 13, fixed 300 x 300 input",
)
_add(
    "blocked",
    ("ssd",),
    ("detect",),
    (
        "torchscript",
        "executorch",
        "tensorrt",
        "openvino",
        "ncnn",
        "tflite",
        "coreml",
        "coreai",
    ),
    reason=(
        "SSD's decoded fixed-default-box head has only been parity-validated "
        "through the ONNX Runtime contract."
    ),
)
_add(
    "blocked",
    ("faster_rcnn",),
    ("detect",),
    ("torchscript", "executorch"),
    reason=(
        "The variable-length two-stage detection graph has only been "
        "validated through the ONNX runtime contract."
    ),
)
_add(
    "blocked",
    ("faster_rcnn",),
    ("detect",),
    ("tensorrt", "openvino", "qnn", "ncnn", "tflite", "coreml", "coreai"),
    reason=(
        "This runtime has no parity evidence for Faster R-CNN's proposal, "
        "RoIAlign, variable-length output, and embedded-NMS graph."
    ),
)
_add(
    "validated",
    ("retinanet",),
    ("detect",),
    ("onnx",),
    reason=(
        "Official-checkpoint parity covers decoded graph outputs and unified "
        "ONNX-backend detections against native PyTorch."
    ),
    since="1.5",
    constraint=(
        "ONNX Runtime, FP32, opset 13, batch 1, dynamic preprocessed H/W; "
        "class-aware NMS runs in the LibreYOLO backend"
    ),
)
_add(
    "validated",
    ("fcos",),
    ("detect",),
    ("onnx",),
    reason=(
        "The official trained checkpoint preserves the single-tensor raw "
        "contract and public post-NMS detections in ONNX Runtime."
    ),
    since="1.5",
    constraint=(
        "FP32, batch 1, out-of-graph aspect resize, opset 18, dynamic padded H/W"
    ),
)
_add(
    "validated",
    ("mask_rcnn",),
    ("detect", "segment"),
    ("onnx",),
    reason=(
        "Official trained-checkpoint parity covers final boxes, scores, labels, "
        "and full-image masks through ONNX Runtime and the unified backend."
    ),
    since="1.5",
    constraint=(
        "ONNX Runtime, FP32, opset 18, batch 1, dynamic source H/W; upstream "
        "aspect resize, class-wise NMS, RoIAlign, and mask paste are embedded"
    ),
)
_add(
    "validated",
    ("fcos",),
    ("detect",),
    ("torchscript",),
    reason=(
        "The official trained checkpoint preserves the single-tensor raw "
        "contract and public post-NMS detections in TorchScript."
    ),
    since="1.5",
    constraint="FP32, batch 1, out-of-graph aspect resize, variable padded H/W",
)
_add(
    "available",
    ("fcos",),
    ("detect",),
    ("openvino",),
    reason=(
        "FP32 dynamic-shape conversion and high-confidence public predictions "
        "pass, but small score/box drift can change low-confidence NMS ordering."
    ),
    since="1.5",
    constraint="OpenVINO CPU, FP32, batch 1, dynamic padded H/W",
)
_add(
    "blocked",
    ("fcos",),
    ("detect",),
    ("tensorrt",),
    reason=(
        "FCOS requires dynamic padded H/W to preserve its 800/1333 aspect "
        "transform, while the current TensorRT runtime profiles dynamic batch only."
    ),
)
_add(
    "blocked",
    ("retinanet",),
    ("detect",),
    (
        "torchscript",
        "executorch",
        "tensorrt",
        "openvino",
        "ncnn",
        "tflite",
        "coreml",
        "coreai",
    ),
    reason=(
        "RetinaNet's dynamic P3-P7 anchor graph and external class-aware "
        "postprocessing have parity evidence only through ONNX Runtime, Axelera, "
        "and QNN."
    ),
)
_add(
    "blocked",
    ("mask_rcnn",),
    ("detect", "segment"),
    tuple(fmt for fmt in EXPORT_FORMATS if fmt not in ("onnx", "axelera")),
    reason=(
        "Only ONNX Runtime has parity evidence for Mask R-CNN's proposal, "
        "RoIAlign, variable-length detection, and full-image mask graph."
    ),
)
_add(
    "blocked",
    ("fcos",),
    ("detect",),
    ("executorch", "ncnn", "tflite", "coreml", "coreai"),
    reason=(
        "No runtime parity contract exists for FCOS dynamic anchor grids and "
        "variable padded spatial shapes in this format."
    ),
)
_add(
    "validated",
    ("deim",),
    ("detect",),
    ("onnx",),
    since="1.5",
    constraint="DETR query rows are aligned as an unordered set for parity",
)
_add(
    "validated",
    ("dfine", "ec", "rtdetr", "rtdetrv4"),
    ("detect",),
    ("openvino",),
    since="1.5",
    constraint="fixed export canvas",
)
_add(
    "available",
    ("deim",),
    ("detect",),
    ("openvino",),
    reason=(
        "The trained artifact reaches the elementwise tolerance, but its "
        "input signal is only 17.9x the conversion error; validation requires "
        "more than 20x."
    ),
)
_add(
    "available",
    ("deimv2",),
    ("detect",),
    ("openvino",),
    reason=(
        "After Hungarian query alignment, only 42.3% of scores meet the "
        "converted-runtime tolerance."
    ),
)
_add(
    "available",
    ("rtdetrv2",),
    ("detect",),
    ("openvino",),
    reason=(
        "After Hungarian query alignment, only 93.94% of trained raw elements "
        "meet the converted-runtime tolerance."
    ),
)
_add(
    "available",
    ("deimv2",),
    ("detect",),
    ("onnx",),
    reason=(
        "After Hungarian query alignment, only 43.7% of score values meet "
        "tolerance because ONNX top-k selects a different query set."
    ),
)
_add(
    "validated",
    ("rtdetrv2", "rtdetrv4"),
    ("detect",),
    ("onnx",),
    since="1.5",
    constraint=(
        "fixed export canvas; same-device CPU raw parity after one shared "
        "unordered-query permutation; published Apache-2.0 trained checkpoint "
        "covered by non-square public predict parity"
    ),
)
_add(
    "validated",
    ("rtdetrv2",),
    ("obb",),
    ("onnx", "torchscript"),
    reason=(
        "The official Apache-2.0 RT-DETRv2-N OBB checkpoint is covered by "
        "artifact reload, task metadata, raw five-coordinate output parity, "
        "and non-square public OBB prediction parity."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 1024x1024 input canvas",
)
_add(
    "validated",
    ("riodetrv2",),
    ("obb",),
    ("onnx", "torchscript"),
    reason=(
        "The official Apache-2.0 RiO-DETRv2-N DOTA and DIOR-R checkpoints are "
        "covered by artifact reload, task metadata, raw five-coordinate output "
        "parity, and non-square public OBB prediction parity."
    ),
    since="1.7",
    constraint="FP32, batch 1, fixed square canvas (1024 DOTA, 800 DIOR-R)",
)
_add(
    "available",
    ("rtdetrv2",),
    ("obb",),
    ("openvino",),
    reason=(
        "The official N checkpoint exports, reloads, and preserves the top "
        "public OBB within 0.041 pixels, but the complete decoder query set "
        "does not meet raw-output parity after matching."
    ),
    since="1.5",
    constraint=(
        "OpenVINO 2026.2 CPU, FP32, batch 1, fixed 1024x1024 input canvas; "
        "export the ONNX intermediate on CPU"
    ),
)
_add(
    "available",
    ("rtdetrv2",),
    ("obb",),
    ("tensorrt",),
    reason=(
        "The official N checkpoint builds, reloads, and preserves the top "
        "public OBB within 0.057 pixels, but matched raw queries still drift "
        "by up to 0.078 in logits and 0.034 in normalized box coordinates."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16 FP32 on RTX 5070 Ti, batch 1, fixed 1024x1024 input "
        "canvas; export the ONNX intermediate on CPU"
    ),
)
_add(
    "validated",
    ("dfine",),
    ("segment",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("dfine",),
    ("segment",),
    ("openvino",),
    since="1.5",
    constraint="fixed export canvas",
)
_add(
    "validated",
    ("dfine",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.9",
    constraint=(
        "FP32 dense logits at the fixed 1024x2048 canvas (frames are stretched "
        "to it; the backend resizes the logits bilinearly to the source and "
        "takes the argmax, as predict())"
    ),
)
_add(
    "validated",
    ("dfine",),
    ("pose",),
    ("onnx", "torchscript"),
    since="1.9",
    constraint=(
        "fixed export canvas; the keypoint-quality rescoring runs inside the "
        "graph, the backend decodes (logits, boxes, keypoints) as predict()"
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("pose",),
    ("executorch",),
    reason=(
        "Pose runs the same deformable-attention decoder as detection, whose "
        "strict capture reaches an untraceable ContextVar read; not measured "
        "separately for pose."
    ),
)
_add(
    "validated",
    ("ec",),
    ("pose", "segment"),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed 640x640 input",
)
_add(
    "validated",
    ("ec",),
    ("segment",),
    ("openvino",),
    since="1.5",
    constraint="fixed 640x640 input",
)
_add(
    "available",
    ("ec",),
    ("pose",),
    ("openvino",),
    reason=(
        "Raw parity passes after Hungarian query alignment, but trained public "
        "boxes fall to 0.916 matched IoU."
    ),
)
_add(
    "validated",
    ("rfdetr",),
    ("segment", "pose", "obb"),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed task-native input resolution",
)
_add(
    "available",
    ("rfdetr",),
    ("segment", "pose", "obb"),
    ("openvino",),
    reason=(
        "After Hungarian query alignment, measured converted-runtime element "
        "match rates remain below validation: trained segment 69.0%, trained "
        "pose 72.75%, and input-sensitive OBB 91.25%."
    ),
)
_add(
    "validated",
    ("dinov2",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed 518x518 input",
)
_add(
    "validated",
    ("fcn",),
    ("semantic",),
    ("onnx", "torchscript"),
    reason=(
        "Both official trained checkpoints have two-input raw-logit parity, "
        "metadata reload, and public semantic-mask parity coverage."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed square input divisible by 8",
)
_add(
    "validated",
    ("fcn",),
    ("semantic",),
    ("openvino",),
    reason=(
        "Both official trained checkpoints have OpenVINO CPU FP32 raw-logit "
        "parity, input-sensitivity, metadata, and public-mask coverage."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32, batch 1, fixed square input divisible by 8",
)
_add(
    "validated",
    ("fcn",),
    ("semantic",),
    ("tensorrt",),
    reason=(
        "Both official trained checkpoints have TensorRT FP32 raw-logit "
        "parity, input-sensitivity, metadata, and public-mask coverage."
    ),
    since="1.5",
    constraint=("TensorRT 10.16 FP32, batch 1, fixed square input divisible by 8"),
)
_add(
    "blocked",
    ("fcn",),
    ("semantic",),
    ("executorch", "ncnn", "tflite", "coreai"),
    reason=(
        "This runtime has no parity-valid FCN artifact yet; only ONNX, "
        "TorchScript, TensorRT, and OpenVINO were assessed for this port."
    ),
)
_add(
    "blocked",
    ("fcn",),
    ("semantic",),
    ("coreml",),
    reason="The CoreML wrapper does not implement the dense semantic-logits contract.",
)
_add(
    "validated",
    ("segformer",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.5",
    constraint="fixed square input divisible by 32",
)
_add(
    "validated",
    ("segformer",),
    ("semantic",),
    ("openvino",),
    since="1.5",
    constraint="fixed square input divisible by 32",
)
_add(
    "validated",
    ("segformer",),
    ("semantic",),
    ("tensorrt",),
    reason=(
        "A deterministic input-sensitive b0 fixture covers TensorRT 10.16 "
        "FP32 conversion, artifact reload, two-image raw-logit parity with a "
        "20x signal/error guard, metadata, and public semantic-mask parity "
        "above 95% pixel agreement."
    ),
    since="1.5",
    constraint=("TensorRT 10.16 FP32, batch 1, fixed square input divisible by 32"),
)
_add(
    "blocked",
    ("segformer",),
    ("semantic",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 emits a flatbuffer, but LiteRT 2.1.2 cannot prepare its "
        "attention reshape (1024 input elements versus 256 output elements)."
    ),
)
_add(
    "blocked",
    ("segformer",),
    ("semantic",),
    ("ncnn",),
    reason=(
        "PNNX leaves unsupported pnnx.Expression nodes in the SegFormer graph; "
        "the generated NCNN network reports 'network graph not ready' and has "
        "no runnable input blob."
    ),
)
_add(
    "validated",
    ("dinov2",),
    ("classify",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed 224x224 input",
)
_add(
    "validated",
    ("eomt",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed 512x512 input",
)
_add(
    "validated",
    ("lingbotvision",),
    ("semantic",),
    ("onnx", "torchscript"),
    since="1.4",
    constraint="fixed 512x512 input",
)
_add(
    "blocked",
    ("fomo",),
    ("point",),
    ("coreml",),
    reason="The CoreML wrapper does not implement the raw point-heatmap contract.",
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("depth_anything",),
    ("depth",),
    ("onnx", "torchscript"),
    since="1.4",
)
_add(
    "validated",
    ("midas",),
    ("depth",),
    ("onnx", "torchscript", "tensorrt", "openvino"),
    reason=(
        "The official Small and DPT-Large checkpoints cover opset-17 "
        "conversion, artifact reload, and two-image public depth-map parity "
        "above 46 dB PSNR with a signal/error margin above 10,000x across all "
        "four runtimes."
    ),
    constraint=(
        "FP32, batch 1, fixed square canvas: 256 for s and 384 for l; backend "
        "inference follows the ADR 0006 stretch-resize contract; TensorRT "
        "10.16 engines target the build GPU and OpenVINO evidence uses 2026.2"
    ),
)
_add(
    "validated",
    ("depth_anything",),
    ("depth",),
    ("openvino",),
    since="1.5",
    constraint="fixed input resolution divisible by 14",
)
_add(
    "validated",
    ("depth_anything",),
    ("depth",),
    ("tensorrt",),
    since="1.5",
    constraint="FP32 with a fixed input resolution divisible by 14",
)
_add(
    "blocked",
    ("depth_anything",),
    ("depth",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 reports unsupported batch-index reshapes in the DINOv2 "
        "transformer graph; the produced NCNN artifact fails numeric parity."
    ),
)
_add(
    "validated",
    ("mobilenetv4", "convnext", "efficientnetv2", "resnet"),
    ("classify",),
    ("tflite",),
    since="1.4",
)
_add(
    "validated",
    ("mobilenetv4", "convnext", "efficientnetv2", "resnet"),
    ("classify",),
    ("ncnn",),
    since="1.4",
    constraint=(
        "PNNX/NCNN 20260526 CPU FP32 at the family-native input resolution; "
        "two-input raw parity, factory reload, metadata, and public predict "
        "parity"
    ),
)
_add(
    "blocked",
    ("fomo",),
    ("point",),
    ("tflite",),
    reason=(
        "LiteRT 2.1.2 cannot invoke the onnx2tf 2.6.7 graph because a "
        "DEPTHWISE_CONV_2D reports 16 filter channels versus zero input channels."
    ),
)
_add(
    "validated",
    ("pidnet",),
    ("semantic",),
    ("tflite",),
    since="1.4",
)
_add(
    "blocked",
    ("eomt", "lingbotvision"),
    ("semantic",),
    ("ncnn", "tflite"),
    reason=(
        "The dense-logits runtime contract is implemented, but this transformer "
        "graph has not produced a parity-valid edge-runtime artifact."
    ),
)
_add(
    "blocked",
    ("dinov2", "eomt", "pidnet", "lingbotvision"),
    ("semantic",),
    ("coreml",),
    reason="The CoreML wrapper does not implement the dense semantic-logits contract.",
)


_add(
    "validated",
    ("yolo1", "yolo2", "yolo3", "yolo4"),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed family-native canvases (YOLO1 448, YOLO2 608, YOLO3 416, "
        "YOLO4 608); representative published trained checkpoints are covered "
        "on Apple hardware by direct named-output parity with a 3e-04 "
        "tolerance and a 100x input-sensitivity margin; Core AI graph "
        "preparation exactly folds Darknet inference batch normalization into "
        "the preceding convolutions because Core AI 0.4.1 does not preserve "
        "Darknet's epsilon-after-square-root formula"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("obb",),
    ("onnx", "torchscript", "openvino", "tensorrt"),
    since="1.5",
    constraint=(
        "fixed 1024x1024 export canvas, batch 1, FP32; the official "
        "YOLO-NAS-R-S DOTA2 checkpoint exports, reloads through the factory, "
        "and its public OBB results match native inference on the same image "
        "(max xywhr delta 6e-08 px TorchScript, 0.06 px ONNX, 0.04 px "
        "OpenVINO, 0.18 px TensorRT; max score delta 0.0, 1.0e-03, 1.5e-03 "
        "and 1.6e-03 respectively). Rotated NMS is not embedded in the graph"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed 96x96 export canvas with pre-shaped canonical RGB tensors; a "
        "deterministic, license-clean synthetic "
        "YOLO-NAS-S state is covered on Apple hardware by direct named-output "
        "parity with a 3e-04 tolerance and a 100x input-sensitivity margin; "
        "the state receives 12 native training steps and a 20x regression-head "
        "scale to make both exported outputs non-degenerate; this validates "
        "conversion, not detection accuracy, raw-image preprocessing, or "
        "native-640 behavior, and does not convert restricted official weights"
    ),
)
_add(
    "available",
    ("dinov2",),
    ("classify",),
    ("coreai",),
    reason=(
        "Conversion has been measured, but the LibreDINOv2 classification "
        "checkpoint is not publicly downloadable for a reproducible trained-"
        "weight Core AI parity gate."
    ),
)
_add(
    "validated",
    (
        "deim",
        "deimv2",
        "ec",
        "picodet",
        "rtdetr",
        "rtdetrv2",
        "rtdetrv4",
        "rtmdet",
        "yolo9_e2e",
        "yolox",
    ),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; a representative published trained checkpoint "
        "for each family is covered on Apple hardware by direct named-output "
        "parity with a 3e-04 tolerance and a 100x input-sensitivity margin; "
        "RT-DETRv2 permits one shared whole-query permutation across its box "
        "and logit outputs because DETR query rows are an unordered set"
    ),
)
_add(
    "validated",
    ("convnext", "efficientnetv2", "mobilenetv4", "resnet"),
    ("classify",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; a representative published trained ImageNet "
        "checkpoint for each family is covered on Apple hardware by direct "
        "named-output parity with a 3e-04 tolerance and a 100x "
        "input-sensitivity margin"
    ),
)
_add(
    "validated",
    ("depth_anything", "zipdepth"),
    ("depth",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; permissively licensed trained checkpoints are "
        "covered on Apple hardware by direct named-output parity with a "
        "3e-04 tolerance and a 100x input-sensitivity margin"
    ),
)
_add(
    "validated",
    ("moge2",),
    ("normal",),
    ("onnx",),
    since="1.5",
    constraint=(
        "fixed square batch-1 export canvas divisible by 14; exported inference "
        "rejects non-square sources rather than stretching image-plane geometry; "
        "the official MIT ViT-S/B/L normal checkpoints are covered by FP32 "
        "same-canvas native-versus-ONNX angular parity below 0.1 degree"
    ),
)
_add(
    "blocked",
    ("dinov2",),
    ("semantic",),
    ("ncnn",),
    reason=(
        "PNNX 20260526 cannot lower the DINOv2 attention graph's batch-axis "
        "broadcasts and leaves an unsupported pnnx.Expression node."
    ),
)
_add(
    "blocked",
    ("dinov2",),
    ("semantic",),
    ("tflite",),
    reason=(
        "onnx2tf 2.6.7 flatbuffer-direct lowering cannot lower the backbone's "
        "cubic Resize because its input C/H/W signature remains dynamic."
    ),
)
_add(
    "validated",
    ("moge2",),
    ("normal",),
    ("torchscript", "openvino", "tensorrt"),
    reason=(
        "A deterministic input-sensitive ViT-S fixture covers conversion, "
        "artifact reload, two-image raw normal-map parity with a 20x "
        "signal/error guard, metadata, unit-vector normalization, and public "
        "angular parity below 0.1 degree."
    ),
    since="1.5",
    constraint=(
        "FP32, batch 1, fixed square input divisible by 14; TensorRT evidence "
        "uses TensorRT 10.16 and OpenVINO evidence uses OpenVINO 2026.2"
    ),
)
_add(
    "validated",
    ("moge3",),
    ("normal",),
    ("onnx", "torchscript"),
    reason=(
        "tests/unit/test_moge3.py covers same-canvas native-versus-exported "
        "angular normal parity, artifact reload, metadata, and unit-vector "
        "normalization on a random-init fixture; the normal graph is the "
        "MoGe-2 export contract and contains no sparse refiner."
    ),
    since="1.7",
    constraint=(
        "FP32, batch 1, fixed square input divisible by 14; exported "
        "inference rejects non-square sources"
    ),
)
_add(
    "blocked",
    ("moge3",),
    ("normal",),
    ("executorch", "ncnn", "tflite", "paddle", "mnn", "rknn", "coreml", "coreai"),
    reason=(
        "MoGe-3 normal export is validated for ONNX and TorchScript only; "
        "this runtime has not been run for the family."
    ),
)
_add(
    "blocked",
    ("moge3",),
    ("depth",),
    EXPORT_FORMATS,
    reason=(
        "The sparse refiner builds data-dependent voxel sets and camera "
        "recovery runs a CPU least-squares solve, so the depth graph is not "
        "capturable. Use the native .pt model for depth."
    ),
)
_add(
    "validated",
    ("nafnet", "realesrgan"),
    ("restore",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; permissively licensed trained restoration "
        "checkpoints are covered on Apple hardware by direct named-output "
        "parity with a 3e-04 tolerance and a 100x input-sensitivity margin"
    ),
)
_add(
    "validated",
    ("clip", "siglip2"),
    ("classify",),
    ("coreai",),
    since="1.5",
    constraint=(
        "frozen class set and fixed export canvas; permissively licensed "
        "trained checkpoints are covered on Apple hardware by direct named-"
        "output parity with a 3e-04 tolerance and a 100x input-sensitivity "
        "margin"
    ),
)

# HOW THE Core AI NUMBERS BELOW WERE MEASURED, and why an earlier set of them
# was withdrawn.
#
# Every figure is the worst relative error against a reference graph, with each
# artifact fed the input ITS OWN contract expects and reported alongside the
# reference's own input-sensitivity. Published trained weights are used where a
# permissive checkpoint exists. The FOMO, YOLO-NAS, and YOLO9-P2 entries state
# their license-clean synthetic or transfer fixture explicitly and make no
# accuracy claim.
#
# All three qualifiers were learned the hard way.
#
# Non-degenerate weights: a randomly initialised detection head emits nearly the same
# tensor whatever it is shown, because the constant anchor grid dominates its
# output. Measured on the ONNX reference between two very different probes,
# random-init yolox moved by 1.5e-09 and rtmdet by 8.9e-12. Agreement at 1e-08
# against a reference that moves 1.5e-09 certifies nothing. picodet was caught
# because it hit exactly zero and was recorded as blocked; its neighbours
# failed the same way by degrees and were recorded as validated.
#
# Input contract: _wrap_for_family wraps some families in a preprocessing
# module for the Apple formats, so a Core AI graph takes canonical RGB[0,1] and
# converts internally (YOLOX scales by 255 and swaps to BGR, RF-DETR applies
# ImageNet normalization). The ONNX exporter applies no such wrapper. Handing
# both the same tensor compares two different functions and reads ~0.5 however
# correct the conversion is.
#
# Sensitivity margin: a result counts only if parity is at least 100x below
# how far the reference itself moves between probes. Otherwise the honest
# answer is that the measurement cannot support a verdict.
_add(
    "validated",
    ("dfine",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; trained LibreDFINEn weights are covered on "
        "macOS 27 by direct named-output parity with a 3e-04 tolerance and "
        "a 100x input-sensitivity margin"
    ),
)


_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; trained LibreYOLO9t weights are covered on "
        "macOS 27 by direct named-output parity with a 3e-04 tolerance and "
        "a 100x input-sensitivity margin"
    ),
)
_add(
    "validated",
    ("yolo9_p2",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed 640x640 export canvas; a deterministic YOLO9-P2-T model "
        "initialized from the SHA-256-pinned, permissively licensed trained "
        "LibreYOLO9t checkpoint is covered on Apple hardware by direct "
        "named-output parity with a 3e-04 tolerance and a 100x "
        "input-sensitivity margin; this validates conversion, not P2 task "
        "accuracy, and does not depend on the restricted VisDrone "
        "research-preview checkpoint"
    ),
)
_add(
    "validated",
    ("yolo7",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed 640x640 export canvas; trained LibreYOLO7b weights are covered on "
        "Apple hardware by direct named-output parity with a 3e-04 tolerance "
        "and a 100x input-sensitivity margin; the export decoder uses direct "
        "arange grids because Core AI 0.4.1 mislowers the equivalent "
        "cumulative-sum expression"
    ),
)
_add(
    "blocked",
    ("birefnet",),
    ("matte",),
    ("coreai",),
    reason=(
        "The decoder needs torchvision deform_conv2d, which the Core AI "
        "converter cannot lower ('unable to handle call function op: "
        "deform_conv2d.default'). The same operator already blocks the NCNN "
        "path. An encoder-only contract is the realistic route, matching the "
        "seam the CUDA graph work used."
    ),
)
_add(
    "validated",
    ("rfdetr",),
    ("detect",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed export canvas; trained LibreRFDETRn weights are covered on "
        "macOS 27 against the graph the exporter itself prepares, using "
        "direct named-output parity with a 3e-04 tolerance and a 100x "
        "input-sensitivity margin. "
        "Conversion needed _rebake_rfdetr_pos_embed in export/coreai.py: the "
        "backbone bakes its position embedding for its configured 384 canvas, "
        "so exporting at any other size left an antialiased bicubic in the "
        "graph and the converter has no lowering for "
        "aten._upsample_bicubic2d_aa. The rebake re-runs the model's OWN "
        "baking path for the actual canvas, so the interpolation happens "
        "eagerly, outside the graph, computing exactly what it computed "
        "before. "
        "NOTE the reference. This family is verified against the exporter's "
        "prepared graph, not against ONNX, and the difference is not a "
        "detail: at a 640 canvas the rfdetr ONNX artifact disagrees with that "
        "same prepared graph by 9.3e-01. Core AI's rebake preserves the "
        "antialiased resize the eager "
        "model performs, whereas the ONNX path disables antialiasing (the "
        "model checks torch.onnx.is_in_onnx_export). Which artifact is right "
        "is an ONNX question and is not settled here, but ONNX cannot be used "
        "as the reference for this family at a non-native canvas."
    ),
)
_add(
    "blocked",
    ("swinir",),
    ("restore",),
    ("coreai",),
    reason=(
        "The export process DIES rather than hangs, and the kill point moves "
        "between runs, which is the signature of memory exhaustion rather "
        "than a stuck loop. One run reached 'Step 3/3: Optimizing and writing "
        "the asset' before stopping; a later run of the same graph at the "
        "same 128 canvas died inside to_coreai() before returning, in both "
        "cases with a leaked-semaphore warning and no traceback. Window "
        "attention unrolls into a very large number of small ops, so the "
        "converter's peak memory is the prime suspect on a 16 GB machine. "
        "Next steps: watch RSS during conversion, try the smallest available "
        "size at a 64 canvas, and check the system log for a memory kill. Do "
        "NOT assume optimize() is at fault; an earlier note said so on the "
        "strength of a single run and the second run contradicted it."
    ),
)

_add(
    "validated",
    ("pidnet", "lingbotvision"),
    ("semantic",),
    ("coreai",),
    since="1.5",
    constraint=(
        "fixed family-native canvases (PIDNet 1024, LingBotVision 512); trained "
        "LibrePIDNets-sem and LibreLingBotVisions-sem checkpoints are covered "
        "on Apple hardware by direct named-output parity with a 3e-04 "
        "tolerance and a 100x input-sensitivity margin; exported backends "
        "already implement the shared dense-logit resize and argmax contract"
    ),
)
_add(
    "blocked",
    ("segformer",),
    ("semantic",),
    ("coreai",),
    reason=(
        "The SegFormer Core AI capture path has not been assessed. Its published "
        "weights are non-commercial regardless of export format."
    ),
)
_add(
    "blocked",
    ("eomt",),
    ("semantic",),
    ("coreai",),
    reason=(
        "torch.export refuses the graph: GuardOnDataDependentSymNode, "
        "'Could not guard on data-dependent expression Eq(u0, 1)'. Something "
        "in the mask path reads a value off a tensor and branches on it, "
        "which becomes an unbacked symbol with no hint the tracer can "
        "resolve. This is a real capture failure, not a missing operator and "
        "not the task gate: it was measured with the gate open. Fixing it "
        "means finding the host read and making the shape static for a fixed "
        "export canvas, the same shape of fix as the rfdetr torch._assert."
    ),
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("coreai",),
    since="1.5",
    constraint=(
        "native 96 canvas; a deterministic model state trained from scratch "
        "for eight steps on synthetic tensors is covered on Apple hardware "
        "by direct named-output parity with a 3e-04 tolerance and a 100x "
        "input-sensitivity margin; this validates conversion and the existing "
        "heatmap contract, not point-localization accuracy"
    ),
)
_add(
    "blocked",
    ("l2cs",),
    ("gaze",),
    ("coreai",),
    reason=(
        "The model itself refuses: 'LibreL2CS export to coreai is not "
        "implemented. The gaze export contract supports ONNX, TorchScript, "
        "ExecuTorch, TensorRT, and OpenVINO only.' That is a model-side "
        "decision, unchanged by opening the support gate, so nothing about "
        "Core AI is being tested here."
    ),
)
_add(
    "validated",
    ("l2cs",),
    ("gaze",),
    ("openvino",),
    reason=(
        "A deterministic input-sensitive fixture covers conversion, artifact "
        "reload, two-head raw-logit parity, metadata, and public gaze-angle parity."
    ),
    since="1.5",
    constraint="OpenVINO 2026.2 CPU FP32, batch 1, fixed 448x448 face-crop input",
)
_add(
    "validated",
    ("l2cs",),
    ("gaze",),
    ("tensorrt",),
    reason=(
        "A deterministic input-sensitive fixture covers conversion, artifact "
        "reload, two-head raw-logit parity, metadata, and public gaze-angle parity."
    ),
    since="1.5",
    constraint="TensorRT 10.16 FP32, batch 1, fixed 448x448 face-crop input",
)
_add(
    "blocked",
    ("depth_anything3",),
    ("depth",),
    ("coreai",),
    reason=(
        "The model raises NotImplementedError for every format: depth export "
        "is out of scope per ADR 0006, the depth task contract. Depth Anything "
        "V2 exports and validates at 5.2e-06, so this is specific to the V3 "
        "family and not a Core AI limitation."
    ),
)

_add(
    "validated",
    ("deeplabv3",),
    ("semantic",),
    ("onnx", "torchscript"),
    reason=(
        "All three official checkpoints preserve 100% raw argmax and public-"
        "mask agreement. TorchScript logits are bit-exact; ONNX Runtime FP32 "
        "maximum absolute logit error is at most 3.07e-05."
    ),
    since="1.5",
    constraint="FP32, batch 1, fixed 520x520 input",
)
_add(
    "validated",
    ("deeplabv3",),
    ("semantic",),
    ("openvino",),
    reason=(
        "All three official checkpoints export, reload, and preserve at least "
        "99.987% public-mask agreement through the default CPU runtime."
    ),
    since="1.5",
    constraint=(
        "OpenVINO 2026.2 FP32 IR, CPU default inference precision, batch 1, "
        "fixed 520x520 input"
    ),
)
_add(
    "validated",
    ("hrnet",),
    ("pose",),
    ("onnx", "torchscript"),
    reason=(
        "Both official converted W32 and W48 checkpoints have raw-heatmap and "
        "public decoded-keypoint parity in tests/e2e/test_hrnet_exports.py; "
        "tests/unit/test_hrnet_parity.py separately proves the native graph, "
        "affine crop, normalization, flip-shift, and decoder against the pinned "
        "MIT upstream implementation."
    ),
    since="1.5",
    constraint=(
        "PyTorch 2.11, ONNX 1.20.1 / ONNX Runtime 1.26 or TorchScript, CPU "
        "FP32, batch 1, fixed checkpoint-native 256x192 (W32) or 384x288 "
        "(W48) person-crop input; the full-image person detector is not in-graph"
    ),
)
_add(
    "validated",
    ("hrnet",),
    ("pose",),
    ("openvino",),
    reason=(
        "Both official converted W32 and W48 checkpoints have conversion, "
        "artifact reload, raw-heatmap parity within 3e-3, metadata, and public "
        "decoded-keypoint parity in tests/e2e/test_hrnet_exports.py."
    ),
    since="1.5",
    constraint=(
        "OpenVINO 2026.2.1 CPU FP32, batch 1, fixed checkpoint-native 256x192 "
        "(W32) or 384x288 (W48) person-crop input; the full-image person "
        "detector is not in-graph"
    ),
)
_add(
    "validated",
    ("deeplabv3",),
    ("semantic",),
    ("tensorrt",),
    reason=(
        "All three official checkpoints build and reload with at least "
        "99.985% public-mask agreement on the validated GPU."
    ),
    since="1.5",
    constraint=("TensorRT 10.16 FP32, RTX 5070 Ti, batch 1, fixed 520x520 input"),
)
_add(
    "validated",
    ("hrnet",),
    ("pose",),
    ("tensorrt",),
    reason=(
        "Both official converted W32 and W48 checkpoints have conversion, "
        "artifact reload, raw-heatmap parity within 3e-3, metadata, and public "
        "decoded-keypoint parity in tests/e2e/test_hrnet_exports.py."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16.1.11, CUDA 12.8, RTX 5070 Ti, FP32, batch 1, fixed "
        "checkpoint-native 256x192 (W32) or 384x288 (W48) person-crop input; "
        "the full-image person detector is not in-graph"
    ),
)


_add(
    "validated",
    ("dekr",),
    ("pose",),
    ("onnx", "torchscript"),
    reason=(
        "The released DEKR-W32-NO-DC checkpoint exports and reloads with raw "
        "heatmap-logit and offset parity at batch 1 and batch 2, and the "
        "reloaded raw outputs decode to the same poses as eager PyTorch, in "
        "tests/e2e/test_dekr_pose.py. TorchScript is exact; ONNX agrees within "
        "1e-2 absolute on the unbounded offset regressions. "
        "weights/parity_dekr.py separately proves the native graph against the "
        "pinned Apache-2.0 upstream implementation at max_abs_diff == 0."
    ),
    since="1.5",
    constraint=(
        "PyTorch 2.11, ONNX 1.20.1 / ONNX Runtime 1.26 or TorchScript, CPU "
        "FP32, batch 1 and 2 through a dynamic batch axis, fixed 640x640 "
        "spatial input; the graph emits only raw heatmap_logits and offsets, "
        "so peak finding, pose NMS and the derived-box adapter stay out-of-graph"
    ),
)
_add(
    "validated",
    ("dekr",),
    ("pose",),
    ("openvino",),
    reason=(
        "The released checkpoint converts to OpenVINO IR and reloads through "
        "the public backend route."
    ),
    since="1.5",
    constraint=(
        "OpenVINO 2026.2.1 CPU FP32, batch 1, fixed 640x640 input; decode and "
        "pose NMS stay out-of-graph"
    ),
)
_add(
    "validated",
    ("dekr",),
    ("pose",),
    ("tensorrt",),
    reason=(
        "The released checkpoint builds and executes a TensorRT engine on the "
        "validated GPU; parser success alone was not accepted as support."
    ),
    since="1.5",
    constraint=(
        "TensorRT 10.16.1.11, CUDA 12.8, RTX 5070 Ti, FP32, batch 1, fixed "
        "640x640 input; decode and pose NMS stay out-of-graph"
    ),
)


_TASK_BLOCKS = {
    "albedo": "Albedo export does not yet have a linear-RGB backend runtime contract.",
    "act": (
        "Action-chunk export is blocked until the policy sampling loop has an "
        "exportable graph and backend runtime contract (ADR 0028)."
    ),
    "generate": (
        "Image generation export is blocked until a sampling loop over several "
        "networks has an exportable graph and backend runtime contract (ADR 0030)."
    ),
    "generate3d": (
        "3D generation export is blocked until a sampling loop over several "
        "networks has an exportable graph and backend runtime contract (ADR 0031)."
    ),
    "detect3d": (
        "3D detection export is blocked until its graph outputs, camera metadata, "
        "and backend runtime contract are defined."
    ),
    "flow": (
        "Optical flow export is blocked until the two-input graph (image1, "
        "image2) and the backend vector-rescale contract of ADR 0032 are "
        "implemented for a family."
    ),
    "ocr": (
        "OCR uses two networks for detection and recognition with dynamic "
        "per-region cropping, so it does not fit the single-graph export contract."
    ),
    "point": (
        "This family is not wired to the shared point heatmap and backend "
        "peak-decoding export contract."
    ),
    "semantic": (
        "This family is not wired to the shared dense-logits and backend "
        "argmax semantic export contract."
    ),
    "mesh": (
        "Body-mesh export is blocked until its graph outputs, metadata, and "
        "backend runtime contract are defined."
    ),
    "normal": (
        "This family is not wired to the fixed-canvas dense unit-normal "
        "export and backend renormalization contract."
    ),
    "panoptic": "Panoptic export does not yet have a backend runtime contract.",
    "gaze": (
        "This family is not wired to the shared two-head logits and backend "
        "expectation-decoding gaze export contract."
    ),
}

_FAMILY_BLOCKS = {
    "video_depth_anything": (
        "Video Depth Anything rejects export for every format: the network "
        "reads a 32-frame window and windows are stitched on the host, which "
        "the single-image depth export contract does not describe."
    ),
    "depthpro2": (
        "Depth Pro 2 rejects export for every format: the network uses dynamic "
        "multi-frame cross-attention with host-side window streaming and an "
        "auxiliary variable-resolution FoV estimator, which the single-image "
        "depth export contract does not describe."
    ),
    "marigold_v2": "Marigold V2 quantized diffusion export has not been integrated or validated.",
    "speridlabs_irisz": (
        "Speridlabs Iris-Z export is blocked for both tasks: image generation and "
        "depth run a multi-step sampling loop over a transformer and the FLUX.2 "
        "VAE, which has no exportable graph and backend runtime contract (ADR 0030)."
    ),
    "depth_anything3": (
        "Depth Anything 3 currently rejects export for every format; its "
        "depth graph has not been added to the exported-runtime contract."
    ),
    "domedetr": (
        "Dome-DETR rejects export for every format. PAQI sets the query count "
        "per image, so a traced graph is only valid for the image it was traced "
        "on; a static formulation would need the greedy density-adaptive NMS "
        "unrolled over all 250-1500 candidates. Use D-FINE for an exportable "
        "DETR."
    ),
    "eomt": "EoMT instance and panoptic export do not yet have runtime parsing.",
    "l2cs": (
        "The L2CS gaze export contract supports ONNX, TorchScript, ExecuTorch, "
        "TensorRT, and OpenVINO only."
    ),
    "hrnet": (
        "The HRNet person-crop pose-head export contract supports ONNX, "
        "TorchScript, OpenVINO, and TensorRT only."
    ),
    "dekr": (
        "The raw two-output DEKR pose graph export contract supports ONNX, "
        "TorchScript, OpenVINO, and TensorRT only."
    ),
    "sam": "Promptable model export is out of scope for the v1 runtime contract.",
    "sam2": "Promptable model export is out of scope for the v1 runtime contract.",
    "edgetam": "Promptable model export is out of scope for the v1 runtime contract.",
    "sam3": "Promptable model export is out of scope for the v1 runtime contract.",
    "sam31": "Promptable model export is out of scope for the v1 runtime contract.",
    "mobilesam": "Promptable model export is out of scope for the v1 runtime contract.",
    "grounding_dino": "Open-vocabulary runtime export is out of scope for v1.",
    "owlv2": "Open-vocabulary runtime export is out of scope for v1.",
    "omdet_turbo": "Open-vocabulary runtime export is out of scope for v1.",
    "ov_deim": "Open-vocabulary runtime export is out of scope for v1.",
    "florence2": "Generative VLM export is out of scope for v1.",
    "kosmos2": "Generative VLM export is out of scope for v1.",
    "lfm2vl": "Generative VLM export is out of scope for v1.",
    "internvl3": "Generative VLM export is out of scope for v1.",
    "qwen3vl": "Generative VLM export is out of scope for v1.",
    "qwen3vl_embedding": "VLM embedding export is out of scope for v1.",
    "smolvlm2": "Generative VLM export is out of scope for v1.",
    "locateanything": "Generative VLM export is out of scope for v1.",
    "northmicrovision": "Generative VLM export is out of scope for v1.",
    "gemma4": "Generative VLM export is out of scope for v1.",
    "moondream": "Generative VLM export is out of scope for v1.",
    "sensenovavision": "Generative VLM export is out of scope for v1.",
    "libremodus": "Generative VLM export is out of scope for v1.",
    "wevisonevl": "Generative VLM export is out of scope for v1.",
    "deepseekocr": "Generative VLM export is out of scope for v1.",
    "paddleocrvl": "Generative VLM export is out of scope for v1.",
    "glmocr": "Generative VLM export is out of scope for v1.",
    "falconocr": "Generative VLM export is out of scope for v1.",
    "falconperception": "Generative VLM export is out of scope for v1.",
}

_NCNN_BLOCKS = {
    "deformable_detr": "Deformable DETR",
    "detr": "DETR",
    "dinodetr": "DINO-DETR",
    "dfine": "D-FINE",
    "lwdetr": "LW-DETR",
    "deim": "DEIM",
    "deimv2": "DEIMv2",
    "tinyformer": "TinyFormer",
    "rtdetr": "RT-DETR",
    "riodetrv2": "RiO-DETRv2",
    "rtdetrv2": "RT-DETRv2",
    "rtdetrv4": "RT-DETRv4",
    "rfdetr": "RF-DETR",
    "ec": "EC",
    "loopdvr": "LoopDVR",
    "ppdoclayoutv3": "PP-DocLayoutV3",
}


_add(
    "validated",
    ("yolonas",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph is cut after "
        "the head convolutions and LibreYOLO decodes on the host. On a Metis "
        "M.2 Max, YOLO-NAS-s/m/l are within 0.5 mAP50-95 of FP32 on a paired "
        "1000-image COCO val2017 subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: s, m, l. axelera-devkit / axelera-rt 1.9.0, Linux "
        "x86_64 compile, INT8, batch 1, fixed square input"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("pose",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; LibreYOLO windows the "
        "raw outputs, equalizes the keypoint branch and caps the class "
        "branch, and decodes boxes and keypoints on the host. On a Metis M.2 "
        "Max, YOLO-NAS-pose-m/l are within 1.0 keypoint mAP50-95 of FP32 on "
        "300 COCO val2017 person images (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: m, l; n and s are supported with a measured drop "
        "(SIZE_ACCURACY_NOTES, docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed square input"
    ),
)
_add(
    "validated",
    ("yolonas",),
    ("obb",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; LibreYOLO decodes the "
        "rotated boxes on the host. On a Metis M.2 Max, YOLO-NAS-R-s/m/l are "
        "within 1.0 mAP50-95 of FP32 on a paired 300-tile DOTA-v2.0 val "
        "subset (docs/axelera.md); calibration data must be passed."
    ),
    since="1.7",
    constraint=(
        "validated sizes: s, m, l (300 DOTA-v2.0 tiles). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed square "
        "input"
    ),
)
_add(
    "validated",
    ("resnet",),
    ("classify",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole classifier "
        "graph runs on the Metis AIPU and the host applies the softmax. On a "
        "Metis M.2 Max, ResNet-18/34/50/101 are within 1.0 top-1 point of "
        "FP32 on a paired 1000-image ImageNetV2 set when calibrated on "
        "images from their own domain (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: 18, 34, 50, 101, calibrated with in-domain images "
        "(data=; the coco128 fallback costs about 0.5 more top-1). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed 224 input"
    ),
)
_add(
    "validated",
    ("mobilenetv4",),
    ("classify",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; LibreYOLO equalizes and "
        "bounds MobileNetV4's residual streams before export, calibrates with "
        "histogram activation ranges, and the whole classifier runs on the "
        "Metis AIPU. On a Metis M.2 Max, MobileNetV4-m, and -s with learned "
        "INT8 rounding of every layer, are within 1.0 top-1 point of FP32 on a "
        "paired 1000-image ImageNetV2 set when calibrated on images from their "
        "own domain (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: m, s (learned INT8 rounding, AXELERA_SIZE_RECIPES); l "
        "is supported with a measured drop (SIZE_ACCURACY_NOTES, docs/axelera.md), "
        "calibrated with in-domain images (data=). axelera-devkit / axelera-rt "
        "1.9.0, Linux x86_64 compile, INT8, batch 1, fixed 224 input"
    ),
)
_add(
    "validated",
    ("efficientnetv2",),
    ("classify",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole classifier runs "
        "on the Metis AIPU. For b1, b2 and b3 an exact graph pass reads the "
        "stage-0 residual's skip through an identity 1x1 convolution (without "
        "it the compiled model lists the skip buffer as a second output). On a "
        "Metis M.2 Max, at their native sizes on a paired 1000-image ImageNetV2 "
        "set, b1 and b3 are within 1.0 top-1 point of FP32; b0 and b2 are "
        "supported with measured drops (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: b1, b3; supported sizes: b0, b2 (measured drops, "
        "SIZE_ACCURACY_NOTES). axelera-devkit / axelera-rt 1.9.0, Linux x86_64 "
        "compile, INT8, batch 1, fixed input (b0 224, b1 240, b2 260, b3 300 px)"
    ),
)
_add(
    "validated",
    ("vgg",),
    ("classify",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole classifier "
        "runs on the Metis AIPU, with the fully connected head expressed as "
        "convolutions (fc6 as one row convolution per row of the 7x7 map, an "
        "exact graph pass), and the host applies the softmax. On a Metis M.2 "
        "Max, VGG-16, VGG-19 and VGG-16-BN (histogram activation ranges) are "
        "within 1.0 top-1 point of FP32 on a paired 1000-image ImageNetV2 set; "
        "VGG-19-BN is supported with a larger measured drop (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: 16, 19, 16bn; supported sizes: 19bn (measured drop, "
        "SIZE_ACCURACY_NOTES); calibrated with in-domain images (data=). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed 224 input"
    ),
)
_add(
    "validated",
    ("alexnet",),
    ("classify",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole classifier "
        "runs on the Metis AIPU (its fully connected head included) and the "
        "host applies the softmax. On a Metis M.2 Max, AlexNet is within 1.0 "
        "top-1 point of FP32 on a paired 1000-image ImageNetV2 set "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: b; calibrated with in-domain images (data=). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed 224 input"
    ),
)
_add(
    "validated",
    ("quicksrnet",),
    ("restore",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole super-resolution "
        "graph runs on the Metis AIPU after its hidden channels are equalized "
        "through their Hardtanh bounds and each weight's INT8 rounding direction "
        "is learned on the calibration images (biases corrected). QuickSRNet-m2 "
        "keeps PSNR 0.20 dB below FP32 on 296 COCO crops, 2x from 128 px, and "
        "0.17 dB on a held-out half of them (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: m2 (learned INT8 rounding, AXELERA_SIZE_RECIPES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed input canvas (smaller images are padded)"
    ),
)
_add(
    "validated",
    ("realesrgan",),
    ("restore",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain. Real-ESRGAN-x4 (RRDB) runs "
        "as three compiled parts with the trunk skip added on the host (its whole "
        "graph's constants overflow the Metis DDR pool) and keeps PSNR within "
        "0.06 dB of FP32 on 296 COCO crops, 4x from 64 px (the library export "
        "gives the same 22.44 dB as the first measurement). For the compact "
        "network (x4t) the convolution "
        "trunk runs on the Metis AIPU and the host applies the pixel shuffle and "
        "the nearest-upsampled input skip (layout restore_shuffle_skip_v1); with "
        "its conv+PReLU trunk equalized before calibration (exact) it keeps PSNR "
        "0.19 dB below FP32. Real-ESRGAN-x2 runs the same three "
        "parts after an exact pixel-unshuffle convolution and, with histogram "
        "activation ranges, keeps PSNR 0.28 dB below FP32 on 296 COCO crops, 2x "
        "from 128 px (0.34 dB with min-max ranges; docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: x4 (three compiled parts), x4t (equalized trunk, "
        "AXELERA_SIZE_RECIPES) and x2 (three compiled parts, histogram "
        "activation ranges). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed input canvas, 64x64 for x4/x4t and 128x128 for x2 (smaller images "
        "are padded)"
    ),
)
_add(
    "available",
    ("midas",),
    ("depth",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole MiDaS-s graph "
        "runs on the Metis AIPU and the host resizes the relative inverse depth. "
        "Supported, not validated: the device depth agrees with FP32 at AbsRel "
        "0.069 (delta1 0.94) on 300 COCO val2017 images at 256 px "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: s (measured drop, SIZE_ACCURACY_NOTES); l (DPT ViT-L) "
        "does not quantize with SDK 1.9.0 (BLOCKED_SIZES). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed input canvas (images are stretched to it)"
    ),
)
_add(
    "available",
    ("deeplabv3",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole DeepLabV3 graph "
        "runs on the Metis AIPU after exact graph rewrites (the ASPP "
        "image-pooling branch becomes a broadcast add, oversized ASPP "
        "convolutions are split by channels, and for R50/R101 each dilated ASPP "
        "convolution runs as per-tap 1x1 convolutions plus zero-filled shifts), "
        "and the host upsamples the class logits. Supported, not validated: on a "
        "paired 300-image COCO val2017 set with VOC-21 masks mIoU stays below "
        "FP32 by 3.77 points (MobileNetV3), 5.09 (R50) and 20.93 (R101; "
        "docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: mv3, r50, r101 (measured drops, SIZE_ACCURACY_NOTES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux "
        "x86_64 compile, INT8, batch 1, fixed 520x520 input"
    ),
)
_add(
    "available",
    ("rtmdet",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph stops after "
        "each level's box and class convolutions, CSPNeXt pointwise-conv inputs "
        "are equalized on the export copy (FP32 outputs unchanged), and "
        "LibreYOLO decodes on the host. Supported, not validated: on a Metis M.2 "
        "Max the mAP50-95 drops below FP32 are RTMDet-t 2.29, RTMDet-s 4.40 "
        "(with learned INT8 rounding of its pointwise convolutions), RTMDet-m "
        "2.66, RTMDet-l 1.87 and RTMDet-x 3.72 (four compiled parts: its PAFPN "
        "does not fit compiled whole) on a paired 1000-image COCO val2017 subset "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: t, s, m, l, x (measured drop, SIZE_ACCURACY_NOTES; x as "
        "four compiled parts, AXELERA_SIZE_RECIPES). axelera-devkit / axelera-rt 1.9.0, "
        "Linux x86_64 compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "available",
    ("rtmdet",),
    ("segment",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the device returns each "
        "level's box, class and dynamic-kernel outputs plus the stride-8 mask "
        "feature, and LibreYOLO's own RTMDet-Ins postprocess (box decode, NMS, "
        "dynamic-kernel mask decode) runs on the host. Supported, not "
        "validated: on a Metis M.2 Max the mask / box mAP50-95 drops below FP32 "
        "are RTMDet-Ins-t 1.44 / 2.51, RTMDet-Ins-s 3.27 / 5.02 (with learned INT8 rounding of its pointwise convolutions), RTMDet-Ins-m "
        "0.79 / 3.96, RTMDet-Ins-l 0.50 / 5.34 and RTMDet-Ins-x 1.50 / 4.48 on a "
        "paired 1000-image COCO val2017 subset (docs/axelera.md). RTMDet-Ins-x "
        "runs as six compiled parts (backbone + first reduce, one per PAFPN "
        "block with its level's heads, the mask-feature module); host: "
        "resize+concat between parts, no weights."
    ),
    since="1.7",
    constraint=(
        "supported sizes: t, s, m, l, x (measured drop, SIZE_ACCURACY_NOTES; x "
        "as six compiled parts). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("fcn",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole FCN graph runs "
        "on the Metis AIPU and the host upsamples the class logits and takes the "
        "argmax. On a Metis M.2 Max, FCN-ResNet50/101 are within 1.0 mIoU "
        "point of FP32 on a paired 300-image COCO val2017 set with VOC-21 masks "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: r50, r101. axelera-devkit / axelera-rt 1.9.0, Linux "
        "x86_64 compile, INT8, batch 1, fixed 520x520 input"
    ),
)
_add(
    "validated",
    ("yolox",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph is cut after "
        "the box, objectness and class convolutions and LibreYOLO decodes on "
        "the host. On a Metis M.2 Max, YOLOX-t, -s, -m, -l and -x are within "
        "0.8 mAP50-95 of FP32 on a paired 1000-image COCO val2017 subset "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t, s, m, l, x; n is supported with a measured drop "
        "(on-device results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo2",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the [region] head "
        "convolution is split into box, objectness and class convolutions, "
        "the [reorg] passthrough runs as an exact one-hot convolution, and "
        "LibreYOLO decodes the anchors (softmax over the classes) on the host. "
        "On a Metis M.2 Max, YOLOv2-tiny and YOLOv2 are within 1.0 mAP50-95 "
        "of FP32 on a paired 1000-image COCO val2017 subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t, b. axelera-devkit / axelera-rt 1.9.0, Linux x86_64 "
        "compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo4",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; each head convolution "
        "is split into box, objectness and class convolutions and LibreYOLO "
        "decodes the anchors on the host. On a Metis M.2 Max, YOLOv4-tiny is "
        "within 0.6 mAP50-95 of FP32 on a paired 1000-image COCO val2017 "
        "subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t; b is supported with a measured drop (on-device "
        "results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo3",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; as for YOLOv4, each head "
        "convolution is split into box, objectness and class convolutions and "
        "LibreYOLO decodes the anchors on the host. On a Metis M.2 Max, "
        "YOLOv3-tiny, YOLOv3 and YOLOv3-SPP are within 0.8 mAP50-95 of FP32 "
        "on a paired "
        "1000-image COCO val2017 subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t, b, spp (on-device results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo7",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; RepConv branches and "
        "the implicit-knowledge terms fold into the convolutions, each head "
        "convolution is split into box, objectness and class convolutions, and "
        "LibreYOLO decodes the anchors on the host. On a Metis M.2 Max, YOLOv7 "
        "is within 0.2 mAP50-95 of FP32 on a paired 1000-image COCO val2017 "
        "subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: b (on-device results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("ppyoloe",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; RepVGG blocks are fused, "
        "the graph is cut after the distribution and class convolutions and "
        "LibreYOLO decodes on the host like YOLO-NAS. On a Metis M.2 Max, "
        "PP-YOLOE-l is within 0.4 mAP50-95 of FP32 on a paired 1000-image COCO "
        "val2017 subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: l, m (m with histogram activation ranges); s and x are supported with a measured drop "
        "(SIZE_ACCURACY_NOTES, docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "available",
    ("picodet",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph stops after "
        "each level's box-distribution and class convolutions, ESNet's channel "
        "shuffles become fixed permutation convolutions, and LibreYOLO decodes "
        "on the host. Supported, not validated: on a Metis M.2 Max against FP32 "
        "on a paired 1000-image COCO val2017 subset PicoDet-s loses 2.3, "
        "PicoDet-m 2.9 and PicoDet-l 1.7 mAP50-95 (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: s, m, l (measured drop, SIZE_ACCURACY_NOTES). "
        "axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "blocked",
    ("l2cs",),
    ("gaze",),
    ("axelera",),
    reason=(
        "L2CS's published checkpoint is trained on Gaze360, whose licence forbids "
        "redistributing models trained on it: LibreYOLO cannot mirror it, only "
        "fetch it from the authors, so no Axelera export is measured or shipped "
        "for it (non-redistributable weights; non-commercial ones would be "
        "fine)."
    ),
)
_add(
    "validated",
    ("ssd",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain in two parts with conv4_3's "
        "L2Norm on the host between them (no Metis operator for a per-pixel "
        "division by the channel norm): part 1 runs the VGG trunk and the level "
        "1-5 heads, part 2 the level-0 heads, and LibreYOLO decodes the 8,732 "
        "default boxes on the host. On a Metis M.2 Max, SSD300 is within 0.1 "
        "mAP50-95 of FP32 on a paired 1000-image COCO val2017 subset "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: 300 (two .axm parts + metadata parts; keep them together). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed 300x300 input"
    ),
)
_add(
    "available",
    ("retinanet",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain on one fixed square "
        "canvas (the image fitted inside, padded bottom-right; 1024x1024 by "
        "default for R50); the graph stops after the box-delta and class "
        "convolutions and LibreYOLO rebuilds the anchors on the host. Supported, "
        "not validated: on a Metis M.2 Max RetinaNet-R50 scores 1.11 mAP50-95 "
        "below the PyTorch model's own val() on 1000 COCO val2017 images (0.3410 "
        "vs 0.3521): 0.49 from the canvas (FP32 0.3472) and 0.62 from INT8. "
        "The 1024 canvas is about 1.64x the device compute of 800; imgsz=800 "
        "is faster and scores 2.25 below (0.3296; docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: r50 (measured drop, SIZE_ACCURACY_NOTES), fixed "
        "1024x1024 canvas by default (imgsz=800 for speed); r50v2 is blocked "
        "(GroupNorm head, BLOCKED_SIZES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1"
    ),
)
_add(
    "available",
    ("efficientdet",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole EfficientDet "
        "graph runs on the Metis AIPU after exact rewrites of the BiFPN fusion "
        "(division by a constant as a multiplication, the stacked weighted sum "
        "as additions) and of the squeeze-excite averages (staged 2x2 pools), "
        "and the host decodes the boxes in float. Supported, not validated: on "
        "a Metis M.2 Max with per-channel activation ranges EfficientDet-d0 "
        "loses 1.78 mAP50-95 points against FP32 on 1000 COCO val2017 images; "
        "EfficientDet-d1 and -d2 run at d0's 512x512 canvas (their native 640 "
        "and 768 do not compile), which costs 3.10 and 5.31 points in FP32 and "
        "INT8 1.64 and 1.38 more (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: d0, d1 and d2 (d1 and d2 at a fixed 512x512 canvas; "
        "measured drops, SIZE_ACCURACY_NOTES); d3 and d4 do not compile "
        "(BLOCKED_SIZES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed input size"
    ),
)
_add(
    "validated",
    ("yolo1",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole YOLOv1 graph "
        "runs on the Metis AIPU after exact rewrites: the [local] locally "
        "connected layer (an Einsum) as one convolution per 7x7 output "
        "position, every Darknet batch norm folded into its convolution, and "
        "the [connected] layer as row convolutions; the dense-grid decode "
        "runs on the host. YOLOv1-b on a Metis M.2 Max is within 0.3 "
        "mAP50-95 of FP32 on a paired 1000-image COCO val2017 subset limited "
        "to the 20 VOC classes (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: b (t has no published weights). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "available",
    ("fcos",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 multi-part export compiled with Axelera's toolchain. FCOS's head "
        "normalizes every convolution with GroupNorm (per-image statistics), "
        "which the INT8 toolchain has no form for, so the ResNet-FPN trunk, the "
        "four head convolutions (classification and regression towers stacked, "
        "on all five levels packed onto one canvas) and the predictor run on "
        "the Metis AIPU as six compiled parts, and the host applies each "
        "GroupNorm + ReLU and decodes the boxes. Supported, not validated: on a "
        "Metis M.2 Max FCOS-R50 loses 4.13 mAP50-95 points against FP32 on 1000 "
        "COCO val2017 images at its 800x800 canvas (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: r50 (measured drop, SIZE_ACCURACY_NOTES); fixed "
        "800x800 canvas by default. axelera-devkit / axelera-rt 1.9.0, Linux "
        "x86_64 compile, INT8, batch 1"
    ),
)
_add(
    "validated",
    ("yolo9",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph is cut after "
        "the head convolutions, class-tower activations and the class and "
        "distance logits are bounded inside the convolutions, and LibreYOLO "
        "decodes on the host. YOLO9-t, -s, -m and -c on a Metis M.2 Max are "
        "within 0.6 mAP50-95 of FP32 on a paired 1000-image COCO val2017 subset "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t, s, m, c (on-device results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo9_p2",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; YOLO9-P2 keeps YOLO9's "
        "head towers and adds a stride-4 level, so the graph is cut after the "
        "four levels' head convolutions with the YOLO9 output windows and "
        "LibreYOLO decodes on the host. YOLO9-P2-s (the VisDrone research "
        "preview, non-commercial) on a Metis M.2 Max is within 0.3 mAP50-95 "
        "of FP32 on 448 VisDrone2019-DET val images, calibrated on 100 other "
        "val images (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: s (t has no published checkpoint). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, fixed input size"
    ),
)
_add(
    "validated",
    ("yolo9_e2e",),
    ("detect",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the graph is cut after "
        "the one-to-one head convolutions (the branch YOLO9-E2E's NMS-free "
        "inference decodes), with the YOLO9 output windows and class-tower "
        "bound, and LibreYOLO decodes on the host. YOLO9-E2E-t, -s, -m and -c "
        "on a Metis M.2 Max are within 0.8 mAP50-95 of FP32 on a paired "
        "1000-image COCO val2017 subset (docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: t, s, m, c (on-device results in docs/axelera.md). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed input size"
    ),
)
_add(
    "blocked",
    ("dekr",),
    ("pose",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "validated",
    ("hrnet",),
    ("pose",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain as 14 compiled parts: the trunk "
        "to stage 3, one part per branch of each stage-4 module, and the heatmap "
        "layer; between parts the host only upsamples (nearest) and concatenates "
        "channels, and each fusion's sum runs in the next part as a fixed 1x1 conv. "
        "Compiled as one graph, the device output drifts from the quantized model "
        "through stage 4's fusion modules. On a Metis M.2 Max, HRNet-w32 is within "
        "1.0 keypoint mAP50-95 of FP32 on 1172 COCO val2017 person crops "
        "(docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "validated sizes: w32 (256x192 person crops; slower than the FP32 CPU at "
        "batch 1 with 4 host threads, 4.02 vs 4.98 img/s, 2.6x faster batched); w48 "
        "(384x288) is supported with a measured drop (SIZE_ACCURACY_NOTES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, fixed crop input"
    ),
)
_add(
    "blocked",
    ("zipdepth",),
    ("depth",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("centernet",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("convnext",),
    ("classify",),
    ("axelera",),
    reason=(
        "ConvNeXt normalizes every block with a per-pixel LayerNorm (each pixel "
        "divided by the standard deviation of its own channels). The channel "
        "mean and variance have exact AIPU forms, but the reciprocal square "
        "root of that per-pixel variance has none, and it sits right before "
        "the block's GELU, so it cannot be folded into a convolution; with SDK "
        "1.9 quantization stops on the stem's channel ReduceMean. Running each "
        "LayerNorm on the host between accelerated parts would need about 23 "
        "parts for ConvNeXt-t (18 blocks, stem and three downsampling layers). "
        "A hybrid export (convolutions on the Metis, LayerNorms on the host) "
        "is the route if it is ever needed."
    ),
)
_add(
    "blocked",
    ("convnextv2",),
    ("classify",),
    ("axelera",),
    reason=(
        "ConvNeXt V2 normalizes every block with a per-pixel LayerNorm and "
        "Global Response Normalization (each channel scaled by its spatial L2 "
        "norm over the mean of those norms), data-dependent divisions and "
        "square roots that the AIPU does not run; with SDK 1.9 quantization "
        "stops on the first LayerNorm."
    ),
)
_add(
    "blocked",
    ("ec",),
    ("detect",),
    ("axelera",),
    reason=(
        "EC's decoder samples features with gather-based deformable attention "
        "(bounds masks, data-dependent Gather) and LayerNorm; with SDK 1.9 "
        "quantization has no converter for its GreaterOrEqual masks, and the "
        "host can only run operators before or after the accelerated graph."
    ),
)
_add(
    "blocked",
    ("tinyformer",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("nafnet",),
    ("restore",),
    ("axelera",),
    reason=(
        "Not available yet: no trained LibreYOLO NAFNet weights are published, "
        "so there is no model to export and measure on a Metis. Known work for "
        "when weights exist: the input skip around the whole graph runs on the "
        "host (as for Real-ESRGAN), and every block's per-pixel LayerNorm has "
        "the same reciprocal square root as ConvNeXt's."
    ),
)
_add(
    "available",
    ("dexined",),
    ("edge",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole DexiNed graph "
        "runs on the Metis AIPU and the host resizes the fused edge probability "
        "map. Supported, not validated: measured as fidelity to FP32 (no BIPED "
        "ground truth was used): on 300 COCO val2017 images at 352 px the device "
        "edge maps keep cosine 0.997 and edge-pixel F1 0.965 at 0.5 against FP32 "
        "(docs/axelera.md). Weights: LibreYOLO neither hosts nor downloads the "
        "upstream checkpoint (MIT code; trained on BIPED, whose terms are "
        "non-commercial); the user supplies it and converts it locally."
    ),
    since="1.7",
    constraint=(
        "supported sizes: b (measured fidelity, SIZE_ACCURACY_NOTES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1, "
        "fixed 352x352 input"
    ),
)
_add(
    "blocked",
    ("feynobg",),
    ("matte",),
    ("axelera",),
    reason=(
        "Out of scope: FeyNobg (BiRefNet) runs a Swin-L transformer backbone; "
        "Axelera Metis support covers CNN backbones (docs/axelera.md section 11)."
    ),
)
_add(
    "blocked",
    ("fomo",),
    ("point",),
    ("axelera",),
    reason=(
        "Not available yet: the published LibreFOMO checkpoints (s, m, l) are "
        "architecture-only, randomly initialised weights, so there is no trained "
        "model to export and measure on a Metis. The network is a small "
        "MobileNetV2-style CNN with a 1x1 head, with no operator known to block "
        "the Axelera toolchain."
    ),
)
_add(
    "blocked",
    ("teed",),
    ("edge",),
    ("axelera",),
    reason=(
        "TEED's Smish activation takes a logarithm, which Axelera's 1.9 INT8 "
        "toolchain has no form for (quantization stops on the Log); no trained "
        "LibreYOLO weights are published to measure an exported model against."
    ),
)
_add(
    "available",
    ("ddrnet",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; DDRNet runs on the Metis "
        "AIPU as three compiled parts at its native 1024x2048 frame, as PIDNet "
        "(both branches with the DAPPM's per-branch layers; the DAPPM sums and "
        "compression; the head), joined on the host by bilinear upsampling and "
        "channel concatenation only. Compiled whole, the compiler did not finish "
        "in 3 hours. Supported, not validated: DDRNet is trained on Cityscapes, "
        "so the paired measurement is fidelity to FP32 at the same frame on COCO "
        "val2017 images (s: mIoU 0.791, 94.0% of pixels agree on 300; m: 0.810, "
        "94.5% on 300; docs/axelera.md); the loss is in the high-resolution "
        "branch. Faster than the FP32 CPU at 4 host threads (its best run, batch "
        "1): s 3.04 / 7.46 img/s at batch 1 / 8 vs 1.90; m 1.46 / 4.61 vs 0.57."
    ),
    since="1.9",
    constraint=(
        "supported sizes: s, m (measured fidelity, SIZE_ACCURACY_NOTES); l has "
        "no published Cityscapes checkpoint (UNMEASURED_SIZES). axelera-devkit / "
        "axelera-rt 1.9.0, Linux x86_64 compile, INT8, batch 1 per part call, "
        "fixed 1024x2048 input (the native frame; height and width multiples of "
        "64, width a multiple of height)"
    ),
)
_add(
    "available",
    ("pidnet",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; PIDNet runs on the Metis AIPU "
        "as three compiled parts (the branches through layer 5 with the pyramid "
        "pooling's per-branch layers, the pooling sums, then the branch fusion and the "
        "head), joined on the host by bilinear upsampling and channel concatenation "
        "only. Compiled whole it collapses in INT8 (logit cosine about 0). Supported, "
        "not validated: PIDNet is trained on Cityscapes, so the paired measurement is "
        "fidelity to FP32 on COCO val2017 images at 1024x1024 (s: mIoU 0.864, 95.0% "
        "of pixels agree on 300; m: 0.825, 95.3% on 96; l: 0.820, 95.1% on 100; "
        "docs/axelera.md). Faster than the FP32 CPU (4 host threads): s 7.36 vs "
        "2.93 img/s batched, 5.17 vs 2.89 at batch 1; m 3.48 vs 0.56 and 1.75 vs "
        "0.50; l 4.07 vs 0.49 and 1.92 vs 0.48. PIDNet-m calibrates slowly in the "
        "SDK (about a minute per image): it was measured with fraction=0.25 (32 "
        "coco128 images), its default when fraction is left unset."
    ),
    since="1.7",
    constraint=(
        "supported sizes: s, m, l (measured fidelity, SIZE_ACCURACY_NOTES). axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1 per part call, fixed 1024x1024 input (a multiple of 64)"
    ),
)
_add(
    "available",
    ("ppliteseg",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole PP-LiteSeg "
        "graph runs on the Metis AIPU after exact graph rewrites (channel "
        "reductions as 1x1 convolutions, pyramid-pool resizes as factor-2/3 "
        "steps, wide pool windows staged, and each UAFM blend as "
        "x * sigmoid(z) + skip * sigmoid(-z): the native 1 - sigmoid(z) breaks "
        "under INT8) and the host upsamples the class logits. Supported, not "
        "validated: PP-LiteSeg is trained on Cityscapes, so the paired "
        "measurement is fidelity to FP32 on 1000 COCO val2017 images (device "
        "labels against FP32 labels: mIoU t50 0.850, b50 0.857, t75 0.807, "
        "b75 0.848; docs/axelera.md)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: t50, b50, t75, b75 (measured fidelity, "
        "SIZE_ACCURACY_NOTES). axelera-devkit / axelera-rt 1.9.0, Linux x86_64 "
        "compile, INT8, batch 1, fixed 512x1024 (t50, b50) or 768x1536 (t75, "
        "b75) input"
    ),
)
_add(
    "available",
    ("unet",),
    ("semantic",),
    ("axelera",),
    reason=(
        "INT8 export compiled with Axelera's toolchain; the whole UNet-s graph "
        "runs on the Metis AIPU at its 512x1024 training crop and the host "
        "upsamples the class logits. Supported, not validated: UNet is trained "
        "on Cityscapes, so the paired measurement is fidelity to FP32 on 1000 "
        "COCO val2017 images (device labels against FP32 labels: mIoU 0.856, "
        "95.3% of pixels agree, with histogram activation ranges; docs/axelera.md). "
        "The SDK 1.9 compile takes about 11-13 hours; at the full 1024x2048 frame "
        "lowering finds no L1 tiling (4.7 MB needed, 4.1 MB available)."
    ),
    since="1.7",
    constraint=(
        "supported sizes: s (measured fidelity, SIZE_ACCURACY_NOTES). "
        "axelera-devkit / axelera-rt 1.9.0, Linux x86_64 compile, INT8, "
        "batch 1, fixed 512x1024 input"
    ),
)
_add(
    "blocked",
    ("rtdetr", "rtdetrv2", "dfine", "deim", "deimv2", "rtdetrv4"),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("faster_rcnn",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("ppdoclayoutv3",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("mask_rcnn",),
    ("detect", "segment"),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("rtdetrv2", "riodetrv2"),
    ("obb",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("dinodetr",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("deformable_detr",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("dfine",),
    ("segment",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("detr",),
    ("detect",),
    ("axelera",),
    reason=(
        "not supported on Metis: part of the network would run on the host CPU, and "
        "Axelera support means the whole network runs on the Metis."
    ),
)
_add(
    "blocked",
    ("rfdetr",),
    ("detect",),
    ("axelera",),
    reason=(
        "RF-DETR needs attention, data-dependent TopK/Gather and grid_sample, "
        "which Axelera's compiler does not place on the AIPU, and the host can "
        "only run operators before or after the accelerated graph."
    ),
)


def get_support(family: str, task: str, fmt: str) -> SupportEntry:
    """Return the canonical support entry for an export combination."""
    family = str(family or "").lower()
    task = str(task or "detect").lower()
    fmt = str(fmt or "").lower()
    if task not in TASKS:
        return SupportEntry("blocked", f"{task!r} is not a canonical LibreYOLO task.")
    if fmt not in EXPORT_FORMATS:
        return SupportEntry("blocked", f"{fmt!r} is not a registered export format.")

    exact = SUPPORT.get((family, task, fmt))
    if exact is not None:
        return exact
    if family in _FAMILY_BLOCKS:
        return SupportEntry("blocked", _FAMILY_BLOCKS[family])
    if task in _TASK_BLOCKS:
        return SupportEntry("blocked", _TASK_BLOCKS[task])
    if fmt == "ncnn" and family in _NCNN_BLOCKS:
        label = _NCNN_BLOCKS[family]
        return SupportEntry(
            "blocked",
            f"NCNN export is not supported for {label}: the model requires decoder "
            "or sampling operations unavailable in NCNN. "
            "Use ONNX, OpenVINO, TorchScript, or TensorRT instead.",
        )
    if fmt == "mnn":
        return SupportEntry(
            "blocked",
            "MNN v1 has no implemented runtime contract for this family and task.",
        )
    if fmt == "rknn":
        return SupportEntry(
            "blocked",
            "RKNN v1 is limited to the exact simulator-tested detection variants: "
            "YOLO9-t, YOLO9-E2E-t, YOLO-NAS-s, and PicoDet-s on RK3588.",
        )
    if fmt == "axelera":
        return SupportEntry(
            "blocked",
            "This family and task have not been compiled or measured on "
            "Axelera Metis; docs/axelera.md lists the supported ones.",
        )
    if fmt in {"tensorrt", "openvino", "qnn"}:
        runtime = {
            "tensorrt": "TensorRT",
            "openvino": "OpenVINO",
            "qnn": "Qualcomm QNN",
        }[fmt]
        return SupportEntry(
            "available",
            f"The converter path is available, but the project has not yet "
            f"recorded {runtime} runtime parity for this family and task.",
        )
    if fmt == "tflite":
        return SupportEntry(
            "blocked",
            "This family and task have not been validated through the ONNX-to-TFLite path.",
        )
    if fmt == "paddle":
        return SupportEntry(
            "blocked",
            "This family and task have not been validated through the "
            "ONNX-to-Paddle conversion path.",
        )
    if fmt == "coreai":
        return SupportEntry(
            "blocked",
            "This family and task have not been validated for Core AI export.",
        )
    if fmt == "coreml":
        return SupportEntry(
            "blocked",
            "This family and task are not covered by the family-aware CoreML wrapper.",
        )
    return SupportEntry(
        "available",
        "Conversion is implemented; numeric runtime parity has not been recorded "
        "for this combination.",
    )


def iter_entries(
    tier: Tier | None = None,
) -> Iterator[tuple[tuple[str, str, str], SupportEntry]]:
    """Iterate explicit matrix entries, optionally filtered by tier."""
    for key, entry in sorted(SUPPORT.items()):
        if tier is None or entry.tier == tier:
            yield key, entry


def iter_validated() -> Iterator[tuple[tuple[str, str, str], SupportEntry]]:
    """Iterate explicit parity-validated entries."""
    return iter_entries("validated")


def iter_blocked() -> Iterator[tuple[tuple[str, str, str], SupportEntry]]:
    """Iterate explicit blocked entries."""
    return iter_entries("blocked")


#: Sizes that export and run but sit more than 1.0 point below FP32 on their
#: paired measurement set: supported, not validated. Informational only: the
#: export logs the note as one warning and proceeds. Each note quotes the number
#: measured with the recipe the library uses for that size
#: (``libreyolo.export.axelera.AXELERA_SIZE_RECIPES``).
SIZE_ACCURACY_NOTES: dict[tuple[str, str, str], dict[str, str]] = {
    ("fcos", "detect", "axelera"): {
        "r50": (
            "measured mAP50-95 drop 4.13 points vs FP32 (0.3405 vs 0.3818 on 1000 "
            "COCO val2017 images at the 800x800 canvas; -3.43 on 300; six compiled "
            "parts with GroupNorm on the host)"
        ),
    },
    ("mobilenetv4", "classify", "axelera"): {
        "l": (
            "measured top-1 drop 1.7 points vs FP32 (0.710 vs 0.727 on a paired "
            "1000-image ImageNetV2 set; min-max ranges with the residual-stream "
            "transform)"
        ),
    },
    ("efficientnetv2", "classify", "axelera"): {
        "b0": (
            "measured top-1 drop 1.1 points vs FP32 (0.656 vs 0.667 on a paired "
            "1000-image ImageNetV2 set; 1.0 on a second compile)"
        ),
        "b2": (
            "measured top-1 drop 1.3 points vs FP32 (0.693 vs 0.706 on a paired "
            "1000-image ImageNetV2 set at 260 px)"
        ),
    },
    ("dexined", "edge", "axelera"): {
        "b": (
            "measured edge-pixel F1 0.965 vs FP32 edges at 0.5 (cosine 0.997, MAE "
            "0.013 on 300 COCO val2017 images at 352 px; fidelity, no BIPED ground "
            "truth)"
        ),
    },
    ("midas", "depth", "axelera"): {
        "s": (
            "measured depth error vs FP32 (AbsRel 0.069, delta1 0.94 between the "
            "device and the FP32 model on 300 COCO val2017 images at 256 px; "
            "the validated bar is AbsRel 0.02)"
        ),
    },
    ("picodet", "detect", "axelera"): {
        "s": (
            "measured mAP50-95 drop 2.34 points vs FP32 (0.2453 vs 0.2687 on "
            "1000 COCO val2017 images; 1.28 on 300)"
        ),
        "m": (
            "measured mAP50-95 drop 2.86 points vs FP32 (0.3163 vs 0.3449 on "
            "1000 COCO val2017 images)"
        ),
        "l": (
            "measured mAP50-95 drop 1.70 points vs FP32 (0.3801 vs 0.3971 on "
            "1000 COCO val2017 images)"
        ),
    },
    ("ppliteseg", "semantic", "axelera"): {
        "t50": (
            "measured fidelity mIoU 0.850 vs FP32 labels (94.7% of pixels agree on "
            "1000 COCO val2017 images at 512x1024; PP-LiteSeg is Cityscapes-trained "
            "and no Cityscapes masks were used)"
        ),
        "b50": (
            "measured fidelity mIoU 0.857 vs FP32 labels (96.0% of pixels agree on "
            "1000 COCO val2017 images at 512x1024; PP-LiteSeg is Cityscapes-trained "
            "and no Cityscapes masks were used)"
        ),
        "t75": (
            "measured fidelity mIoU 0.807 vs FP32 labels (93.8% of pixels agree on "
            "1000 COCO val2017 images at 768x1536; PP-LiteSeg is Cityscapes-trained "
            "and no Cityscapes masks were used)"
        ),
        "b75": (
            "measured fidelity mIoU 0.848 vs FP32 labels (95.5% of pixels agree on "
            "1000 COCO val2017 images at 768x1536; PP-LiteSeg is Cityscapes-trained "
            "and no Cityscapes masks were used)"
        ),
    },
    ("ddrnet", "semantic", "axelera"): {
        "s": (
            "measured fidelity mIoU 0.791 vs FP32 labels (94.0% of pixels agree on "
            "300 COCO val2017 images at the native 1024x2048, three compiled parts; "
            "DDRNet is Cityscapes-trained and no Cityscapes masks were used)"
        ),
        "m": (
            "measured fidelity mIoU 0.810 vs FP32 labels (94.5% of pixels agree on "
            "300 COCO val2017 images at the native 1024x2048, three compiled parts; "
            "DDRNet is Cityscapes-trained and no Cityscapes masks were used)"
        ),
    },
    ("pidnet", "semantic", "axelera"): {
        "s": (
            "measured fidelity mIoU 0.864 vs FP32 labels (95.0% of pixels agree on "
            "300 COCO val2017 images at 1024x1024, three compiled parts; PIDNet is "
            "Cityscapes-trained and no Cityscapes masks were used)"
        ),
        "m": (
            "measured fidelity mIoU 0.825 vs FP32 labels (95.3% of pixels agree on "
            "96 COCO val2017 images at 1024x1024, three compiled parts, calibrated "
            "on 32 coco128 images; PIDNet is Cityscapes-trained and no Cityscapes "
            "masks were used)"
        ),
        "l": (
            "measured fidelity mIoU 0.820 vs FP32 labels (95.1% of pixels agree on "
            "100 COCO val2017 images at 1024x1024, three compiled parts; PIDNet is "
            "Cityscapes-trained and no Cityscapes masks were used)"
        ),
    },
    ("picosam3", "segment", "axelera"): {
        "pico": (
            "measured fidelity mask IoU 0.968 vs FP32 (pixel agreement 0.992 on 2360 "
            "ground-truth-box ROIs of 297 COCO val2017 images; no ground-truth masks "
            "in the pairing; picosam3/segment/pico/2026-11-19)"
        ),
    },
    ("unet", "semantic", "axelera"): {
        "s": (
            "measured fidelity mIoU 0.856 vs FP32 labels (95.3% of pixels agree "
            "on 1000 COCO val2017 images at 512x1024, histogram activation ranges; "
            "UNet is Cityscapes-trained and no Cityscapes masks were used)"
        ),
    },
    ("deeplabv3", "semantic", "axelera"): {
        "mv3": (
            "measured mIoU drop 3.77 points vs FP32 (0.4853 vs 0.5230 on 300 COCO "
            "val2017 images with VOC-21 masks at 520 px, the FP32 ONNX export "
            "through the same path)"
        ),
        "r50": (
            "measured mIoU drop 5.09 points vs FP32 (0.4734 vs 0.5243 on 300 COCO "
            "val2017 images with VOC-21 masks at 520 px, the FP32 ONNX export "
            "through the same path; ASPP as per-tap 1x1 convolutions plus shifts)"
        ),
        "r101": (
            "measured mIoU drop 20.93 points vs FP32 (0.3795 vs 0.5888 on 300 "
            "COCO val2017 images with VOC-21 masks at 520 px, the FP32 ONNX export "
            "through the same path; ASPP as per-tap 1x1 convolutions plus shifts). "
            "The loss happens on the device (device vs CPU-quantized output "
            "cosine 0.895; the CPU-quantized model itself stays within 0.4 mIoU "
            "of FP32 on 100 of those images, so no quantization recipe recovers "
            "it): check accuracy on your data, or use r50 or mv3"
        ),
    },
    ("vgg", "classify", "axelera"): {
        "19bn": (
            "measured top-1 drop 5.1 points vs FP32 (0.593 vs 0.644 on 1000 "
            "ImageNetV2 images, 250 ImageNetV2 calibration images, min-max "
            "ranges; histogram ranges gave -6.0)"
        ),
    },
    ("hrnet", "pose", "axelera"): {
        "w48": (
            "measured keypoint mAP50-95 drop 1.28 points vs FP32 (0.7727 vs 0.7855 "
            "on 1172 COCO val2017 person crops at 384x288; 14 compiled parts, as w32)"
        ),
    },
    ("rtmdet", "detect", "axelera"): {
        "t": (
            "measured mAP50-95 drop 2.29 points vs FP32 (0.3677 vs 0.3906 on 1000 "
            "COCO val2017 images, 64 coco128 calibration images, per-channel "
            "depthwise ranges and balanced CSPNeXt pointwise equalization)"
        ),
        "s": (
            "measured mAP50-95 drop 4.40 points vs FP32 (0.3681 vs 0.4121 on 1000 "
            "COCO val2017 images; -5.43 on 300, -5.15 on 1000 held-out images; 64 "
            "coco128 calibration images, per-channel depthwise ranges, balanced "
            "CSPNeXt pointwise equalization and learned INT8 rounding of the "
            "pointwise convolutions)"
        ),
        "m": (
            "measured mAP50-95 drop 2.66 points vs FP32 (0.4461 vs 0.4727 on 1000 "
            "COCO val2017 images; -2.11 on 300; 64 coco128 calibration images, "
            "per-channel depthwise ranges and balanced CSPNeXt pointwise "
            "equalization)"
        ),
        "l": (
            "measured mAP50-95 drop 1.87 points vs FP32 (0.4618 vs 0.4805 on 1000 "
            "COCO val2017 images; -1.92 on 300; 64 coco128 calibration images, "
            "per-channel depthwise ranges and balanced CSPNeXt pointwise "
            "equalization)"
        ),
        "x": (
            "measured mAP50-95 drop 3.72 points vs FP32 (0.4756 vs 0.5128 on 1000 "
            "COCO val2017 images; -3.48 on 300; 64 coco128 calibration images, "
            "per-channel depthwise ranges and balanced CSPNeXt pointwise "
            "equalization; four compiled parts joined on the host by nearest "
            "upsampling and channel concatenation)"
        ),
    },
    ("efficientdet", "detect", "axelera"): {
        "d0": (
            "measured mAP50-95 drop 1.78 points vs FP32 (0.3185 vs 0.3363 on 1000 "
            "COCO val2017 images; spread over small, medium and large objects)"
        ),
        "d1": (
            "measured mAP50-95 drop 4.74 points vs FP32 at its native 640 (0.3475 "
            "on the device at a fixed 512x512 canvas vs 0.3949 on 1000 COCO "
            "val2017 images): its native 640 does not compile (no L1 tiling fits), "
            "the smaller canvas costs 3.10 points (mostly small objects) and INT8 "
            "1.64"
        ),
        "d2": (
            "measured mAP50-95 drop 6.69 points vs FP32 at its native 768 (0.3606 "
            "on the device at a fixed 512x512 canvas vs 0.4275 on 1000 COCO "
            "val2017 images): its native 768 does not compile (no L1 tiling fits), "
            "the smaller canvas costs 5.31 points (mostly small objects) and INT8 "
            "1.38"
        ),
    },
    ("retinanet", "detect", "axelera"): {
        "r50": (
            "measured mAP50-95 drop 1.11 points vs FP32 PyTorch val() with "
            "RetinaNet's own resize at the default 1024x1024 canvas (0.3410 vs "
            "0.3521 on 1000 COCO val2017 images; FP32 on the same canvas 0.3472, "
            "so the canvas costs 0.49 and INT8 0.62); the 1024 canvas is about "
            "1.64x the device compute of 800, and imgsz=800 scores 0.3296 (-2.25: "
            "2.03 canvas, 0.22 INT8)"
        ),
    },
    ("rtmdet", "segment", "axelera"): {
        "t": (
            "measured mask mAP50-95 drop 1.44 points vs FP32 (0.3250 vs 0.3394 "
            "on 1000 COCO val2017 images; box 0.3574 vs 0.3825, -2.51; 64 "
            "coco128 calibration images, per-channel depthwise ranges and "
            "balanced CSPNeXt pointwise equalization)"
        ),
        "s": (
            "measured mask mAP50-95 drop 3.27 points vs FP32 (0.3392 vs 0.3719 "
            "on 1000 COCO val2017 images; box 0.3669 vs 0.4171, -5.02; 64 "
            "coco128 calibration images, per-channel depthwise ranges, "
            "balanced CSPNeXt pointwise equalization and learned INT8 rounding "
            "of the pointwise convolutions)"
        ),
        "m": (
            "measured box mAP50-95 drop 3.96 points vs FP32 (box 0.4149 vs 0.4545, "
            "mask 0.3932 vs 0.4011, -0.79, on 1000 COCO val2017 images; 64 "
            "coco128 calibration images, per-channel depthwise ranges and "
            "balanced CSPNeXt pointwise equalization)"
        ),
        "l": (
            "measured box mAP50-95 drop 5.34 points vs FP32 (box 0.4193 vs 0.4727, "
            "mask 0.4113 vs 0.4163, -0.50, on 1000 COCO val2017 images; 64 "
            "coco128 calibration images, per-channel depthwise ranges and "
            "balanced CSPNeXt pointwise equalization)"
        ),
        "x": (
            "measured mask mAP50-95 drop 1.50 points vs FP32 (0.4077 vs 0.4227 "
            "on 1000 COCO val2017 images; box 0.4394 vs 0.4842, -4.48; 64 "
            "coco128 calibration images, per-channel depthwise ranges). Six "
            "compiled parts: backbone + first reduce, one per PAFPN block with "
            "its level's heads, and the mask-feature module; host: resize+concat "
            "between parts, no weights"
        ),
    },
    ("ppyoloe", "detect", "axelera"): {
        "s": (
            "measured mAP50-95 drop 1.23 points vs FP32 (0.396 vs 0.409 on 1000 "
            "COCO val2017 images)"
        ),
        "x": (
            "measured mAP50-95 drop 1.08 points vs FP32 (0.481 vs 0.492 on 1000 "
            "COCO val2017 images; histogram activation ranges)"
        ),
    },
    ("yolo4", "detect", "axelera"): {
        "b": (
            "measured mAP50-95 drop 1.52 points vs FP32 (0.465 vs 0.481 on 1000 "
            "COCO val2017 images; histogram ranges and a [-6, 6] box-output "
            "window, without which the drop is 6.8)"
        ),
    },
    ("yolox", "detect", "axelera"): {
        "n": (
            "measured mAP50-95 drop 1.81 points vs FP32 (0.243 vs 0.261 on 300 "
            "COCO val2017 images, 64 calibration images; 1.66 with 128)"
        ),
    },
    ("yolonas", "pose", "axelera"): {
        "n": (
            "measured keypoint mAP50-95 drop 1.30 points vs FP32 (0.696 vs 0.709 "
            "on 300 COCO val2017 person images; 1.11 when calibrated on person "
            "images)"
        ),
        "s": (
            "measured keypoint mAP50-95 drop 2.21 points vs FP32 (0.734 vs 0.757 "
            "on 300 COCO val2017 person images; class and keypoint towers both "
            "bounded)"
        ),
    },
}

#: Sizes that do not compile, do not run or give meaningless output on the
#: format, each with its structural reason. Accuracy never lands a size here
#: (that is SIZE_ACCURACY_NOTES); the export raises for these.
BLOCKED_SIZES: dict[tuple[str, str, str], dict[str, str]] = {
    ("retinanet", "detect", "axelera"): {
        "r50v2": (
            "does not run usefully on Metis with the 1.9 SDK: its head normalizes "
            "every convolution with GroupNorm (per-image statistics), which the "
            "INT8 toolchain has no form for. Measured multi-part route (as FCOS): "
            "trunk and head convolutions as six compiled parts with GroupNorm on "
            "the host compile and run, but score 0.033 mAP50-95 against FP32's "
            "0.396 on 300 COCO val2017 images; its ResNet-50 v2 trunk does not "
            "survive INT8 (CPU-quantized cosine vs FP32 0.56-0.78 per-tensor, "
            "0.93-0.97 hybrid; cross-layer equalization does not help); use "
            "RetinaNet-r50"
            "; running part of the network on the host CPU is not supported"
        ),
    },
    ("efficientdet", "detect", "axelera"): {
        "d3": (
            "does not compile for Metis with the 1.9 SDK: lowering finds no L1 "
            "tiling even with one-row tiles, at its native 896 (2.52 MB needed, "
            "2.15 MB available) and at a 512 canvas (2.58 vs 2.14 MB); its "
            "160-channel BiFPN and heads set the need, not the canvas, and "
            "compiler tiling options (force_oc_tiling, resources_used=1.0) do "
            "not help. Each BiFPN node compiles alone, so d3 does run entirely "
            "on the Metis as 54 compiled parts (one per BiFPN node; the host only "
            "upsamples and concatenates between them and decodes the anchors), "
            "at -1.35 mAP50-95 vs FP32, but end to end it is slower than FP32 "
            "on the CPU at the same 512 input (1.09 vs 4.64 img/s at batch 1, "
            "3.50 vs 4.48 at batch 8), so it is parked for speed (branch "
            "axelera-effdet-parts); use d2"
            "; running part of the network on the host CPU is not supported"
        ),
        "d4": (
            "does not compile for Metis with the 1.9 SDK: lowering finds no L1 "
            "tiling even with one-row tiles, at its native 1024 (2.69 MB needed, "
            "0.94 MB available) and at a 512 canvas (2.10 vs 1.22 MB). Prefix "
            "cuts at 512 put the overflow in the EfficientNet-B4 backbone: its "
            "first five stages compile, the 272-channel stage (blocks.5) alone "
            "needs 3.12 MB of L1 against 2.47 MB; use d2"
            "; running part of the network on the host CPU is not supported"
        ),
    },
    ("dinodetr", "detect", "axelera"): {
        "swinl": (
            "out of scope: its backbone is a Swin-L vision transformer, so a hybrid "
            "export would leave almost nothing on the Metis (docs/axelera.md section 11)"
        ),
    },
    ("deimv2", "detect", "axelera"): {
        size: (
            "out of scope: its backbone is a DINOv3 vision transformer, so a hybrid "
            "export would leave almost nothing on the Metis (docs/axelera.md section 11)"
        )
        for size in ("s", "m", "l", "x")
    },
    ("midas", "depth", "axelera"): {
        "l": (
            "does not quantize for Metis with the 1.9 SDK: its DPT ViT-L encoder "
            "(48 LayerNormalization, 24 Softmax, 28 Erf and the attention MatMuls "
            "at 384 px) stops at the quantizer's ONNX import ('unexpected input "
            "value type'), after 6 min and an 18 GB peak; use MiDaS-s"
        ),
    },

}

#: Sizes not exportable yet because nobody has measured them on a Metis. This
#: is not a block (nothing is known to fail); the export raises until a
#: measurement moves the size to SIZE_ACCURACY_NOTES or to validated.
UNMEASURED_SIZES: dict[tuple[str, str, str], dict[str, str]] = {
    ("ddrnet", "semantic", "axelera"): {
        "l": (
            "has not been measured on a Metis yet: no Cityscapes DDRNet-39 "
            "checkpoint is published (upstream released only its ImageNet backbone)"
        ),
    },
    ("yolo9_p2", "detect", "axelera"): {
        "t": (
            "has not been measured on a Metis yet: no trained YOLO9-P2-t "
            "checkpoint is published"
        ),
    },
}

#: Formats whose INT8 export is limited to these (family, task) pairs.
INT8_EXPORTS: dict[str, frozenset[tuple[str, str]]] = {
    "onnx": frozenset({("yolo9", "detect")}),
    # Full-integer TFLite export has been checked on real weights for these.
    "tflite": frozenset({("yolox", "detect"), ("yolo9", "detect")}),
    # Axelera Metis is INT8-only; see the axelera rows above.
    "axelera": frozenset(
        {
            ("yolonas", "detect"),
            ("yolonas", "pose"),
            ("yolonas", "obb"),
            ("yolo9", "detect"),
            ("yolo9_p2", "detect"),
            ("yolo9_e2e", "detect"),
            ("resnet", "classify"),
            ("mobilenetv4", "classify"),
            ("efficientnetv2", "classify"),
            ("vgg", "classify"),
            ("alexnet", "classify"),
            ("quicksrnet", "restore"),
            ("realesrgan", "restore"),
            ("midas", "depth"),
            ("dexined", "edge"),
            ("deeplabv3", "semantic"),
            ("fcn", "semantic"),
            ("yolox", "detect"),
            ("yolo1", "detect"),
            ("yolo2", "detect"),
            ("yolo4", "detect"),
            ("yolo3", "detect"),
            ("yolo7", "detect"),
            ("ppyoloe", "detect"),
            ("picodet", "detect"),
            ("rtmdet", "detect"),
            ("fcos", "detect"),
            ("retinanet", "detect"),
            ("ssd", "detect"),
            ("efficientdet", "detect"),
            ("rtmdet", "segment"),
            ("rtdetr", "detect"),
        }
    ),
}

#: Families whose export accepts FP32 only (QNN excepted: it has no FP32 path).
FP32_ONLY_FAMILIES = frozenset({"gtr"})


def precision_support(family: str, task: str, fmt: str) -> tuple[bool, bool]:
    """Return whether export() accepts ``(half=True, int8=True)`` for a combination.

    The format's own ``supports_fp16`` / ``supports_int8`` flags still apply on
    top of this.
    """
    family = str(family or "").lower()
    task = str(task or "detect").lower()
    fmt = str(fmt or "").lower()
    if get_support(family, task, fmt).tier == "blocked":
        return False, False
    if fmt == "qnn":
        # Only advertise W8A16 for rows with quantized parity evidence.
        return True, qnn_validated_w8a16(family, task) in {"v68", "v69"}
    if family in FP32_ONLY_FAMILIES:
        return False, False
    int8_pairs = INT8_EXPORTS.get(fmt)
    return True, int8_pairs is None or (family, task) in int8_pairs


# W8A8 detector sizes with a compiled parity case. W8A16 evidence does
# not transfer to eight-bit activations.
QNN_W8A8_SIZES = {
    "yolo9": ("t", "s", "m", "c"),
    "yolo9_e2e": ("t", "s", "m", "c"),
    "picodet": ("l",),
    "ppyoloe": ("s",),
    "yolonas": ("s",),
    "rfdetr": ("n",),
}


def qnn_w8a8_sizes(family: str, task: str, target) -> tuple[str, ...]:
    """Sizes offered for this chip, shared by export and the formats list."""
    # The RB3 Gen 2 (qcs6490) failed to allocate the all-8-bit and the
    # mixed-precision RF-DETRn W8A8 contexts with QNN_COMMON_ERROR_MEM_ALLOC.
    if task != "detect" or (family == "rfdetr" and target.htp_arch == "68"):
        return ()
    return QNN_W8A8_SIZES.get(family, ())


def qnn_w8a8_size(family: str, task: str, target) -> str | None:
    """First supported size for callers using the original singular field."""
    return next(iter(qnn_w8a8_sizes(family, task, target)), None)


# Physical failures can be narrower than an emulator generation. Keep these
# separate from the simulator tier, indexed by family, task, SoC, then size.
QNN_W8A16_DEVICE_LIMITS = {
    ("rfdetr", "detect", "qcs6490"): {
        "n": (
            "RF-DETRn detection passed simulation but the RB3 Gen 2 (qcs6490) "
            "failed to load its W8A16 context with QNN_COMMON_ERROR_MEM_ALLOC "
            "at 384 and 320. Use YOLO9t on this board or a newer target for RF-DETR."
        ),
    },
}


def qnn_validated_w8a16(family: str, task: str) -> Optional[str]:
    """Return how W8A16 QNN export is validated for a combination.

    ``"v68"`` when W8A16 is validated on HTP v68 and newer, ``"v69"`` when only
    on HTP v69 and newer, ``None`` when the validated QNN row is FP16 only, and
    ``"unknown"`` when the combination has no validated QNN row.
    """
    entry = get_support(str(family or "").lower(), str(task or "detect").lower(), "qnn")
    if entry.tier != "validated":
        return "unknown"
    if entry.constraint == _QNN_FP16_CONSTRAINT:
        return None
    if entry.constraint == _QNN_W8A16_V69_FP16_CONSTRAINT:
        return "v69"
    if entry.constraint == _QNN_W8A16_FP16_CONSTRAINT:
        return "v68"
    return "unknown"


def validated_alternatives(family: str, task: str) -> tuple[str, ...]:
    """Return validated formats for a concrete family and task."""
    return tuple(
        fmt
        for fmt in EXPORT_FORMATS
        if get_support(family, task, fmt).tier == "validated"
    )


__all__ = [
    "EXPORT_FORMATS",
    "FP32_ONLY_FAMILIES",
    "INT8_EXPORTS",
    "BLOCKED_SIZES",
    "SIZE_ACCURACY_NOTES",
    "UNMEASURED_SIZES",
    "SUPPORT",
    "SupportEntry",
    "Tier",
    "get_support",
    "iter_blocked",
    "iter_entries",
    "precision_support",
    "iter_validated",
    "qnn_validated_w8a16",
    "validated_alternatives",
]


# --- V-JEPA 2 -------------------------------------------------------------
#
# Every V-JEPA 2 graph consumes a 5D video clip, so only the formats whose
# toolchains were actually exercised on a rank-5 input are claimed here.
_add(
    "validated",
    ("vjepa2",),
    ("embed",),
    ("onnx", "torchscript"),
    reason=(
        "Fixed-frame 5D clip graphs are covered by export, runtime reload, "
        "torch-vs-runtime embedding parity, unit-norm output, and a "
        "temporal-order sensitivity check that fails a graph which ignores "
        "frame order. Parity is measured by driving the runtime directly "
        "with a 5D clip."
    ),
    since="1.5",
    constraint=(
        "FP32, dynamic batch, fixed frame count / crop / tubelet geometry per "
        "graph; ONNX needs opset >= 14 for scaled_dot_product_attention. "
        "The graph must be driven with a 5D clip: LibreYOLO's exported-backend "
        "path still preprocesses to a 4D image batch and raises "
        "NotImplementedError for this family."
    ),
)
_add(
    "blocked",
    ("vjepa2",),
    ("embed", "classify"),
    ("ncnn", "tflite", "qnn"),
    reason=(
        "These toolchains are built around rank-4 image tensors; a rank-5 clip "
        "input has no supported conversion path."
    ),
)


# --- LeVJEPA ---------------------------------------------------------------
_add(
    "validated",
    ("levjepa",),
    ("embed",),
    ("torchscript",),
    reason=(
        "The 303M-parameter released checkpoint was exported and reloaded on "
        "CUDA. The graph matched native FP32 output exactly, retained unit-norm "
        "1024-D output, and changed when frame order was reversed."
    ),
    since="1.5",
    constraint=(
        "FP32, batch 1, fixed 16-frame 224x224 input. Drive the graph directly "
        "with a preprocessed 5D clip; exported-backend video preprocessing is "
        "not implemented."
    ),
)
_add(
    "blocked",
    ("levjepa",),
    ("embed",),
    ("ncnn", "tflite", "qnn"),
    reason=(
        "These toolchains are built around rank-4 image tensors; a rank-5 clip "
        "input has no supported conversion path."
    ),
)


# --- Guided and specialist restoration -----------------------------------
_add(
    "blocked",
    ("ddcolor",),
    ("restore",),
    EXPORT_FORMATS,
    reason=(
        "DDColor export needs a two-input contract that preserves the source "
        "image's original-resolution OpenCV Lab luminance plane through RGB "
        "reconstruction. Native prediction is supported; no exported runtime "
        "contract or parity gate is defined yet."
    ),
)
_add(
    "blocked",
    ("hvi_cidnet",),
    ("restore",),
    EXPORT_FORMATS,
    reason=(
        "HVI-CIDNet export has not defined metadata and runtime semantics for "
        "its gamma, saturation, and intensity controls, and no exported "
        "runtime parity gate has been recorded. Use native PyTorch inference."
    ),
)
_add(
    "blocked",
    ("lama",),
    ("restore",),
    EXPORT_FORMATS,
    reason=(
        "LibreLaMa already embeds and executes the exact upstream QDQ ONNX "
        "artifact. Re-exporting that opaque graph through PyTorch is neither "
        "meaningful nor supported."
    ),
)
_add(
    "blocked",
    ("vitmatte",),
    ("matte",),
    EXPORT_FORMATS,
    reason=(
        "ViTMatte needs a documented four-channel RGB-plus-trimap runtime "
        "input contract and guided-backend parity before export can be "
        "advertised. Use native PyTorch inference."
    ),
)


# --- Qualcomm QNN (ONNX Runtime QNN EPContext) ---------------------------
_QNN_FP16_CONSTRAINT = (
    "onnxruntime-qnn 2.8.0 / onnxruntime 1.32.0, static NHWC, batch 1, FP16 "
    "(Hexagon HTP v69 / v73 / v75 / v79 / v81 / v85)"
)
_QNN_W8A16_FP16_CONSTRAINT = (
    "onnxruntime-qnn 2.8.0 / onnxruntime 1.32.0, static NHWC, batch 1, W8A16 "
    "(HTP v68+) and FP16 (HTP v69+)"
)
_QNN_W8A16_V69_FP16_CONSTRAINT = (
    "onnxruntime-qnn 2.8.0 / onnxruntime 1.32.0, static NHWC, batch 1, W8A16 "
    "(HTP v69+) and FP16 (HTP v69+)"
)

_add(
    "validated",
    (
        "yolo9",
        "yolo9_e2e",
        "yolo9_p2",
        "ppyoloe",
        "yolox",
        "yolonas",
        "yolo4",
        "yolo7",
        "ssd",
        "centernet",
        "lwdetr",
        "retinanet",
        "fcos",
        "detr",
        "deformable_detr",
        "yolo1",
        "deim",
        "deimv2",
        "dfine",
        "tinyformer",
        "loopdvr",
        "rfdetr",
        "rtdetr",
        "rtdetrv2",
        "rtdetrv4",
        "yolo2",
        "yolo3",
        "efficientdet",
        "ec",
        "picodet",
    ),
    ("detect",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and detection parity "
        "verified for both W8A16 (QInt8 per-channel weights, QUInt16 "
        "activations, HTP v68+) and FP16 on Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("rtmdet", "gtr"),
    ("detect",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and detection parity "
        "verified on Hexagon HTP FP16 in tests/e2e/test_qnn.py. W8A16 is not "
        "offered: RTMDet matches 5/8 detections even on CPU QDQ (one CSPNeXt "
        "pointwise conv keeps 11 dB weight SQNR at 8 bits) and GTR loses "
        "parity on HTP although CPU QDQ matches 8/9."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dfine", "rfdetr", "loopdvr", "ec"),
    ("segment",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and box + instance-mask "
        "parity verified for both W8A16 (HTP v68+) and FP16 on Hexagon HTP "
        "in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "available",
    ("gtr",),
    ("segment",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation and QnnBackend reload work on Hexagon HTP "
        "FP16, but only 7/9 instances match native PyTorch on the parity "
        "image (gate 80%), so instance parity is not validated."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("yolonas",),
    ("pose",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and keypoint parity "
        "verified for both W8A16 (HTP v69+) and FP16 on Hexagon HTP in "
        "tests/e2e/test_qnn.py. On HTP v68 W8A16 YOLO-NAS reaches a 3.05 px "
        "mean keypoint error (gate 3.0 px)."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("hrnet", "dekr", "loopdvr"),
    ("pose",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and keypoint/heatmap "
        "parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "available",
    ("rfdetr",),
    ("pose",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation and QnnBackend reload work on Hexagon HTP "
        "FP16, but only 5/8 person detections match native PyTorch on the "
        "parity image, so keypoint parity is not validated."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dfine",),
    ("pose",),
    ("qnn",),
    reason=(
        "D-FINEs FP16 person boxes and keypoints pass the HTP v79 simulator "
        "test. W8A16 matched only 13/50 boxes on v68 and failed to set up "
        "a graph without inputs on v79."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dfine",),
    ("semantic",),
    ("qnn",),
    reason=(
        "D-FINEn semantic FP16 masks agree with PyTorch on at least 99% of "
        "pixels at the native 1024x2048 canvas on the HTP v79 simulator. "
        "W8A16 pixel agreement was 94.47% on v68 and 94.45% on v79 "
        "(required 95%)."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("ec", "gtr"),
    ("pose",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and keypoint "
        "parity verified on Hexagon HTP FP16 in tests/e2e/test_qnn.py. W8A16 "
        "is not offered: EC pose keeps 10/11 people on CPU QDQ but with a "
        "27.9 px keypoint error (quantization reorders the TopK query "
        "selection), and GTR pose loses parity on HTP."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "available",
    ("dinodetr",),
    ("detect",),
    ("qnn",),
    reason=(
        "Not validated on Hexagon HTP: CPU QDQ matches 4/4 detections, but on "
        "the emulator the W8A16 v68 context fails to load (QNN memory "
        "allocation error) and the FP16 and W8A16 v79 compiles of the "
        "900-query R50 model did not finish within 4 hours."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "available",
    ("ppdoclayoutv3",),
    ("detect",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation and QnnBackend reload work on Hexagon HTP "
        "FP16, but one raw output head drifts (cosine 0.85) on the parity "
        "image, so detection parity is not yet validated."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("yolonas",),
    ("obb",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and oriented-box "
        "output parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("rtdetrv2", "riodetrv2"),
    ("obb",),
    ("qnn",),
    reason=(
        "FP16 box and logit parity verified after one-to-one query assignment "
        "on the HTP v79 simulator in tests/e2e/test_qnn.py. W8A16 remains "
        "unvalidated because rotated boxes drift under quantization."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "available",
    ("gtr",),
    ("obb",),
    ("qnn",),
    reason=(
        "GTRs compiles and reloads at 1024, but FP16 box cosine is 0.979 "
        "after query alignment on the HTP v79 simulator (required 0.99). "
        "Class logits alone pass. W8A16 parity is also unvalidated."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("rfdetr",),
    ("obb",),
    ("qnn",),
    reason=(
        "RF-DETRn box, class and angle outputs match after one-to-one query "
        "assignment on the HTP simulator for FP16 (v79) and W8A16 (v68 and "
        "v79) in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    (
        "vit",
        "convnextv2",
        "efficientnetv2",
        "alexnet",
        "resnet",
        "convnext",
        "vgg",
        "deit",
        "swin",
    ),
    ("classify",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and ImageNet top-1 / "
        "probability cosine parity verified for both W8A16 (HTP v68+) and "
        "FP16 on Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("clip",),
    ("classify", "embed"),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, frozen-class top-1 + "
        "probability cosine parity, and L2-normalized image-embedding cosine "
        "parity verified for both W8A16 (HTP v68+) and FP16 on Hexagon HTP in "
        "tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dinov2", "siglip2", "pe"),
    ("classify",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and frozen-class / "
        "ImageNet top-1 + probability cosine parity verified for both W8A16 "
        "(HTP v69+) and FP16 on Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("mobilenetv4",),
    ("classify",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and top-1 / "
        "probability cosine parity verified on Hexagon HTP FP16 in "
        "tests/e2e/test_qnn.py. W8A16 is not offered: 8-bit weight error is "
        "spread over all 47 convs and already flips top-1 on CPU QDQ "
        "(probability cosine 0.94)."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dinov2", "siglip2", "pe"),
    ("embed",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and L2-normalized "
        "image-embedding cosine parity verified for both W8A16 (HTP v69+) "
        "and FP16 on Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("ppliteseg", "pidnet", "ddrnet", "fcn", "eomt"),
    ("semantic",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense semantic "
        "mask parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("deeplabv3", "segformer"),
    ("semantic",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense semantic "
        "mask parity verified for both W8A16 (HTP v69+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    (
        "dinov2",
        "lingbotvision",
        "gtr",
        "unet",
    ),
    ("semantic",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense semantic "
        "logit / mask parity verified on Hexagon HTP FP16 in "
        "tests/e2e/test_qnn.py. W8A16 is not offered: on HTP v79 UNet and GTR "
        "reach 49% and 47% pixel agreement (gate 90%), and the DINOv2 / "
        "LingBot-Vision heads stay below the 0.98 raw-logit cosine gate."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("zipdepth", "depth_anything", "midas", "depth_anything3"),
    ("depth",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense depth-map "
        "cosine parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("gtr",),
    ("depth",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense depth-map "
        "cosine parity verified on Hexagon HTP FP16 in tests/e2e/test_qnn.py. "
        "W8A16 is not offered: GTR depth cosine drops to 0.85 on HTP v79."
    ),
    since="1.9",
    constraint=_QNN_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("quicksrnet", "realesrgan", "nafnet", "swinir"),
    ("restore",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and image-restoration "
        "PSNR parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("fomo",),
    ("point",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and point-heatmap "
        "cosine parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("dexined",),
    ("edge",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense edge-map "
        "cosine parity verified for both W8A16 (HTP v69+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py. On HTP v68 W8A16 the edge-map "
        "cosine drops to 0.80."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("teed",),
    ("edge",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense edge-map "
        "cosine parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("l2cs",),
    ("gaze",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and yaw/pitch head "
        "logit cosine parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("moge2",),
    ("normal",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense unit-normal "
        "cosine parity verified for both W8A16 (HTP v68+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py."
    ),
    since="1.9",
    constraint=_QNN_W8A16_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("moge3",),
    ("normal",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and dense unit-normal "
        "cosine parity verified for both W8A16 (HTP v69+) and FP16 on "
        "Hexagon HTP in tests/e2e/test_qnn.py. The W8A16 HTP v68 compile of "
        "the large model at 420x420 did not finish within 5 hours on the "
        "emulator, so v68 is not validated."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "validated",
    ("ben2",),
    ("matte",),
    ("qnn",),
    reason=(
        "AOT EPContext compilation, QnnBackend reload, and raw matte-logit "
        "cosine parity verified for both W8A16 (HTP v69+) and FP16 on Hexagon "
        "HTP in tests/e2e/test_qnn.py at the fixed 1024x1024 canvas. On HTP "
        "v68 the W8A16 context fails to load (QNN memory allocation error)."
    ),
    since="1.9",
    constraint=_QNN_W8A16_V69_FP16_CONSTRAINT,
)
_add(
    "blocked",
    ("birefnet", "feynobg"),
    ("matte",),
    ("qnn",),
    reason=(
        "BiRefNet/FeynoBG decoders rely on DeformConv2d (ONNX DeformConv), "
        "which is not supported by Qualcomm Hexagon HTP."
    ),
)
