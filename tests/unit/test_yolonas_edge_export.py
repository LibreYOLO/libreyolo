"""Raw-output parity for YOLO-NAS edge exports."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.unit

_TASKS = (("detect", "s"), ("pose", "n"))
_CASES = tuple(
    (task, size, format)
    for format in ("onnx", "torchscript", "openvino", "ncnn")
    for task, size in _TASKS
) + (("detect", "s", "tflite"),)


@pytest.fixture(scope="module")
def _yolonas_cache():
    from libreyolo import LibreYOLONAS

    cache = {}
    tensor = torch.rand(1, 3, 64, 64)
    for task, size in _TASKS:
        torch.manual_seed(0)
        model = LibreYOLONAS(
            None,
            size=size,
            nb_classes=3,
            task=task,
            device="cpu",
        )
        model.model.eval()
        traced = torch.jit.trace(model.model, tensor)
        with torch.no_grad():
            native = traced(tensor)
        if isinstance(native, torch.Tensor):
            native = (native,)
        native_np = tuple(t.detach().cpu().numpy() for t in native)
        cache[(task, size)] = (model, tensor, native_np)
    return cache


@pytest.mark.parametrize(("task", "size", "format"), _CASES)
def test_yolonas_raw_parity(tmp_path, _yolonas_cache, task, size, format):
    if format == "onnx":
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
    if format == "openvino":
        pytest.importorskip("openvino")
    if format == "tflite":
        pytest.importorskip("onnx2tf")
        pytest.importorskip("ai_edge_litert")
    if format == "ncnn" and (
        importlib.util.find_spec("pnnx") is None
        or importlib.util.find_spec("ncnn") is None
    ):
        pytest.skip("PNNX and NCNN are required")

    from libreyolo import LibreYOLO

    model, tensor, native_np = _yolonas_cache[(task, size)]

    artifact = model.export(
        format=format,
        imgsz=64,
        dynamic=False,
        simplify=False,
        output_path=str(tmp_path / f"yolonas-{task}.{format}"),
    )
    backend = LibreYOLO(artifact, device="cpu")
    actual = backend._run_inference(tensor.numpy())

    assert len(actual) == len(native_np)
    for actual_output, native_output in zip(actual, native_np):
        np.testing.assert_allclose(
            actual_output,
            native_output,
            rtol=1e-3,
            atol=1e-3,
        )
    if format in {"openvino", "tflite"}:
        image = np.random.default_rng(45).integers(
            0, 256, size=(48, 64, 3), dtype=np.uint8
        )
        result = backend.predict(image, conf=0.99)
        assert result.boxes is not None
        assert result.orig_shape == (48, 64)
