"""Raw-output parity for YOLO-NAS edge exports."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.unit

_TASKS = (("detect", "s"), ("pose", "n"))
_CASES = (
    tuple(
        (task, size, format, None)
        for format in ("onnx", "torchscript", "openvino", "ncnn")
        for task, size in _TASKS
    )
    + (("detect", "s", "tflite", None),)
    # With 4 classes boxes and scores share a shape, so only the output order
    # tells them apart (#1141).
    + tuple((task, size, "ncnn", 4) for task, size in _TASKS)
)


def _build_case(task, size, tensor, rebuild_nc=None):
    from libreyolo import LibreYOLONAS

    torch.manual_seed(0)
    model = LibreYOLONAS(
        None,
        size=size,
        nb_classes=3,
        task=task,
        device="cpu",
    )
    if rebuild_nc is not None:
        model._rebuild_for_new_classes(rebuild_nc)
    model.model.eval()
    traced = torch.jit.trace(model.model, tensor)
    with torch.no_grad():
        native = traced(tensor)
    if isinstance(native, torch.Tensor):
        native = (native,)
    native_np = tuple(t.detach().cpu().numpy() for t in native)
    return model, tensor, native_np


@pytest.fixture(scope="module")
def _yolonas_cache():
    tensor = torch.rand(1, 3, 64, 64)
    return {
        (task, size, None): _build_case(task, size, tensor) for task, size in _TASKS
    }


@pytest.mark.parametrize(("task", "size", "format", "rebuild_nc"), _CASES)
def test_yolonas_raw_parity(tmp_path, _yolonas_cache, task, size, format, rebuild_nc):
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

    key = (task, size, rebuild_nc)
    if key not in _yolonas_cache:
        # Built only here, after the skips: just the NCNN cases need them.
        tensor = _yolonas_cache[(task, size, None)][1]
        _yolonas_cache[key] = _build_case(task, size, tensor, rebuild_nc)
    model, tensor, native_np = _yolonas_cache[key]
    if rebuild_nc is not None:
        assert [out.shape[-1] for out in native_np[:2]] == [4, rebuild_nc]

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
