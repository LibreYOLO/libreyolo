"""Classifier parity across CPU-runnable edge export formats."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch


pytestmark = pytest.mark.unit


_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _cached_classifier(class_name: str, size: str):
    key = (class_name, size)
    if key not in _MODEL_CACHE:
        import libreyolo

        torch.manual_seed(0)
        model = getattr(libreyolo, class_name)(size=size, nb_classes=5, device="cpu")
        model.model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


@pytest.mark.parametrize(
    ("class_name", "size"),
    [
        ("LibreMobileNetV4", "s"),
        ("LibreConvNeXt", "t"),
        ("LibreEfficientNetV2", "b0"),
        ("LibreResNet", "18"),
    ],
)
@pytest.mark.parametrize(
    "format",
    [
        pytest.param("onnx", marks=pytest.mark.onnx),
        "torchscript",
        "openvino",
        "ncnn",
        "tflite",
    ],
)
def test_classifier_edge_export_parity(tmp_path, class_name, size, format):
    if format == "onnx":
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
    if format == "openvino":
        pytest.importorskip("openvino")
    if format == "ncnn" and (
        importlib.util.find_spec("pnnx") is None
        or importlib.util.find_spec("ncnn") is None
    ):
        pytest.skip("PNNX and NCNN are required")
    if format == "tflite" and (
        importlib.util.find_spec("onnx2tf") is None
        or importlib.util.find_spec("ai_edge_litert") is None
    ):
        pytest.skip("onnx2tf and ai-edge-litert are required")

    import libreyolo

    model = _cached_classifier(class_name, size)
    imgsz = 64
    image = np.random.default_rng(23).integers(
        0, 256, size=(imgsz + 16, imgsz + 40, 3), dtype=np.uint8
    )
    native = model.predict(image, imgsz=imgsz).probs.data

    output = (
        tmp_path
        / {
            "onnx": "model.onnx",
            "torchscript": "model.torchscript",
            "openvino": "model_openvino",
            "ncnn": "model_ncnn",
            "tflite": "model.tflite",
        }[format]
    )
    artifact = model.export(
        format=format,
        output_path=str(output),
        imgsz=imgsz,
        dynamic=False,
        simplify=False,
    )
    if format == "onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(artifact, providers=["CPUExecutionProvider"])
        assert len(sess.get_outputs()) == 1
        x = np.random.default_rng(0).standard_normal((1, 3, imgsz, imgsz), dtype=np.float32)
        with torch.no_grad():
            eager_logits = model.model(torch.from_numpy(x)).numpy()
        ort_logits = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        assert ort_logits.shape == (1, 5)
        np.testing.assert_allclose(ort_logits, eager_logits, rtol=1e-4, atol=1e-4)

    exported = libreyolo.LibreYOLO(artifact, device="cpu").predict(image).probs.data

    cosine = torch.nn.functional.cosine_similarity(native[None], exported[None])
    assert float(cosine) > 0.999
    assert int(native.argmax()) == int(exported.argmax())
