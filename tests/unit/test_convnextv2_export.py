"""ConvNeXt V2 export metadata and runtime parity with local random tensors."""

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo import LibreConvNeXtV2, LibreYOLO

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def _convnextv2_model():
    torch.manual_seed(19)
    model = LibreConvNeXtV2(nb_classes=7, device="cpu")
    with torch.no_grad():
        for name, parameter in model.model.named_parameters():
            if name.endswith(("grn.gamma", "grn.beta")):
                parameter.normal_(std=0.1)
    model.model.eval()
    return model


@pytest.mark.parametrize("fmt", ["onnx", "torchscript", "openvino"])
def test_export_roundtrip(tmp_path, fmt, _convnextv2_model):
    if fmt == "onnx":
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
    if fmt == "openvino":
        pytest.importorskip("onnx")
        pytest.importorskip("openvino")
    model = _convnextv2_model
    imgsz = 64
    suffix = "_openvino" if fmt == "openvino" else f".{fmt}"
    path = model.export(
        format=fmt,
        output_path=str(tmp_path / f"model{suffix}"),
        imgsz=imgsz,
        dynamic=False,
        simplify=False,
    )
    backend = LibreYOLO(str(path), device="cpu")
    assert backend.task == "classify"
    assert backend.names == model.names
    image = Image.fromarray(
        np.random.default_rng(4).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    )
    tensor = model._preprocess(image, input_size=imgsz)[0]
    with torch.inference_mode():
        native_logits = model.model(tensor).numpy()
        if fmt == "onnx":
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            exported_logits = session.run(
                None, {session.get_inputs()[0].name: tensor.numpy()}
            )[0]
        elif fmt == "openvino":
            exported_logits = np.asarray(backend._run_inference(tensor.numpy())[0])
        else:
            exported_logits = torch.jit.load(str(path), map_location="cpu")(
                tensor
            ).numpy()
    np.testing.assert_allclose(exported_logits, native_logits, rtol=1e-4, atol=1e-5)
    expected = model.predict(image, imgsz=imgsz)[0].probs
    actual = backend.predict(image)[0].probs
    np.testing.assert_allclose(
        np.asarray(actual.data), np.asarray(expected.data), rtol=1e-4, atol=1e-6
    )
    assert actual.top1 == expected.top1
