"""Core ML conversion works on Linux. Only macOS can run the package."""

import json
import sys

import numpy as np
import pytest
import torch

from libreyolo import SAMPLE_IMAGE, LibreYOLO
from libreyolo.models.libreyolo26.nn import ExportWrapper
from libreyolo.preprocess.libreyolo26 import preprocess_image

from .conftest import require_test_weights

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.libreyolo26,
    pytest.mark.export_backend,
    pytest.mark.extended_backend,
    pytest.mark.coreml,
]


@pytest.mark.parametrize("size", ["n", "s"])
def test_coreml_detector(tmp_path, size):
    ct = pytest.importorskip("coremltools")
    weights = require_test_weights(f"LibreYOLO26{size}.pt", expected_family="libreyolo26")
    model = LibreYOLO(weights, device="cpu")
    side = model._get_input_size()
    path = model.export(format="coreml", output_path=str(tmp_path / "model.mlpackage"))
    package = ct.models.MLModel(path, skip_model_load=True)
    spec = package.get_spec()
    image = spec.description.input[0].type.imageType
    assert (image.width, image.height) == (side, side)
    assert package.user_defined_metadata["task"] == "detect"
    assert json.loads(package.user_defined_metadata["supported_tasks"]) == ["detect"]
    cells = sum((side // stride) ** 2 for stride in (8, 16, 32))
    assert [(o.name, list(o.type.multiArrayType.shape)) for o in spec.description.output] == [
        ("boxes", [1, cells, 4]),
        ("scores", [1, cells, 80]),
    ]

    rgb, *_ = preprocess_image(SAMPLE_IMAGE, input_size=side)
    with torch.no_grad():
        wrapper = ExportWrapper(model.model, (side, side)).eval()
        boxes, scores = wrapper(rgb)
        traced = torch.jit.trace(wrapper, torch.zeros_like(rgb))
        torch.testing.assert_close(traced(rgb), (boxes, scores))

    if sys.platform == "darwin":
        from PIL import Image

        pixels = np.rint(rgb[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        runtime = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
        outputs = runtime.predict({"image": Image.fromarray(pixels)})
        np.testing.assert_allclose(outputs["boxes"], boxes.numpy(), atol=0.5, rtol=0)
        np.testing.assert_allclose(outputs["scores"], scores.numpy(), atol=0.001, rtol=0)
