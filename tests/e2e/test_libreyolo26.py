"""Exported LibreYOLO26 models find the same as PyTorch, in all five tasks."""

from pathlib import Path

import pytest
import torch

from libreyolo import LibreYOLO
from libreyolo.utils.image_size import imgsz_to_hw
from tests.fixture_images import PARKOUR_FIXTURE

from .conftest import (
    require_test_weights,
    requires_ncnn,
    requires_openvino,
    requires_tensorrt,
)

pytestmark = [pytest.mark.e2e, pytest.mark.export_backend, pytest.mark.libreyolo26]

SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose", "obb": "-obb", "classify": "-cls"}
IMAGES = (PARKOUR_FIXTURE, Path(__file__).parents[1] / "fixtures" / "dog.jpg")
MARKS = {
    "onnx": [pytest.mark.supported_backend, pytest.mark.onnx],
    "torchscript": [pytest.mark.extended_backend, pytest.mark.torchscript],
    "openvino": [pytest.mark.extended_backend, pytest.mark.openvino, requires_openvino],
    "ncnn": [pytest.mark.extended_backend, pytest.mark.ncnn, requires_ncnn],
    "tensorrt": [pytest.mark.extended_backend, pytest.mark.tensorrt, pytest.mark.trt, requires_tensorrt],
}
CASES = [
    pytest.param(format, task, marks=marks, id=f"{format}-{task}")
    for format, marks in MARKS.items()
    for task in SUFFIX
    if format != "ncnn" or task in ("detect", "classify")
]


@pytest.mark.parametrize("format,task", CASES)
def test_same_results_as_pytorch(format, task, tmp_path):
    fp16 = format == "tensorrt"
    device = "cuda" if fp16 else "cpu"
    weights = require_test_weights(f"LibreYOLO26n{SUFFIX[task]}.pt", expected_family="libreyolo26")
    model = LibreYOLO(weights, device=device)
    path = model.export(format=format, half=fp16, output_path=str(tmp_path / f"model.{format}"))
    exported = LibreYOLO(path, device=device)

    # Give PyTorch the fixed export canvas instead of its automatic rectangle.
    size = None if task == "classify" else imgsz_to_hw(exported.input_size)
    for image in IMAGES:
        a = model(str(image), imgsz=size, conf=0.3).cpu()
        b = exported(str(image), conf=0.3).cpu()
        if task == "classify":
            assert a.probs.top1 == b.probs.top1
            torch.testing.assert_close(a.probs.data, b.probs.data, atol=0.02, rtol=0)
            continue
        assert len(a) == len(b)
        for i, box in enumerate(a.boxes.xyxy):
            moved = (b.boxes.xyxy - box).abs().amax(dim=1)
            moved[b.boxes.cls != a.boxes.cls[i]] = torch.inf
            j = int(moved.argmin())
            assert moved[j] < (5 if fp16 else 0.5)
            assert b.boxes.conf[j] == pytest.approx(float(a.boxes.conf[i]), abs=0.03)
            if task == "segment":
                p, q = (r.masks.data[k] > 0 for r, k in ((a, i), (b, j)))
                assert (p & q).sum() > 0.95 * (p | q).sum()
            if task == "pose":
                p, q = (r.keypoints.data[k] for r, k in ((a, i), (b, j)))
                seen = p[:, 2] > 0.5
                assert (p - q)[seen, :2].abs().max() < (10 if fp16 else 0.5)
            if task == "obb":
                assert (a.obb.xyxyxyxy[i] - b.obb.xyxyxyxy[j]).abs().max() < (5 if fp16 else 0.5)
