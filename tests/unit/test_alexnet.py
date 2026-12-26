"""LibreAlexNet unit tests: architecture, factory, conversion, postprocess, val, and export parity."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

pytestmark = [pytest.mark.unit, pytest.mark.alexnet]


def _alexnet_signature(nc: int = 1000) -> dict[str, torch.Tensor]:
    return {
        "features.0.weight": torch.empty((64, 3, 11, 11), device="meta"),
        "classifier.1.weight": torch.empty((4096, 256 * 6 * 6), device="meta"),
        "classifier.4.weight": torch.empty((4096, 4096), device="meta"),
        "classifier.6.weight": torch.empty((nc, 4096), device="meta"),
    }


@pytest.fixture(scope="module")
def _alexnet_cpu():
    """One shared 61M-parameter AlexNet reused across CPU contract, val, and export tests."""
    from libreyolo import LibreAlexNet

    torch.manual_seed(637)
    model = LibreAlexNet(size="b", nb_classes=5, device="cpu")
    model.model.eval()
    array = np.random.default_rng(637).integers(
        0, 256, size=(257, 301, 3), dtype=np.uint8
    )
    image = Image.fromarray(array)
    tensor, *_ = model._preprocess(image)
    with torch.inference_mode():
        native_logits = model.model(tensor).cpu()
    native_result = model.predict(image)
    return model, image, tensor, native_logits, native_result


def _assert_public_classifier_parity(native_result, exported_result):
    native = native_result.probs.data.float().cpu()
    exported = exported_result.probs.data.float().cpu()
    cosine = torch.nn.functional.cosine_similarity(native[None], exported[None])
    assert float(cosine) > 0.999
    assert exported_result.probs.top1 == native_result.probs.top1


def test_architecture_signature_and_parameter_count():
    from libreyolo import LibreAlexNet
    from libreyolo.models.alexnet.nn import AlexNet

    with torch.device("meta"):
        model = AlexNet(num_classes=1000)
    state_dict = model.state_dict()

    assert LibreAlexNet.can_load(state_dict) is True
    assert LibreAlexNet.detect_size(state_dict) == "b"
    assert LibreAlexNet.detect_nb_classes(state_dict) == 1000
    assert sum(parameter.numel() for parameter in model.parameters()) == 61_100_840

    stem = model.features[0]
    assert isinstance(stem, nn.Conv2d)
    assert stem.out_channels == 64
    assert stem.kernel_size == (11, 11)
    assert stem.groups == 1
    assert not any(
        isinstance(module, nn.LocalResponseNorm) for module in model.modules()
    )


def test_forward_shape(_alexnet_cpu):
    model, *_ = _alexnet_cpu
    with torch.inference_mode():
        logits = model.model(torch.zeros(1, 3, 224, 224))
    assert logits.shape == (1, 5)


def test_registered_with_classification_contract(_alexnet_cpu):
    from libreyolo import LibreAlexNet
    from libreyolo.models.base import BaseModel

    model, *_ = _alexnet_cpu
    assert LibreAlexNet in BaseModel._registry
    assert model.family == "alexnet"
    assert model.task == "classify"
    assert model.input_size == 224
    assert model.crop_pct == 0.875
    assert model.interpolation == "bilinear"


def test_filename_requires_classification_suffix():
    from libreyolo import LibreAlexNet

    canonical = "LibreAlexNetb-cls.pt"
    assert LibreAlexNet.detect_size_from_filename(canonical) == "b"
    assert LibreAlexNet.detect_task_from_filename(canonical) == "classify"
    assert LibreAlexNet.detect_size_from_filename("LibreAlexNetb.pt") is None


def test_detects_only_the_shipped_architecture_signature():
    from libreyolo import LibreAlexNet

    state_dict = _alexnet_signature(nc=17)
    assert LibreAlexNet.can_load(state_dict) is True
    assert LibreAlexNet.detect_size(state_dict) == "b"
    assert LibreAlexNet.detect_nb_classes(state_dict) == 17

    wrong_stem = dict(state_dict)
    wrong_stem["features.0.weight"] = torch.empty((64, 3, 3, 3), device="meta")
    assert LibreAlexNet.can_load(wrong_stem) is False

    wrong_hidden = dict(state_dict)
    wrong_hidden["classifier.1.weight"] = torch.empty(
        (2048, 256 * 6 * 6), device="meta"
    )
    assert LibreAlexNet.can_load(wrong_hidden) is False


def test_classifier_family_discriminators_are_bidirectional():
    """AlexNet and the four native classifier siblings reject one another."""
    from libreyolo import (
        LibreAlexNet,
        LibreConvNeXt,
        LibreEfficientNetV2,
        LibreMobileNetV4,
        LibreResNet,
    )

    def meta(*shape):
        return torch.empty(shape, device="meta")

    sibling_signatures = [
        (
            LibreResNet,
            {
                "conv1.weight": meta(64, 3, 7, 7),
                "fc.weight": meta(1000, 512),
                **{
                    f"layer{stage}.{block}.conv1.weight": meta(1)
                    for stage in range(1, 5)
                    for block in range(2)
                },
            },
        ),
        (
            LibreConvNeXt,
            {
                "stem.0.weight": meta(96, 3, 4, 4),
                "head.fc.weight": meta(1000, 768),
                **{f"stages.2.blocks.{block}.gamma": meta(384) for block in range(9)},
            },
        ),
        (
            LibreEfficientNetV2,
            {
                "conv_stem.weight": meta(32, 3, 3, 3),
                "conv_head.weight": meta(1280, 192, 1, 1),
                "classifier.weight": meta(1000, 1280),
                "blocks.1.0.se.conv_reduce.weight": meta(8, 32, 1, 1),
            },
        ),
        (
            LibreMobileNetV4,
            {
                "conv_stem.weight": meta(32, 3, 3, 3),
                "conv_head.weight": meta(1280, 960, 1, 1),
                "classifier.weight": meta(1000, 1280),
                "blocks.0.0.conv.weight": meta(32, 32, 3, 3),
                "blocks.1.0.pw_exp.conv.weight": meta(64, 32, 1, 1),
            },
        ),
    ]

    alexnet = _alexnet_signature()
    for sibling, signature in sibling_signatures:
        assert sibling.can_load(signature) is True
        assert LibreAlexNet.can_load(signature) is False
        assert sibling.can_load(alexnet) is False


def test_training_is_explicitly_out_of_scope(_alexnet_cpu):
    model, *_ = _alexnet_cpu
    with pytest.raises(NotImplementedError, match="inference-only museum"):
        model.train(data="unused")


def test_runtime_autoconversion_wraps_classification_metadata(tmp_path: Path):
    from libreyolo.models.autoconvert import autoconvert_upstream_checkpoint
    from libreyolo.utils.serialization import validate_checkpoint_metadata

    source = tmp_path / "alexnet.pth"
    torch.save(_alexnet_signature(nc=7), source)

    output = autoconvert_upstream_checkpoint(str(source))
    assert output is not None
    output_path = Path(output)
    assert output_path.name == "alexnet-LibreAlexNetb-cls.pt"

    checkpoint = torch.load(output_path, map_location="cpu", weights_only=True)
    assert validate_checkpoint_metadata(checkpoint, strict=False) == []
    assert checkpoint["model_family"] == "alexnet"
    assert checkpoint["size"] == "b"
    assert checkpoint["task"] == "classify"
    assert checkpoint["nc"] == 7
    assert checkpoint["imgsz"] == 224


@pytest.mark.parametrize(
    "wrapped",
    [
        lambda logits: logits,
        lambda logits: [logits],
        lambda logits: (logits,),
        lambda logits: {"logits": logits},
        lambda logits: {"predictions": logits},
    ],
)
def test_postprocess_normalizes_supported_output_wrappers(wrapped):
    from libreyolo.postprocess.alexnet import postprocess

    logits = torch.tensor([[1.0, 2.0, 3.0]])
    result = postprocess(wrapped(logits))

    assert set(result) == {"probs"}
    assert result["probs"].shape == (3,)
    torch.testing.assert_close(result["probs"].sum(), torch.tensor(1.0))
    assert result["probs"].argmax().item() == 2


def test_model_wrapper_delegates_to_central_postprocess(_alexnet_cpu):
    model, *_ = _alexnet_cpu
    result = model._postprocess(
        torch.tensor([[0.5, 1.5, -2.0]]),
        conf_thres=0.25,
        iou_thres=0.7,
        original_size=(224, 224),
    )

    torch.testing.assert_close(
        result["probs"], torch.softmax(torch.tensor([0.5, 1.5, -2.0]), dim=0)
    )


def test_alexnet_val_uses_classification_pipeline(tmp_path, _alexnet_cpu):
    """The public val API returns classification metrics for an ImageFolder."""
    model, *_ = _alexnet_cpu

    for split in ("train", "val"):
        for class_name, color in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            directory = tmp_path / split / class_name
            directory.mkdir(parents=True)
            Image.new("RGB", (64, 64), color=color).save(directory / "image.png")

    metrics = model.val(
        data=str(Path(tmp_path)),
        batch=2,
        workers=0,
        device="cpu",
        verbose=False,
    )

    assert set(metrics) >= {
        "metrics/accuracy_top1",
        "metrics/accuracy_top5",
        "fitness",
    }
    assert 0.0 <= metrics["metrics/accuracy_top1"] <= 1.0
    assert metrics["metrics/accuracy_top5"] == 1.0


@pytest.mark.external_data
@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("LIBREYOLO_ALEXNET_CKPT"),
    reason="Set LIBREYOLO_ALEXNET_CKPT to LibreAlexNetb-cls.pt.",
)
def test_unified_predict_real_image_golden():
    """The converted official checkpoint returns the frozen parkour golden."""
    from libreyolo import LibreYOLO
    from tests.fixture_images import PARKOUR_FIXTURE

    model = LibreYOLO(os.environ["LIBREYOLO_ALEXNET_CKPT"], device="cpu")
    result = model.predict(PARKOUR_FIXTURE)

    assert result.boxes is None
    assert result.probs is not None
    assert result.probs.data.shape == (1000,)
    torch.testing.assert_close(result.probs.data.sum(), torch.tensor(1.0))
    assert result.probs.top1 == 795
    assert result.names[result.probs.top1] == "ski"
    assert result.probs.top5 == [795, 908, 667, 701, 442]


@pytest.mark.export_backend
@pytest.mark.onnx
@pytest.mark.supported_backend
def test_onnx_backend_predict_and_raw_logits_match_native(tmp_path, _alexnet_cpu):
    """ONNX preserves both raw logits and the public probabilities contract."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from libreyolo.backends.onnx import OnnxBackend

    model, image, tensor, native_logits, native_result = _alexnet_cpu

    path = model.export(
        format="onnx",
        output_path=str(tmp_path / "LibreAlexNetb-cls.onnx"),
        imgsz=224,
        half=False,
        dynamic=True,
        simplify=False,
        opset=17,
    )
    backend = OnnxBackend(path, device="cpu")
    exported_result = backend.predict(image)
    exported_logits = torch.from_numpy(backend._run_inference(tensor.numpy())[0])

    assert backend.model_family == "alexnet"
    assert backend.model_size == "b"
    assert backend.task == "classify"
    assert backend.imgsz == 224
    torch.testing.assert_close(exported_logits, native_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        exported_result.probs.data,
        native_result.probs.data,
        rtol=1e-4,
        atol=1e-5,
    )
    assert exported_result.probs.top1 == native_result.probs.top1


@pytest.mark.export_backend
@pytest.mark.torchscript
@pytest.mark.supported_backend
def test_torchscript_public_predict_matches_native(tmp_path, _alexnet_cpu):
    from libreyolo import LibreYOLO

    model, image, _, _, native_result = _alexnet_cpu

    path = model.export(
        format="torchscript",
        output_path=str(tmp_path / "LibreAlexNetb-cls.torchscript"),
        imgsz=224,
        half=False,
    )
    exported_result = LibreYOLO(path, device="cpu").predict(image)

    torch.testing.assert_close(
        exported_result.probs.data,
        native_result.probs.data,
        rtol=1e-5,
        atol=1e-6,
    )
    assert exported_result.probs.top1 == native_result.probs.top1


@pytest.mark.export_backend
@pytest.mark.openvino
@pytest.mark.supported_backend
def test_openvino_public_predict_matches_native(tmp_path, _alexnet_cpu):
    pytest.importorskip("openvino")
    from libreyolo import LibreYOLO

    model, image, _, _, native_result = _alexnet_cpu

    path = model.export(
        format="openvino",
        output_path=str(tmp_path / "LibreAlexNetb-cls_openvino"),
        imgsz=224,
        half=False,
        dynamic=False,
        simplify=False,
        opset=17,
    )
    exported_result = LibreYOLO(path, device="cpu").predict(image)

    _assert_public_classifier_parity(native_result, exported_result)


@pytest.mark.export_backend
@pytest.mark.tensorrt
@pytest.mark.trt
@pytest.mark.supported_backend
def test_tensorrt_fp32_public_predict_matches_native(tmp_path):
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT runtime parity requires CUDA")
    from libreyolo import LibreAlexNet, LibreYOLO

    torch.manual_seed(637)
    model = LibreAlexNet(size="b", nb_classes=7, device="cuda")
    model.model.eval()
    image = Image.fromarray(
        np.random.default_rng(637).integers(0, 256, size=(257, 301, 3), dtype=np.uint8)
    )
    native_result = model.predict(image)

    path = model.export(
        format="tensorrt",
        output_path=str(tmp_path / "LibreAlexNetb-cls.engine"),
        imgsz=224,
        half=False,
        int8=False,
        dynamic=False,
        simplify=False,
        opset=17,
    )
    exported_result = LibreYOLO(path, device="cuda").predict(image)

    _assert_public_classifier_parity(native_result, exported_result)


@pytest.mark.export_backend
@pytest.mark.external_data
@pytest.mark.slow
@pytest.mark.supported_backend
@pytest.mark.skipif(
    not os.environ.get("LIBREYOLO_ALEXNET_CKPT"),
    reason="Set LIBREYOLO_ALEXNET_CKPT to LibreAlexNetb-cls.pt.",
)
@pytest.mark.parametrize(
    "format",
    [
        pytest.param("onnx", marks=pytest.mark.onnx),
        pytest.param("torchscript", marks=pytest.mark.torchscript),
        pytest.param("openvino", marks=pytest.mark.openvino),
        pytest.param("tensorrt", marks=[pytest.mark.tensorrt, pytest.mark.trt]),
    ],
)
def test_official_checkpoint_export_preserves_ordered_top5(tmp_path, format):
    """Reproduce the trained-checkpoint acceptance gate for every claimed runtime."""
    if format == "openvino":
        pytest.importorskip("openvino")
    elif format == "tensorrt":
        pytest.importorskip("tensorrt")
        if not torch.cuda.is_available():
            pytest.skip("TensorRT runtime parity requires CUDA")

    from libreyolo import LibreYOLO, SAMPLE_IMAGE

    device = "cuda" if format == "tensorrt" else "cpu"
    model = LibreYOLO(os.environ["LIBREYOLO_ALEXNET_CKPT"], device=device)
    native_result = model.predict(SAMPLE_IMAGE)
    output = {
        "onnx": tmp_path / "LibreAlexNetb-cls.onnx",
        "torchscript": tmp_path / "LibreAlexNetb-cls.torchscript",
        "openvino": tmp_path / "LibreAlexNetb-cls_openvino",
        "tensorrt": tmp_path / "LibreAlexNetb-cls.engine",
    }[format]
    export_kwargs = {
        "format": format,
        "output_path": str(output),
        "imgsz": 224,
        "half": False,
    }
    if format in {"onnx", "openvino", "tensorrt"}:
        export_kwargs.update(dynamic=False, simplify=False, opset=17)
    if format == "tensorrt":
        export_kwargs["int8"] = False

    path = model.export(**export_kwargs)
    exported_result = LibreYOLO(path, device=device).predict(SAMPLE_IMAGE)

    _assert_public_classifier_parity(native_result, exported_result)
    assert exported_result.probs.top5 == native_result.probs.top5
