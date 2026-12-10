"""LibreVGG registry, architecture, preprocessing, and postprocess tests."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch
from PIL import Image

pytestmark = [pytest.mark.unit, pytest.mark.vgg]


@pytest.fixture(scope="module")
def _vgg16_model():
    from libreyolo.models.vgg.model import LibreVGG

    model = LibreVGG(size="16", nb_classes=10, device="cpu")
    model.model.eval()
    yield model
    del model
    gc.collect()


def test_registered_as_inference_only_classify_family(_vgg16_model):
    from libreyolo.models.base import BaseModel
    from libreyolo.models.vgg.model import LibreVGG

    assert any(family is LibreVGG for family in BaseModel._registry)
    model = _vgg16_model
    assert model.family == "vgg"
    assert model.task == "classify"
    assert model.input_size == 224
    assert model.crop_pct == 0.875
    assert model.interpolation == "bilinear"
    assert model.TRAIN_CONFIG is None
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="unused")


def test_canonical_filename_resolution_and_download_url():
    from libreyolo.models.vgg.model import LibreVGG

    for size in ("16", "19", "16bn", "19bn"):
        filename = f"LibreVGG{size}-cls.pt"
        assert LibreVGG.detect_size_from_filename(filename) == size
        assert LibreVGG.detect_task_from_filename(filename) == "classify"
        assert LibreVGG.get_download_url(filename) == (
            f"https://huggingface.co/LibreYOLO/LibreVGG{size}-cls/resolve/"
            f"main/{filename}"
        )
        assert LibreVGG.detect_size_from_filename(f"LibreVGG{size}.pt") is None

    # Regression: 16 is a prefix of 16bn, but the longest size must win.
    assert LibreVGG.detect_size_from_filename("LibreVGG16bn-cls.pt") == "16bn"


@pytest.mark.parametrize("size", ["16", "19", "16bn", "19bn"])
def test_detect_size_classes_and_forward(size, _vgg16_model):
    from libreyolo.models.vgg.model import LibreVGG
    from libreyolo.models.vgg.nn import VGG

    with torch.device("meta"):
        meta_model = VGG(size=size, num_classes=10).eval()
        state_dict = meta_model.state_dict()
        meta_out = meta_model(torch.empty(1, 3, 224, 224, device="meta"))
    assert meta_out.shape == (1, 10)
    assert LibreVGG.can_load(state_dict)
    assert LibreVGG.detect_size(state_dict) == size
    assert LibreVGG.detect_nb_classes(state_dict) == 10
    malformed = state_dict.copy()
    malformed["classifier.6.weight"] = torch.empty(10, 512, device="meta")
    assert LibreVGG.can_load(malformed) is False
    if size == "16":
        with torch.inference_mode():
            output = _vgg16_model.model(torch.zeros(1, 3, 64, 64))
        assert output.shape == (1, 10)


def test_rejects_alexnet_shape_signature():
    from libreyolo.models.vgg.model import LibreVGG

    alexnet_like = {
        "features.0.weight": torch.empty(64, 3, 11, 11),
        "classifier.1.weight": torch.empty(4096, 256 * 6 * 6),
        "classifier.6.weight": torch.empty(1000, 4096),
    }
    assert LibreVGG.can_load(alexnet_like) is False
    assert LibreVGG.detect_size(alexnet_like) is None


def test_preprocess_matches_official_weight_transform():
    from torchvision.models import VGG16_Weights

    from libreyolo.models.vgg.utils import build_eval_transform

    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (317, 241, 3), dtype=np.uint8))
    expected = VGG16_Weights.IMAGENET1K_V1.transforms()(image)
    actual = build_eval_transform(224)(image)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_postprocess_returns_normalized_probabilities():
    from libreyolo.postprocess.vgg import postprocess

    logits = torch.randn(1, 10)
    result = postprocess(logits)
    assert set(result) == {"probs"}
    assert result["probs"].shape == (10,)
    torch.testing.assert_close(result["probs"].sum(), torch.tensor(1.0))
    assert int(result["probs"].argmax()) == int(logits.argmax())


# --- Consolidated from test_vgg_export.py ---

import numpy as np
import pytest
import torch
import torch.nn as nn



@pytest.fixture(scope="module")
def _compact_vgg_model():
    from libreyolo import LibreVGG

    model = LibreVGG(size="16", nb_classes=10, device="cpu")
    # VGG's published 4096-wide classifier makes a random-weight artifact over
    # 500 MB. Retain the complete feature graph and upstream classifier module
    # indices while narrowing only the synthetic PR-gate head. The full trained
    # graph has a separate external-data acceptance test.
    model.model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 16),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(16, 16),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(16, 10),
    )
    model.model.eval()
    return model


@pytest.mark.onnx
def test_onnx_round_trip_matches_eager(tmp_path, _compact_vgg_model):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    model = _compact_vgg_model
    rng = np.random.default_rng(0)
    sample = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    with torch.inference_mode():
        expected = model.model(torch.from_numpy(sample)).numpy()

    output = tmp_path / "vgg16.onnx"
    exported = model.export(
        format="onnx",
        imgsz=224,
        dynamic=False,
        simplify=False,
        half=False,
        output_path=str(output),
    )
    session = ort.InferenceSession(exported, providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: sample})[0]
    assert actual.shape == expected.shape == (1, 10)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.torchscript
def test_torchscript_round_trip_matches_eager(tmp_path, _compact_vgg_model):
    model = _compact_vgg_model
    sample = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        expected = model.model(sample)

    output = tmp_path / "vgg16.torchscript"
    exported = model.export(
        format="torchscript",
        imgsz=224,
        half=False,
        output_path=str(output),
    )
    runtime = torch.jit.load(exported, map_location="cpu").eval()
    with torch.inference_mode():
        actual = runtime(sample)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_export_rejects_non_native_resolution(tmp_path, _compact_vgg_model):
    model = _compact_vgg_model
    output = tmp_path / "vgg16.torchscript"
    with pytest.raises(ValueError, match="fixed native resolution 224x224"):
        model.export(
            format="torchscript",
            imgsz=256,
            output_path=str(output),
        )
    assert not output.exists()


# --- Consolidated from test_vgg_axelera.py ---

@pytest.fixture(scope="module")
def sdk():
    from tests.unit.test_axelera_backend import _install_fake_sdk

    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _install_fake_sdk(monkeypatch)


def _model(size="19bn"):
    import torch.nn as nn

    from libreyolo import LibreVGG

    torch.manual_seed(0)
    model = LibreVGG(size=size, nb_classes=3, device="cpu")
    # The published 4096-wide classifier makes a random-weight artifact over
    # 500 MB; the feature graph stays whole and only the head is narrowed.
    model.model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 16), nn.ReLU(inplace=True), nn.Dropout(p=0.5),
        nn.Linear(16, 16), nn.ReLU(inplace=True), nn.Dropout(p=0.5), nn.Linear(16, 3),
    )
    model.model.eval()
    return model


def test_the_whole_graph_runs_on_metis(sdk, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from pathlib import Path

    import yaml

    import libreyolo.export.axelera as axelera
    from tests.unit.test_axelera_backend import _dataset

    recipes = dict(axelera.AXELERA_SIZE_RECIPES)
    recipes.pop(("vgg", "classify", "19bn"), None)
    monkeypatch.setattr(axelera, "AXELERA_SIZE_RECIPES", recipes)
    artifact = Path(_model().export(
        format="axelera", data=str(_dataset(tmp_path)), imgsz=224, output_path=str(tmp_path / "vggw_axelera_model"),
    ))
    meta = yaml.safe_load((artifact / "metadata.yaml").read_text())
    assert "parts" not in meta and "hybrid" not in meta and meta["output_names"] == ["logits"]
    assert meta["output_layout"] == "classify_logits_v1"
