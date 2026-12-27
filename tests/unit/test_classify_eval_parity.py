"""Classification predict, val, calibration and exports share one eval pipeline (#886).

A classifier must be scored on the preprocessing it is deployed with. Each
family's eval pipeline is read from ``_get_eval_transform``; these tests pin,
for every registered classification family, that ``predict()``, ``val()``,
INT8 calibration and exported backends produce the same tensor.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import libreyolo
from libreyolo.validation.classify_validator import ClassifyValidator

pytestmark = pytest.mark.unit

# family -> (class name, size, build). "real" builds the family (cheap on CPU,
# so the test sees what __init__ sets); "bare" skips the large towers, whose
# eval settings are class attributes.
FAMILIES = {
    "alexnet": ("LibreAlexNet", "b", "real"),
    "vgg": ("LibreVGG", "16", "real"),
    "resnet": ("LibreResNet", "18", "real"),
    "efficientnetv2": ("LibreEfficientNetV2", "b1", "real"),
    "convnext": ("LibreConvNeXt", "t", "real"),
    "convnextv2": ("LibreConvNeXtV2", "atto", "real"),
    "mobilenetv4": ("LibreMobileNetV4", "m", "real"),
    "libreyolo26": ("LibreYOLO26", "n", "real"),
    "deit": ("LibreDeiT", "t", "real"),
    "swin": ("LibreSwin", "t", "real"),
    "vit": ("LibreViT", "ti", "real"),
    "clip": ("LibreCLIP", "b32", "bare"),
    "siglip2": ("LibreSigLIP2", "b16", "bare"),
    "pe": ("LibrePE", "b16", "bare"),
    "dinov2": ("LibreDINOv2", "s", "bare"),
    "vjepa2": ("LibreVJEPA2", "l256", "bare"),
}

# Odd, non-square size so resize, crop and squash all matter.
_IMAGE = Image.fromarray(
    np.random.default_rng(886).integers(0, 256, (293, 411, 3), dtype=np.uint8)
)
_MODELS: dict = {}


def _cls(family):
    from libreyolo.models import try_ensure_rfdetr

    try_ensure_rfdetr()  # DINOv2 registers lazily with RF-DETR
    name = FAMILIES[family][0]
    cls = getattr(libreyolo, name, None)
    if cls is None:
        from libreyolo.models.base.model import BaseModel

        cls = next(c for c in BaseModel._registry if c.__name__ == name)
    return cls


def _model(family):
    if family not in _MODELS:
        name, size, build = FAMILIES[family]
        cls = _cls(family)
        if build == "real":
            model = cls(size=size, nb_classes=3, device="cpu", task="classify")
        else:
            model = cls.__new__(cls)
            model.size = size
            model.input_size = cls.INPUT_SIZES[size]
            model.task = "classify"
            model.device = torch.device("cpu")
        _MODELS[family] = model
    return _MODELS[family]


def _validator(model, validator_cls=None, crop_pct=None):
    validator_cls = validator_cls or getattr(model, "validator_class", None) or ClassifyValidator
    if isinstance(validator_cls, type) and not issubclass(validator_cls, ClassifyValidator):
        validator_cls = ClassifyValidator
    v = validator_cls.__new__(validator_cls)
    v.model = model
    v.config = SimpleNamespace(imgsz=model.input_size, crop_pct=crop_pct)
    return v


def _val_tensor(model, **kwargs):
    return _validator(model, **kwargs)._dataset_transform()["transform"](_IMAGE)


def test_every_registered_classifier_is_pinned():
    """A new classification family must be added here, so it is checked too."""
    from libreyolo.models import try_ensure_rfdetr
    from libreyolo.models.base.model import BaseModel

    try_ensure_rfdetr()
    registered = {
        c.FAMILY
        for c in BaseModel._registry
        if "classify" in getattr(c, "SUPPORTED_TASKS", ())
    }
    assert registered == set(FAMILIES)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_val_uses_the_predict_transform(family):
    model = _model(family)
    predicted = model._preprocess(_IMAGE)[0]
    assert predicted.shape[0] == 1
    assert torch.equal(_val_tensor(model), predicted[0].cpu())


@pytest.mark.parametrize("family", sorted(set(FAMILIES) - {"vjepa2"}))
def test_calibration_uses_the_eval_transform(family):
    """INT8 calibration unpacks ``(chw, ratio)`` and must see predict's pixels."""
    model = _model(family)
    array, ratio = model._get_preprocess_numpy()(np.asarray(_IMAGE), model.input_size)
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    assert ratio == 1.0
    np.testing.assert_array_equal(array, model._preprocess(_IMAGE)[0][0].numpy())


@pytest.mark.parametrize("family", sorted(set(FAMILIES) - {"vjepa2"}))
def test_calibration_accepts_the_exporter_hw_tuple(family):
    """The exporter resolves imgsz to ``(h, w)`` before building calibration."""
    model = _model(family)
    size = int(model.input_size)
    array, ratio = model._get_preprocess_numpy()(np.asarray(_IMAGE), (size, size))
    assert ratio == 1.0
    np.testing.assert_array_equal(array, model._preprocess(_IMAGE)[0][0].numpy())


def _calibration_yaml(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for i in range(3):
        _IMAGE.save(images / f"{i}.jpg")
    (tmp_path / "data.yaml").write_text(
        f"path: {tmp_path}\ntrain: images\nval: images\nnames:\n  0: a\n"
    )
    return str(tmp_path / "data.yaml")


def test_calibration_loader_gets_batches(tmp_path):
    """The loader dropped every image when the family returned a bare tensor."""
    from libreyolo.export.calibration import get_calibration_dataloader

    model = _model("resnet")
    loader = get_calibration_dataloader(
        data=_calibration_yaml(tmp_path),
        imgsz=224,
        batch=3,
        fraction=1.0,
        preprocess_fn=model._get_preprocess_numpy(),
    )
    batches = list(loader)
    assert [b.shape for b in batches] == [(3, 3, 224, 224)]


def test_exporter_calibration_gets_batches_for_a_classifier(tmp_path):
    """INT8 export hands the loader ``(h, w)``; no image may be skipped."""
    from libreyolo.export.exporter import BaseExporter

    exporter = SimpleNamespace(model=_model("resnet"))
    loader = BaseExporter._load_calibration(
        exporter, _calibration_yaml(tmp_path), (224, 224), 3, 1.0
    )
    batches = list(loader)
    assert [b.shape for b in batches] == [(3, 3, 224, 224)]


class TestOverrides:
    def test_crop_pct_override_reaches_val(self):
        model = _model("resnet")
        default = _val_tensor(model)
        override = _val_tensor(model, crop_pct=0.5)
        assert not torch.equal(default, override)
        assert torch.equal(override, model._get_eval_transform(crop_pct=0.5)(_IMAGE))

    @pytest.mark.parametrize("family", ["siglip2", "pe"])
    def test_crop_override_leaves_square_resize(self, family):
        from torchvision import transforms

        model = _model(family)
        square = model._get_eval_transform().transforms
        cropped = model._get_eval_transform(crop_pct=0.9).transforms
        assert not any(isinstance(op, transforms.CenterCrop) for op in square)
        assert isinstance(cropped[1], transforms.CenterCrop)

    def test_rectangular_imgsz_is_rejected_not_squared(self):
        model = _model("resnet")
        with pytest.raises(NotImplementedError, match="square imgsz"):
            model._get_eval_transform((224, 320))
        assert model._get_eval_transform((224, 224)) is not None

    def test_vjepa2_rejects_what_it_cannot_honor(self):
        model = _model("vjepa2")
        with pytest.raises(ValueError, match="fixed crop"):
            model._get_eval_transform(320)
        with pytest.raises(ValueError, match="crop_pct"):
            model._get_eval_transform(crop_pct=0.9)


class TestFormerMismatches:
    """Pipelines #886 found scored on different preprocessing than predict."""

    def test_pe_validates_with_its_square_resize_and_normalization(self):
        from torchvision import transforms

        ops = _model("pe")._get_eval_transform().transforms
        assert not any(isinstance(op, transforms.CenterCrop) for op in ops)
        assert tuple(ops[-1].mean) == (0.5, 0.5, 0.5)

    def test_vjepa2_validates_with_its_frame_preprocessing(self):
        from libreyolo.models.vjepa2.preprocess import preprocess_frames

        expected = preprocess_frames([np.asarray(_IMAGE)], 256)[0, 0]
        assert torch.equal(_val_tensor(_model("vjepa2")), expected)

    def test_dinov2_semantic_calibration_is_unchanged(self):
        model = _cls("dinov2").__new__(_cls("dinov2"))
        model.task = "semantic"
        array, ratio = model._get_preprocess_numpy()(np.asarray(_IMAGE), 64)
        assert array.shape == (3, 64, 64) and ratio == 1.0
        assert 0.0 <= float(array.min()) and float(array.max()) <= 1.0


# ---------------------------------------------------------------------------
# Exported backends
# ---------------------------------------------------------------------------


class TestExportMetadata:
    def test_non_imagenet_families_record_their_pipeline(self):
        from libreyolo.export.exporter import _classify_eval_metadata

        meta = _classify_eval_metadata(_model("siglip2"))
        assert meta["crop_pct"] == 1.0
        assert meta["interpolation"] == "bilinear"
        assert json.loads(meta["norm_mean"]) == [0.5, 0.5, 0.5]
        assert meta["resize_mode"] == "stretch"

    def test_imagenet_families_keep_their_existing_keys(self):
        from libreyolo.export.exporter import _classify_eval_metadata

        assert set(_classify_eval_metadata(_model("resnet"))) == {"crop_pct", "interpolation"}

    def test_metadata_parses_from_strings_and_native_values(self):
        from libreyolo.backends.base import classify_eval_kwargs

        as_strings = classify_eval_kwargs(
            {"crop_pct": "0.9", "norm_mean": "[0.5, 0.5, 0.5]", "resize_mode": "stretch"}
        )
        native = classify_eval_kwargs({"crop_pct": 0.9, "norm_mean": [0.5, 0.5, 0.5]})
        assert as_strings["crop_pct"] == native["crop_pct"] == 0.9
        assert as_strings["norm_mean"] == native["norm_mean"] == (0.5, 0.5, 0.5)
        assert classify_eval_kwargs({}) == {
            "crop_pct": None,
            "interpolation": None,
            "norm_mean": None,
            "norm_std": None,
            "resize_mode": None,
        }


def _backend(family, **metadata_kwargs):
    from libreyolo.backends.base import BaseBackend, classify_eval_kwargs

    class _Backend(BaseBackend):
        def _run_inference(self, blob):  # pragma: no cover - never called
            raise NotImplementedError

    model = _model(family)
    return _Backend(
        model_path="x.onnx",
        nb_classes=3,
        device="cpu",
        imgsz=model.input_size,
        model_family=family,
        names={0: "a", 1: "b", 2: "c"},
        task="classify",
        supported_tasks=("classify",),
        default_task="classify",
        **classify_eval_kwargs(metadata_kwargs),
    )


@pytest.mark.parametrize("family", ["clip", "siglip2", "pe", "vit"])
def test_exports_without_the_new_keys_keep_their_family_pipeline(family):
    """Artifacts written before norm metadata existed still preprocess natively."""
    model = _model(family)
    legacy = {"crop_pct": model.crop_pct, "interpolation": model.interpolation} if family == "vit" else {}
    backend = _backend(family, **legacy)
    native = model._preprocess(_IMAGE)[0][0]
    assert torch.equal(backend._preprocess_classify(_IMAGE, model.input_size, "auto")[0][0], native)
    assert torch.equal(_val_tensor(backend), native)


@pytest.mark.parametrize("family", ["vit", "resnet"])
def test_onnx_export_predict_and_val_match_native(family, tmp_path):
    """Round trip through a real export: backend predict and val == native."""
    pytest.importorskip("onnxruntime")
    model = _model(family)
    path = model.export(format="onnx", simplify=False, output_path=str(tmp_path / f"{family}.onnx"))
    backend = libreyolo.LibreYOLO(path, device="cpu")
    native = model._preprocess(_IMAGE)[0][0]
    predicted = backend._preprocess_classify(_IMAGE, model.input_size, "auto")[0][0]
    assert torch.equal(predicted, native)
    assert torch.equal(_val_tensor(backend), native)


def test_runtime_metadata_filter_keeps_the_eval_pipeline():
    """TorchScript/TensorRT/OpenVINO/Paddle/NCNN/Triton read through this filter.

    Values differ from the legacy family table, so a dropped key cannot be
    masked by the fallback.
    """
    from libreyolo.backends.base import _read_runtime_metadata, classify_eval_kwargs

    exported = {
        "crop_pct": "0.8",
        "interpolation": "bicubic",
        "norm_mean": "[0.1, 0.2, 0.3]",
        "norm_std": "[0.4, 0.5, 0.6]",
        "resize_mode": "stretch",
    }
    kwargs = classify_eval_kwargs(_read_runtime_metadata(exported))
    assert kwargs == {
        "crop_pct": 0.8,
        "interpolation": "bicubic",
        "norm_mean": (0.1, 0.2, 0.3),
        "norm_std": (0.4, 0.5, 0.6),
        "resize_mode": "stretch",
    }
    backend = _backend("vit", **exported)
    assert backend.norm_mean == (0.1, 0.2, 0.3)
    assert backend.resize_mode == "stretch"


# ---------------------------------------------------------------------------
# The model's resize filter (#936)
# ---------------------------------------------------------------------------

_OTHER_FILTER = {"bicubic": "bilinear", "bilinear": "bicubic"}


@pytest.fixture
def switched_filter():
    """Set a cached model's ``interpolation`` (default: the other filter), then restore it."""
    changed = []

    def switch(family, interpolation=None):
        model = _model(family)
        changed.append((model, vars(model).get("interpolation")))
        model.interpolation = interpolation or _OTHER_FILTER[model.interpolation]
        return model

    yield switch
    for model, original in changed:
        if original is None:
            del model.interpolation  # back to the class attribute
        else:
            model.interpolation = original


# DINOv2 and V-JEPA 2 declare no resize filter of their own.
@pytest.mark.parametrize("interpolation", [None, "bilinear_no_antialias"])
@pytest.mark.parametrize("family", sorted(set(FAMILIES) - {"dinov2", "vjepa2"}))
def test_interpolation_reaches_every_preprocessing_path(
    family, interpolation, switched_filter
):
    """predict, val, calibration and exported backends resize the same way."""
    from libreyolo.export.exporter import _classify_eval_metadata

    default = _model(family)._preprocess(_IMAGE)[0][0]
    model = switched_filter(family, interpolation)
    predicted = model._preprocess(_IMAGE)[0][0]

    assert not torch.equal(predicted, default)
    assert torch.equal(_val_tensor(model), predicted)
    array, _ = model._get_preprocess_numpy()(np.asarray(_IMAGE), model.input_size)
    np.testing.assert_array_equal(array, predicted.numpy())
    metadata = _classify_eval_metadata(model)
    assert metadata["interpolation"] == model.interpolation
    backend = _backend(family, **metadata)
    exported = backend._preprocess_classify(_IMAGE, model.input_size, "auto")[0][0]
    assert torch.equal(exported, predicted)


def _cv2_bilinear(array, height, width):
    import cv2

    return cv2.resize(array, (width, height), interpolation=cv2.INTER_LINEAR)


@pytest.mark.parametrize("shape", [(1333, 1999, 3), (48, 64, 3)], ids=["down", "up"])
def test_no_antialias_resize_is_plain_bilinear(shape):
    """``bilinear_no_antialias`` is cv2 INTER_LINEAR / torch antialias=False."""
    import torch.nn.functional as F

    from libreyolo.data.augment.classify import build_classify_transforms

    array = np.random.default_rng(936).integers(0, 256, shape, dtype=np.uint8)
    transform = build_classify_transforms(
        224, augment=False, mean=(0, 0, 0), std=(1, 1, 1),
        interpolation="bilinear_no_antialias", square_resize=True,
    )
    ours = (transform(Image.fromarray(array)) * 255).round().to(torch.int64)
    reference = F.interpolate(
        torch.from_numpy(array).permute(2, 0, 1)[None].float(),
        size=(224, 224), mode="bilinear", align_corners=False, antialias=False,
    )[0].round().clamp(0, 255).to(torch.int64)
    assert torch.equal(ours, reference)
    opencv = torch.from_numpy(_cv2_bilinear(array, 224, 224)).permute(2, 0, 1)
    assert (ours - opencv.to(torch.int64)).abs().max() <= 1  # cv2 fixed-point rounding


def test_no_antialias_differs_from_pillow_bilinear_on_a_downscale():
    from libreyolo.data.augment.classify import build_classify_transforms

    image = Image.fromarray(
        np.random.default_rng(1).integers(0, 256, (1333, 1999, 3), dtype=np.uint8)
    )
    pillow, plain = (
        build_classify_transforms(224, augment=False, interpolation=name)(image)
        for name in ("bilinear", "bilinear_no_antialias")
    )
    assert (pillow - plain).abs().mean() > 0.1


def test_no_antialias_train_crop_resizes_without_antialiasing():
    """The training crop resizes its random box the same way as eval."""
    from torchvision import transforms

    from libreyolo.data.augment.classify import build_classify_transforms

    array = np.random.default_rng(2).integers(0, 256, (900, 1200, 3), dtype=np.uint8)
    pipeline = build_classify_transforms(
        64, augment=True, mean=(0, 0, 0), std=(1, 1, 1), flip_prob=0.0,
        interpolation="bilinear_no_antialias",
    )
    crop = pipeline.transforms[0]
    torch.manual_seed(5)
    top, left, height, width = transforms.RandomResizedCrop.get_params(
        Image.fromarray(array), crop.scale, crop.ratio
    )
    torch.manual_seed(5)
    ours = (pipeline(Image.fromarray(array)) * 255).round().to(torch.int64)
    box = np.ascontiguousarray(array[top : top + height, left : left + width])
    opencv = torch.from_numpy(_cv2_bilinear(box, 64, 64)).permute(2, 0, 1)
    assert (ours - opencv.to(torch.int64)).abs().max() <= 1


def test_no_antialias_transforms_report_antialias_false():
    """Their ``antialias`` attribute and repr say what the resize does."""
    from libreyolo.data.augment.classify import (
        RandomResizedCropNoAntialias,
        ResizeNoAntialias,
    )

    crop = RandomResizedCropNoAntialias(224, (0.08, 1.0))
    for transform in (ResizeNoAntialias(224), crop):
        assert transform.antialias is False
        assert "antialias=False" in repr(transform)


def test_no_antialias_survives_save_and_reload(tmp_path):
    from libreyolo.utils.serialization import validate_checkpoint_metadata

    model = _cls("mobilenetv4")(size="s", nb_classes=3, device="cpu")
    model.interpolation = "bilinear_no_antialias"
    path = model.save(str(tmp_path / "model.pt"))
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["interpolation"] == "bilinear_no_antialias"
    assert validate_checkpoint_metadata(checkpoint) == []
    restored = libreyolo.LibreYOLO(path, device="cpu")
    assert restored.interpolation == "bilinear_no_antialias"
    assert torch.equal(restored._preprocess(_IMAGE)[0], model._preprocess(_IMAGE)[0])


def test_unknown_interpolation_raises(switched_filter):
    from libreyolo.data.augment.classify import build_classify_transforms

    with pytest.raises(ValueError, match="Unknown interpolation 'lanczos'"):
        build_classify_transforms(224, augment=False, interpolation="lanczos")
    model = switched_filter("resnet")
    model.interpolation = "lanczos"
    with pytest.raises(ValueError, match="Unknown interpolation"):
        model._preprocess(_IMAGE)


def test_interpolation_survives_save_and_reload(tmp_path):
    from libreyolo.utils.serialization import validate_checkpoint_metadata

    model = _cls("mobilenetv4")(size="s", nb_classes=3, device="cpu")
    model.interpolation = "bilinear"
    path = model.save(str(tmp_path / "model.pt"))
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["interpolation"] == "bilinear"
    assert validate_checkpoint_metadata(checkpoint) == []

    restored = libreyolo.LibreYOLO(path, device="cpu")
    assert restored.interpolation == "bilinear"
    assert torch.equal(
        restored._preprocess(_IMAGE)[0], model._preprocess(_IMAGE)[0]
    )

    del checkpoint["interpolation"]  # a checkpoint from before #936
    torch.save(checkpoint, path)
    assert libreyolo.LibreYOLO(path, device="cpu").interpolation == "bicubic"


def test_checkpoint_with_an_unknown_interpolation_is_invalid(tmp_path):
    from libreyolo.utils.serialization import validate_checkpoint_metadata

    path = _cls("mobilenetv4")(size="s", nb_classes=3, device="cpu").save(
        str(tmp_path / "model.pt")
    )
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["interpolation"] = "lanczos"
    assert any("lanczos" in e for e in validate_checkpoint_metadata(checkpoint))
    torch.save(checkpoint, path)
    with pytest.raises(RuntimeError, match="Unknown interpolation"):
        libreyolo.LibreYOLO(path, device="cpu")


def test_training_checkpoints_keep_the_interpolation(switched_filter):
    """``best.pt`` and ``last.pt`` take the trainer's extra metadata."""
    from libreyolo.training.trainer import BaseTrainer

    model = switched_filter("resnet")
    metadata = BaseTrainer._checkpoint_extra_metadata(SimpleNamespace(wrapper_model=model))
    assert metadata == {"interpolation": model.interpolation}


def test_resume_takes_the_interpolation_before_the_trainer_is_built(
    tmp_path, monkeypatch
):
    """``train(resume=path)`` sets the saved filter before datasets are built."""
    from libreyolo.models.mobilenetv4 import trainer as mobilenetv4_trainer

    saved = _cls("mobilenetv4")(size="s", nb_classes=2, device="cpu")
    saved.interpolation = "bilinear"
    path = saved.save(str(tmp_path / "last.pt"))
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["config"] = {"epochs": 1}  # a training checkpoint, minus the state
    torch.save(checkpoint, path)

    seen = []

    class _Trainer:
        def __init__(self, *, wrapper_model, **kwargs):
            seen.append(wrapper_model.interpolation)

        def setup(self):
            raise _Stop

    class _Stop(Exception):
        pass

    monkeypatch.setattr(mobilenetv4_trainer, "MobileNetV4Trainer", _Trainer)
    fresh = _cls("mobilenetv4")(size="s", nb_classes=2, device="cpu")
    with pytest.raises(_Stop):
        fresh.train(data=str(tmp_path), resume=path, device="cpu")
    assert seen == ["bilinear"]


def test_ddp_workers_get_the_interpolation(tmp_path, monkeypatch, switched_filter):
    from libreyolo.training import ddp_spawn

    model = switched_filter("resnet")
    init_kw = ddp_spawn._build_init_kw(model)
    assert init_kw["_attrs"] == {"interpolation": model.interpolation}

    seen = {}

    class _Worker:
        def __init__(self, weights_path, **kwargs):
            self.interpolation = "bicubic"  # what a fresh build sets

        def train(self, **kwargs):
            seen["interpolation"] = self.interpolation
            return {}

    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.setenv(key, "0")
    ddp_spawn._libreyolo_ddp_worker(
        0, 1, "127.0.0.1", 0, str(tmp_path / "result.json"), "unused.pt",
        {**init_kw, "_class_object": _Worker}, {},
    )
    assert seen == {"interpolation": model.interpolation}
