"""User pixel augmentations: ``train(augmentations=[...])`` (issue #1089)."""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from libreyolo.data.augment import Blur, MedianBlur
from libreyolo.data.augment.custom import apply_augmentations, validate_augmentations
from libreyolo.data.dataset import YOLODataset
from libreyolo.training.config import TrainConfig
from libreyolo.training.trainer import BaseTrainer, _custom_augmentation_targets

pytestmark = pytest.mark.unit


def _noisy(h=32, w=40, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _fake_albumentations(name, *, image_only):
    """A stand-in transform whose class looks like it comes from albumentations."""
    base = type("ImageOnlyTransform" if image_only else "DualTransform", (), {})
    cls = type(
        name,
        (base,),
        {"__call__": lambda self, *, image: {"image": 255 - image}},
    )
    cls.__module__ = "albumentations.augmentations.fake"
    return cls()


# Ready-made blurs


@pytest.mark.parametrize("cls", [Blur, MedianBlur])
def test_blur_p0_is_identity_and_p1_changes_pixels(cls):
    img = _noisy()
    assert cls(p=0.0)(img) is img
    out = cls(blur_limit=(5, 5), p=1.0)(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_blur_limit_validation():
    with pytest.raises(ValueError):
        Blur(blur_limit=(1, 7))
    with pytest.raises(ValueError):
        Blur(blur_limit=(4, 4))  # no odd size
    with pytest.raises(ValueError):
        Blur(p=1.5)
    assert repr(Blur(blur_limit=(3, 7), p=0.1)) == "Blur(blur_limit=(3, 7), p=0.1)"


# Validation


def test_validate_accepts_none_and_lists():
    assert validate_augmentations(None) == []
    blur = Blur()
    assert validate_augmentations([blur]) == [blur]


def test_validate_rejects_single_object_and_non_callables():
    with pytest.raises(TypeError):
        validate_augmentations(Blur())
    with pytest.raises(TypeError):
        validate_augmentations([42])


def test_validate_rejects_albumentations_spatial_transforms():
    assert validate_augmentations([_fake_albumentations("CLAHE", image_only=True)])
    with pytest.raises(ValueError, match="RandomCrop moves pixels"):
        validate_augmentations([_fake_albumentations("RandomCrop", image_only=False)])
    # A spatial transform nested in a Compose/OneOf is found too.
    compose = _fake_albumentations("Compose", image_only=False)
    compose.transforms = [
        _fake_albumentations("Blur", image_only=True),
        _fake_albumentations("HorizontalFlip", image_only=False),
    ]
    with pytest.raises(ValueError, match="HorizontalFlip"):
        validate_augmentations([compose])


# Applying


def test_entries_see_rgb_and_result_comes_back_bgr():
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[..., 0] = 200  # blue in BGR
    seen = {}

    def record(image):
        seen["first_channel"] = int(image[0, 0, 0])
        image = image.copy()
        image[..., 0] = 10  # red in RGB
        return image

    out = apply_augmentations(bgr, [record])
    assert seen["first_channel"] == 0  # entry saw RGB: red channel is first
    assert out[0, 0, 2] == 10 and out[0, 0, 0] == 200


@pytest.mark.parametrize("shape", [(6, 5), (6, 5, 1)])
def test_single_channel_images_are_not_reordered(shape):
    img = np.arange(30, dtype=np.uint8).reshape(shape)
    seen = []
    out = apply_augmentations(img, [lambda im: seen.append(im.copy()) or im])
    np.testing.assert_array_equal(seen[0], img)
    np.testing.assert_array_equal(out, img)


def test_albumentations_calling_convention_and_float_results():
    img = _noisy()
    out = apply_augmentations(img, [_fake_albumentations("InvertImg", image_only=True)])
    np.testing.assert_array_equal(out, 255 - img)
    out = apply_augmentations(img, [lambda im: im.astype(np.float32) + 1000.0])
    assert out.dtype == np.uint8 and out.max() == 255


def test_shape_change_and_non_array_are_refused():
    img = _noisy()
    with pytest.raises(ValueError, match="changed the image shape"):
        apply_augmentations(img, [lambda im: im[:10]])
    with pytest.raises(TypeError, match="numpy array"):
        apply_augmentations(img, [lambda im: None])


# Dataset hook


def _dataset(tmp_path, **kwargs):
    img_dir, lbl_dir = tmp_path / "images", tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    img = img_dir / "a.png"
    Image.fromarray(_noisy(64, 64)).save(img)
    lbl = lbl_dir / "a.txt"
    lbl.write_text("0 0.5 0.5 0.25 0.5\n")
    return YOLODataset(img_files=[img], label_files=[lbl], img_size=(64, 64), **kwargs)


def test_dataset_unchanged_without_augmentations(tmp_path):
    ds = _dataset(tmp_path)
    a, b = ds.pull_item(0)[0], ds.pull_item(0)[0]
    np.testing.assert_array_equal(a, b)


def test_dataset_applies_augmentations_and_keeps_labels(tmp_path):
    ds = _dataset(tmp_path)
    plain_img, plain_label = ds.pull_item(0)[:2]
    calls = []

    def invert(image):
        calls.append(image.shape)
        return 255 - image

    ds.custom_augmentations = (invert,)
    img, label = ds.pull_item(0)[:2]
    assert calls == [plain_img.shape]
    np.testing.assert_array_equal(img, 255 - plain_img)
    np.testing.assert_array_equal(label, plain_label)


def test_ram_cache_is_not_polluted(tmp_path):
    ds = _dataset(tmp_path)
    ds.enable_image_cache("ram")
    plain = ds.pull_item(0)[0]
    ds.custom_augmentations = (lambda image: 255 - image,)
    first, second = ds.pull_item(0)[0], ds.pull_item(0)[0]
    # Each load re-applies the entry to the clean cached image.
    np.testing.assert_array_equal(first, 255 - plain)
    np.testing.assert_array_equal(second, 255 - plain)


# Trainer wiring


class _Wrapper:
    def __init__(self, dataset):
        self.dataset = dataset


def test_targets_found_through_wrappers(tmp_path):
    ds = _dataset(tmp_path)
    assert _custom_augmentation_targets(_Wrapper(_Wrapper(ds))) == [ds]
    assert _custom_augmentation_targets(_Wrapper(object())) == []


def _fake_trainer(dataset, augmentations):
    return SimpleNamespace(
        config=SimpleNamespace(augmentations=augmentations),
        train_loader=SimpleNamespace(dataset=dataset),
        wrapper_model=SimpleNamespace(FAMILY="demo"),
    )


def test_attach_sets_entries_on_train_dataset(tmp_path):
    ds = _dataset(tmp_path)
    blur = Blur(p=0.1)
    BaseTrainer._attach_custom_augmentations(_fake_trainer(_Wrapper(ds), [blur]))
    assert ds.custom_augmentations == (blur,)


def test_attach_is_noop_when_unset(tmp_path):
    ds = _dataset(tmp_path)
    BaseTrainer._attach_custom_augmentations(_fake_trainer(_Wrapper(ds), None))
    assert ds.custom_augmentations == ()


def test_attach_refuses_family_without_the_hook():
    with pytest.raises(ValueError, match="not supported for demo"):
        BaseTrainer._attach_custom_augmentations(
            _fake_trainer(_Wrapper(object()), [Blur()])
        )


# Config


def test_config_records_augmentations_as_text():
    blur = Blur(blur_limit=(3, 7), p=0.1)
    config = TrainConfig.from_kwargs(augmentations=[blur])
    d = config.to_dict()
    assert d["augmentations"] == ["Blur(blur_limit=(3, 7), p=0.1)"]
    assert config.augmentations == [blur]  # the live objects are untouched
    yaml.safe_load(yaml.dump(d))
    assert TrainConfig().to_dict()["augmentations"] is None


def test_attach_refuses_event_histogram_inputs(tmp_path):
    ds = _dataset(tmp_path)
    ds.input_profile = {"kind": "event_histogram"}
    with pytest.raises(ValueError, match="event-histogram"):
        BaseTrainer._attach_custom_augmentations(_fake_trainer(_Wrapper(ds), [Blur()]))
    assert ds.custom_augmentations == ()


def test_non_uint8_images_are_refused():
    counts = np.full((4, 4, 2), 300.5, dtype=np.float32)
    with pytest.raises(TypeError, match="8-bit"):
        apply_augmentations(counts, [Blur(p=0.0)])


def test_resume_does_not_restore_saved_augmentation_text():
    from libreyolo.models.base.model import _RESUME_UNRESTORED_KEYS
    from libreyolo.models.gtr.model import LibreGTR

    assert "augmentations" in _RESUME_UNRESTORED_KEYS
    assert "augmentations" in LibreGTR._RESUME_UNRESTORED


# Review follow-ups


def test_single_channel_runs_see_the_luma_plane():
    gray3 = np.repeat(np.arange(30, dtype=np.uint8).reshape(5, 6, 1), 3, axis=2)
    seen = []

    def equalize(image):
        seen.append(image.shape)
        import cv2

        return cv2.equalizeHist(image)

    out = apply_augmentations(gray3, [equalize], single_channel=True)
    assert seen == [(5, 6)]
    assert out.shape == gray3.shape
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


def test_albumentations_subclass_uses_keyword_call():
    base = _fake_albumentations("Blur", image_only=True)
    subclass = type("MyBlur", (type(base),), {})
    subclass.__module__ = "user_code"
    img = _noisy()
    out = apply_augmentations(img, [subclass()])
    np.testing.assert_array_equal(out, 255 - img)


def test_saved_train_config_text_is_dropped(tmp_path):
    from libreyolo.training.config import load_train_cfg

    path = tmp_path / "train_config.yaml"
    path.write_text(
        yaml.dump({"epochs": 3, "augmentations": ["Blur(blur_limit=(3, 7), p=0.1)"]})
    )
    assert load_train_cfg(path) == {"epochs": 3}


@pytest.mark.parametrize(
    "module, cls_name",
    [
        ("libreyolo.models.vlm.training.trainer", "VLMDetectionTrainer"),
        ("libreyolo.models.vla.training.trainer", "VLATrainer"),
    ],
)
def test_vlm_and_vla_trainers_refuse_augmentations(module, cls_name):
    import importlib

    trainer_cls = getattr(importlib.import_module(module), cls_name)
    with pytest.raises(ValueError, match="augmentations is not supported"):
        trainer_cls(object(), data="data.yaml", augmentations=[Blur()])


class _SameImages:
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return 4

    def __getitem__(self, index):
        # A gradient, not a flat image: two different brightness/contrast
        # draws then give different bytes instead of possibly the same level.
        image = np.broadcast_to(
            np.arange(64, 192, 2, dtype=np.uint8).reshape(8, 8, 1), (8, 8, 3)
        ).copy()
        return apply_augmentations(image, self.entries)


def test_workers_draw_different_albumentations_randomness():
    A = pytest.importorskip("albumentations")
    from torch.utils.data import DataLoader

    entries = [A.RandomBrightnessContrast(p=1.0)]
    loader = DataLoader(
        _SameImages(entries),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    first = [item.numpy().tobytes() for item in loader]
    second = [item.numpy().tobytes() for item in loader]
    # Worker 0 serves samples 0 and 2, worker 1 serves 1 and 3: without the
    # reseed both workers replay the same draws (first[0] == first[1] and
    # first[2] == first[3]) and each epoch repeats the last.
    assert (first[0], first[2]) != (first[1], first[3])
    assert first != second
