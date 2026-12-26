"""DetectionValidator takes the dataset's class count from its YAML (#1100)."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from libreyolo.validation import ValidationConfig
from libreyolo.validation.base import with_image_metrics
from libreyolo.validation.detection_validator import DetectionValidator

pytestmark = pytest.mark.unit

NAMES = ["cat", "dog", "bird"]
_OMIT = object()


def _write_detect_yaml(tmp_path: Path, names=_OMIT, **fields) -> Path:
    """One 64x48 image labelled with classes 0 and 2; ``names=None`` omits names."""
    img_dir = tmp_path / "images" / "val"
    lbl_dir = tmp_path / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    Image.new("RGB", (64, 48), color="white").save(img_dir / "sample.jpg")
    (lbl_dir / "sample.txt").write_text("0 0.3 0.3 0.2 0.2\n2 0.7 0.7 0.2 0.2\n")
    if names is _OMIT:
        names = NAMES
    if names is not None:
        fields["names"] = names
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump({"path": str(tmp_path), "val": "images/val", **fields})
    )
    return yaml_path


def _model(nb_classes: int) -> SimpleNamespace:
    return SimpleNamespace(
        nb_classes=nb_classes,
        _checkpoint_train_config=lambda: {},
        _get_val_preprocessor=lambda img_size: None,
    )


def _setup(yaml_path: Path, nb_classes: int, caplog, **config_fields):
    config = ValidationConfig(
        data=str(yaml_path), batch_size=1, num_workers=0, device="cpu", **config_fields
    )
    validator = DetectionValidator(_model(nb_classes), config)
    with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        loader = validator._setup_dataloader()
    out_of_range = [str(x.message) for x in w if "out of range" in str(x.message)]
    return validator, loader, out_of_range


def _assert_scored_as_three_classes(validator, loader, out_of_range):
    assert validator.nc == 3
    assert type(validator.nc) is int
    assert loader.dataset.num_classes == 3
    assert loader.dataset.load_anno(0).shape[0] == 2  # class 2 is kept
    assert out_of_range == []
    validator._init_metrics()
    assert validator.confusion_matrix.matrix.shape == (4, 4)
    metrics = with_image_metrics({"metrics/mAP50-95": 0.0}, validator)
    assert len(metrics.box.maps) == 3


@pytest.mark.parametrize("nb_classes", [2, 80])
def test_names_only_yaml_validates_the_dataset_classes(tmp_path, caplog, nb_classes):
    validator, loader, out_of_range = _setup(
        _write_detect_yaml(tmp_path), nb_classes, caplog
    )

    _assert_scored_as_three_classes(validator, loader, out_of_range)
    assert (
        f"class count ({nb_classes}) differs from dataset class count (3)"
        in caplog.text
    )


@pytest.mark.parametrize("nc", [3, "3", 3.0], ids=["int", "str", "float"])
def test_explicit_nc_is_unchanged(tmp_path, caplog, nc):
    validator, loader, out_of_range = _setup(
        _write_detect_yaml(tmp_path, nc=nc), 80, caplog
    )

    _assert_scored_as_three_classes(validator, loader, out_of_range)
    assert "class count (80) differs from dataset class count (3)" in caplog.text


def test_null_nc_counts_names(tmp_path, caplog):
    validator, loader, out_of_range = _setup(
        _write_detect_yaml(tmp_path, nc=None), 80, caplog
    )

    _assert_scored_as_three_classes(validator, loader, out_of_range)


def test_matching_names_only_yaml_does_not_warn(tmp_path, caplog):
    validator, _, _ = _setup(_write_detect_yaml(tmp_path), 3, caplog)

    assert validator.nc == 3
    assert "differs" not in caplog.text


def test_yaml_without_names_or_nc_uses_the_model_count(tmp_path, caplog):
    validator, loader, _ = _setup(_write_detect_yaml(tmp_path, names=None), 4, caplog)

    assert validator.nc == 4
    assert loader.dataset.num_classes == 4
    assert "differs" not in caplog.text


@pytest.mark.parametrize("nb_classes", [1, 80])
def test_single_cls_is_unchanged(tmp_path, caplog, nb_classes):
    validator, _, _ = _setup(
        _write_detect_yaml(tmp_path), nb_classes, caplog, single_cls=True
    )

    assert validator.nc == 1
    assert "differs" not in caplog.text


def test_classes_subset_keeps_the_names_count(tmp_path, caplog):
    validator, _, _ = _setup(_write_detect_yaml(tmp_path), 80, caplog, classes=[0, 2])

    assert validator.nc == 3


def test_invalid_nc_without_names_raises_the_loader_error(tmp_path, caplog):
    yaml_path = _write_detect_yaml(tmp_path, names=None, nc=True)

    with pytest.raises(ValueError, match="which is not a whole number of classes"):
        _setup(yaml_path, 80, caplog)
