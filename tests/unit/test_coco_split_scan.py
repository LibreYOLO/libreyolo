"""A split with a COCO JSON does not scan its image root (#1078)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

import libreyolo.data.utils as data_utils
from libreyolo.data.dataset import COCODataset
from libreyolo.data.utils import load_data_config
from libreyolo.export.calibration import CalibrationDataLoader
from libreyolo.label.dataset import DatasetSession
from libreyolo.validation import ValidationConfig
from libreyolo.validation.detection_validator import DetectionValidator

pytestmark = pytest.mark.unit


def _write_coco_dataset(
    root: Path, *, with_images: bool = True, yolo_val: bool = False
) -> Path:
    """COCO train split (one annotated image, one unlisted image) and a val split.

    The val split is COCO too, unless ``yolo_val``: then it is a YOLO directory.
    """
    raw = root / "raw"
    if with_images:
        raw.mkdir(parents=True)
        Image.new("RGB", (64, 48), color="white").save(raw / "listed.jpg")
        Image.new("RGB", (64, 48), color="white").save(raw / "unlisted.jpg")
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    coco = {
        "images": [{"id": 1, "file_name": "listed.jpg", "width": 64, "height": 48}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "cat"}],
    }
    (root / "annotations" / "train.json").write_text(json.dumps(coco))
    (root / "annotations" / "val.json").write_text(json.dumps(coco))
    config = {
        "path": str(root),
        "train": "raw",
        "val": "raw",
        "annotations": {
            "train": "annotations/train.json",
            "val": "annotations/val.json",
        },
        "names": ["cat"],
    }
    if yolo_val:
        (root / "images" / "val").mkdir(parents=True)
        (root / "labels" / "val").mkdir(parents=True)
        Image.new("RGB", (64, 48), color="white").save(
            root / "images" / "val" / "a.jpg"
        )
        (root / "labels" / "val" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        config["val"] = "images/val"
        del config["annotations"]["val"]
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    return yaml_path


def _spy_get_img_files(monkeypatch) -> list:
    calls: list = []
    real = data_utils.get_img_files

    def spy(path, *args, **kwargs):
        calls.append(Path(path) if not isinstance(path, list) else path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(data_utils, "get_img_files", spy)
    return calls


def test_load_data_config_does_not_scan_coco_splits(tmp_path, monkeypatch):
    calls = _spy_get_img_files(monkeypatch)

    config = load_data_config(str(_write_coco_dataset(tmp_path)), autodownload=False)

    assert calls == []
    for split in ("train", "val"):
        assert f"{split}_img_files" not in config
        assert f"{split}_label_files" not in config
        assert config[split] == str(tmp_path / "raw")
        assert config[f"{split}_annotation_file"] == str(
            tmp_path / "annotations" / f"{split}.json"
        )


def test_load_data_config_still_scans_a_yolo_split_next_to_a_coco_split(
    tmp_path, monkeypatch
):
    calls = _spy_get_img_files(monkeypatch)

    config = load_data_config(
        str(_write_coco_dataset(tmp_path, yolo_val=True)), autodownload=False
    )

    assert calls == [tmp_path / "images" / "val"]
    assert "train_img_files" not in config
    assert [Path(p).name for p in config["val_img_files"]] == ["a.jpg"]


def test_load_data_config_warns_when_a_coco_image_root_is_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="libreyolo.data.utils"):
        load_data_config(
            str(_write_coco_dataset(tmp_path, with_images=False)), autodownload=False
        )

    assert "Image directory for COCO split 'train' not found" in caplog.text
    assert "No images found" not in caplog.text


def test_detection_validator_does_not_glob_a_coco_image_root(tmp_path, monkeypatch):
    yaml_path = _write_coco_dataset(tmp_path)
    raw = tmp_path / "raw"
    globbed: list = []
    real_glob = Path.glob

    def spy(self, pattern, *args, **kwargs):
        if Path(self) == raw:
            globbed.append(pattern)
        return real_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", spy)
    model = SimpleNamespace(
        nb_classes=1,
        _checkpoint_train_config=dict,
        _get_val_preprocessor=lambda img_size: None,
    )
    config = ValidationConfig(
        data=str(yaml_path), batch_size=1, num_workers=0, device="cpu"
    )
    validator = DetectionValidator(model, config)

    loader = validator._setup_dataloader()

    assert globbed == []
    assert isinstance(loader.dataset, COCODataset)
    assert len(loader.dataset) == 1


def test_librelabel_lists_the_images_of_a_coco_split(tmp_path):
    session = DatasetSession(str(_write_coco_dataset(tmp_path)))

    names = sorted({Path(item[0]).name for item in session._items})
    assert names == ["listed.jpg", "unlisted.jpg"]


def test_calibration_keeps_train_images_when_train_is_a_coco_split(tmp_path):
    loader = CalibrationDataLoader(
        str(_write_coco_dataset(tmp_path, yolo_val=True)),
        imgsz=32,
        batch=1,
        preprocess_fn=lambda img, size: (img, 1.0),
    )

    assert sorted(p.name for p in loader.img_files) == ["listed.jpg", "unlisted.jpg"]


def test_calibration_finds_coco_train_images_under_a_relative_datasets_dir(
    tmp_path, monkeypatch
):
    """A relative LIBREYOLO_DATASETS_DIR gives relative split paths: no double root."""
    source = _write_coco_dataset(tmp_path / "datasets" / "mycoco", yolo_val=True)
    config = yaml.safe_load(source.read_text())
    config["path"] = "mycoco"
    yaml_path = tmp_path / "cfg" / "data.yaml"
    yaml_path.parent.mkdir()
    yaml_path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_utils, "DATASETS_DIR", Path("datasets"))

    loader = CalibrationDataLoader(
        str(yaml_path),
        imgsz=32,
        batch=1,
        preprocess_fn=lambda img, size: (img, 1.0),
    )

    assert sorted(p.name for p in loader.img_files) == ["listed.jpg", "unlisted.jpg"]
