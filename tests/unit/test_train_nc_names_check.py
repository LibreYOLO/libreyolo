"""Training refuses a dataset YAML whose nc disagrees with names (#1083),
whose names keys are not the class ids 0..N-1 (#1098), or whose nc is not a
class count even without names (#1145).

The checks live in ``load_data_config``; these tests cover the train() paths
of the flagship families: the error surfaces as ``ValueError`` (not the
"Failed to load dataset config" ``FileNotFoundError``) and the model's class
count is left alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

# Class fields training rejects, with a pattern of their message.
BAD_CLASS_FIELDS = [
    pytest.param(
        {"nc": 2, "names": ["helmet", "vest", "person"]},
        r"nc=2 but 'names' has 3;",
        id="nc-mismatch",
    ),
    pytest.param(
        # The issue's case: class 1 removed from the YAML, original ids kept.
        {"nc": 2, "names": {0: "helmet", 2: "person"}},
        r"not the class ids 0\.\.1; class ids are zero-indexed and contiguous: "
        r"missing \[1\], unexpected \[2\]",
        id="sparse-names",
    ),
    # Without names, an invalid nc used to reach train() (#1145).
    pytest.param({"nc": 2.5}, r"not a whole number of classes", id="nc-fraction"),
    pytest.param({"nc": 0}, r"nc=0 and no 'names' list;", id="nc-zero"),
]


def _write_bad_yaml(directory: Path, fields: dict, name: str = "data.yaml") -> Path:
    yaml_path = directory / name
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(directory),
                "train": "images/train",
                "val": "images/val",
                **fields,
            }
        )
    )
    return yaml_path


@pytest.mark.parametrize(("fields", "message"), BAD_CLASS_FIELDS)
def test_yolo9_train_wrapper_lets_the_class_error_through_as_value_error(
    tmp_path, monkeypatch, fields, message
):
    from libreyolo import LibreYOLO9

    # A dataset name without the .yaml suffix skips the early histogram load
    # in the shared train wrapper, so the family's own loader raises.
    _write_bad_yaml(tmp_path, fields, "mismatch.yaml")
    monkeypatch.chdir(tmp_path)
    model = LibreYOLO9(None, size="t", device="cpu")
    nb_classes = model.nb_classes

    with pytest.raises(ValueError, match=message) as exc:
        model.train(data="mismatch", epochs=1, device="cpu")

    assert not isinstance(exc.value, FileNotFoundError)
    assert model.nb_classes == nb_classes
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(("fields", "message"), BAD_CLASS_FIELDS)
def test_yolo9_train_rejects_the_class_error_from_a_yaml_path(
    tmp_path, fields, message
):
    from libreyolo import LibreYOLO9

    data_yaml = _write_bad_yaml(tmp_path, fields)
    model = LibreYOLO9(None, size="t", device="cpu")
    nb_classes = model.nb_classes

    with pytest.raises(ValueError, match=message):
        model.train(data=str(data_yaml), epochs=1, device="cpu")

    assert model.nb_classes == nb_classes


def test_yolo9_train_wrapper_still_reports_a_missing_dataset_as_file_not_found(
    tmp_path, monkeypatch
):
    from libreyolo import LibreYOLO9

    monkeypatch.chdir(tmp_path)
    model = LibreYOLO9(None, size="t", device="cpu")

    with pytest.raises(FileNotFoundError, match="Failed to load dataset config") as exc:
        model.train(data="missing", epochs=1, device="cpu")

    assert isinstance(exc.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize(("fields", "message"), BAD_CLASS_FIELDS)
@pytest.mark.parametrize("task", ["detect", "pose"])
def test_rfdetr_train_rejects_the_class_error_before_changing_the_model(
    tmp_path, monkeypatch, task, fields, message
):
    from libreyolo.models.rfdetr.model import LibreRFDETR

    # Dataset name, not a .yaml path: RF-DETR's own loading is reached
    # instead of the shared train wrapper's early histogram load.
    _write_bad_yaml(tmp_path, fields, "mismatch.yaml")
    monkeypatch.chdir(tmp_path)
    if task == "pose":
        model = LibreRFDETR(task="pose", size="x", device="cpu")
    else:
        model = LibreRFDETR({}, size="n", device="cpu", segmentation=False)
    nb_classes = model.nb_classes
    names = dict(model.names)

    with pytest.raises(ValueError, match=message):
        model.train(data="mismatch", epochs=1, imgsz=192)

    assert model.nb_classes == nb_classes
    assert dict(model.names) == names
