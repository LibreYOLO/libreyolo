"""Tests for dataset config loading safety and path resolution."""

from pathlib import Path, PurePosixPath, PureWindowsPath

import os
import re
import sys
import pytest
import yaml
from PIL import Image

from libreyolo.data.dataset import YOLODataset
from libreyolo.data.depth_dataset import img2depth_paths
from libreyolo.data.edge_dataset import img2edge_mask_paths, img2edge_paths
from libreyolo.data.flow_dataset import img2flow_path
from libreyolo.data.normal_dataset import img2normal_mask_paths, img2normal_paths
from libreyolo.data.semantic_dataset import img2mask_paths
from libreyolo.data.utils import (
    BUILTIN_DATASETS_DIR,
    get_img_files,
    get_coco_image_dir,
    img2label_paths,
    is_same_file,
    load_data_config,
    parse_names_keys,
    parse_nc,
    reject_self_target,
    replace_images_dir,
    resolve_dataset_nc,
    resolve_default_coco_image_dir,
)

pytestmark = pytest.mark.unit


def _write_dataset_yaml(tmp_path: Path) -> Path:
    yaml_path = tmp_path / "scripted.yaml"
    marker_path = tmp_path / "marker.txt"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {tmp_path / 'dataset'}",
                "train: images/train",
                "val: images/val",
                "download: |",
                f'  Path(r"{marker_path}").write_text("ran")',
            ]
        )
    )
    return yaml_path


def test_load_data_config_blocks_embedded_scripts_by_default(tmp_path):
    yaml_path = _write_dataset_yaml(tmp_path)
    marker_path = tmp_path / "marker.txt"

    load_data_config(str(yaml_path), autodownload=True)

    assert not marker_path.exists()


def test_load_data_config_can_opt_in_to_embedded_scripts(tmp_path):
    yaml_path = _write_dataset_yaml(tmp_path)
    marker_path = tmp_path / "marker.txt"

    load_data_config(str(yaml_path), autodownload=True, allow_scripts=True)

    assert marker_path.read_text() == "ran"


def test_embedded_scripts_map_common_yolo_helper_imports(tmp_path, monkeypatch):
    import libreyolo.data.utils as data_utils

    marker_path = tmp_path / "marker.txt"
    yaml_path = tmp_path / "scripted.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {tmp_path / 'dataset'}",
                "train: images/train",
                "val: images/val",
                "download: |",
                "  from ultralytics.utils.downloads import download",
                "  from ultralytics.utils import ASSETS_URL",
                f'  Path(r"{marker_path}").write_text(ASSETS_URL)',
                "  download([ASSETS_URL + '/labels.zip'], dir=path)",
            ]
        )
    )

    monkeypatch.setattr(data_utils, "ASSETS_URL", "libreyolo-assets")
    called = {}

    def fake_download(urls, dir=".", unzip=True, delete=True, threads=1):
        called["urls"] = urls
        called["dir"] = dir

    monkeypatch.setattr(data_utils, "download", fake_download)

    load_data_config(str(yaml_path), autodownload=True, allow_scripts=True)

    assert marker_path.read_text() == "libreyolo-assets"
    assert called == {
        "urls": ["libreyolo-assets/labels.zip"],
        "dir": tmp_path / "dataset",
    }


def test_builtin_dataset_yamls_do_not_use_ultralytics_assets():
    forbidden = ("github.com/ultralytics/assets", "ASSETS_URL", "coco2017labels.zip")
    offenders = {}

    for yaml_path in BUILTIN_DATASETS_DIR.glob("*.yaml"):
        text = yaml_path.read_text(encoding="utf-8")
        matches = [term for term in forbidden if term in text]
        if matches:
            offenders[yaml_path.name] = matches

    assert offenders == {}


def test_known_classify_datasets_are_libre_hosted():
    # Named classification datasets must resolve to LibreYOLO-controlled hosting,
    # rebuilt from clean upstream sources — never a competitor's release assets.
    # (The download-script import shim in data.utils is a separate, sanctioned
    # compatibility layer and is intentionally not covered here.)
    from libreyolo.data.classify_dataset import _KNOWN_DATASETS

    offenders = {
        name: url
        for name, url in _KNOWN_DATASETS.items()
        if "huggingface.co/datasets/LibreYOLO" not in url
    }
    assert offenders == {}, f"non-LibreYOLO-hosted known datasets: {offenders}"


def test_load_data_config_resolves_directory_test_split(tmp_path):
    dataset_root = tmp_path / "dataset"
    images_dir = dataset_root / "test" / "images"
    labels_dir = dataset_root / "test" / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    image_path = images_dir / "sample.jpg"
    Image.new("RGB", (32, 32), color="white").save(image_path)
    label_path = labels_dir / "sample.txt"
    label_path.write_text("0 0.5 0.5 0.25 0.25\n")

    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root),
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "names": ["marble"],
                "nc": 1,
            }
        )
    )

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["test"] == str(images_dir)
    assert config["test_img_files"] == [image_path]
    assert config["test_label_files"] == [label_path]


def _write_class_yaml(tmp_path: Path, **fields) -> Path:
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump({"path": str(tmp_path), "train": "images/train", **fields})
    )
    return yaml_path


@pytest.mark.parametrize("names", [["cat", "dog"], {0: "cat", 1: "dog"}])
@pytest.mark.parametrize("nc", [0, 1, 3])
def test_load_data_config_rejects_nc_that_disagrees_with_names(tmp_path, nc, names):
    yaml_path = _write_class_yaml(tmp_path, nc=nc, names=names)

    with pytest.raises(ValueError, match=rf"nc={nc} but 'names' has 2;") as exc:
        load_data_config(str(yaml_path), autodownload=False)
    assert str(yaml_path) in str(exc.value)


@pytest.mark.parametrize(
    ("nc", "count"),
    [(2, 2), (2.0, 2), ("2", 2), (" 2 ", 2), ("02", 2), (0, 0), (0.0, 0), (-0.0, 0)],
)
def test_parse_nc_reads_a_whole_number_of_classes(nc, count):
    assert parse_nc(nc, "data.yaml") == count


@pytest.mark.parametrize(
    "nc",
    [
        True,
        False,
        1.5,
        -1,
        -2.0,
        "-2",
        "2.0",
        "",
        "two",
        "+2",
        "1_0",
        float("inf"),
        float("-inf"),
        float("nan"),
        [2],
        {"n": 2},
    ],
)
def test_parse_nc_rejects_with_the_loader_message(tmp_path, nc):
    yaml_path = tmp_path / "data.yaml"
    message = (
        f"Dataset YAML {yaml_path} declares nc={nc!r}, which is not a whole "
        "number of classes."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        parse_nc(nc, yaml_path)


@pytest.mark.skipif(
    not getattr(sys, "get_int_max_str_digits", lambda: 0)(),
    reason="this Python has no int-from-string digit limit",
)
def test_parse_nc_rejects_a_digit_string_past_the_int_digit_limit(tmp_path):
    nc = "9" * (sys.get_int_max_str_digits() + 1)

    with pytest.raises(ValueError, match="which is not a whole number of classes"):
        parse_nc(nc, tmp_path / "data.yaml")


@pytest.mark.parametrize("nc", [2, 2.0, "2", " 2 "])
def test_load_data_config_accepts_a_whole_number_nc_that_matches_names(tmp_path, nc):
    yaml_path = _write_class_yaml(tmp_path, nc=nc, names=["cat", "dog"])

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["nc"] == nc
    assert config["names"] == ["cat", "dog"]


@pytest.mark.parametrize(
    "nc", [1.5, True, "two", [2], -1, -2.0, "-2", float("inf"), float("nan")]
)
def test_load_data_config_rejects_an_nc_that_is_not_a_whole_number(tmp_path, nc):
    yaml_path = _write_class_yaml(tmp_path, nc=nc, names=["cat", "dog"])

    with pytest.raises(ValueError, match="not a whole number of classes") as exc:
        load_data_config(str(yaml_path), autodownload=False)
    assert str(yaml_path) in str(exc.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"names": ["cat", "dog"]},
        {"nc": 3},
        {"nc": 3, "names": None},
        {"nc": 3, "names": "cat,dog"},
    ],
)
def test_load_data_config_accepts_a_valid_nc_or_names_alone(tmp_path, fields):
    yaml_path = _write_class_yaml(tmp_path, **fields)

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config.get("nc") == fields.get("nc")


def test_load_data_config_accepts_an_empty_project(tmp_path):
    yaml_path = _write_class_yaml(tmp_path, nc=0, names=[])

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["nc"] == 0
    assert config["names"] == []


def test_load_data_config_rejects_nc_with_empty_names(tmp_path):
    yaml_path = _write_class_yaml(tmp_path, nc=2, names=[])

    with pytest.raises(ValueError, match="nc=2 but 'names' has 0;"):
        load_data_config(str(yaml_path), autodownload=False)


# Class fields load_data_config rejects, with the start of their message.
BAD_CLASS_FIELDS = [
    pytest.param(
        {"nc": 2, "names": ["cat", "dog", "bird"]}, "nc=2 but 'names' has 3;", id="nc"
    ),
    pytest.param(
        {"names": {0: "cat", 2: "bird"}}, "not the class ids 0..1;", id="names-keys"
    ),
    # Without names, nc is checked on its own (#1145).
    pytest.param({"nc": 2.5}, "not a whole number of classes", id="nc-fraction"),
    pytest.param({"nc": True}, "not a whole number of classes", id="nc-bool"),
    pytest.param({"nc": 0}, "nc=0 and no 'names' list;", id="nc-zero"),
    pytest.param(
        {"nc": 0, "names": "cat"},
        "nc=0 and no 'names' list;",
        id="nc-zero-scalar-names",
    ),
]


@pytest.mark.parametrize(("fields", "message"), BAD_CLASS_FIELDS)
@pytest.mark.parametrize(
    "overrides", [{"single_cls": True}, {"classes": [0]}, {"single_cls": True, "classes": [0]}]
)
def test_load_data_config_checks_classes_before_single_cls_and_classes(
    tmp_path, overrides, fields, message
):
    yaml_path = _write_class_yaml(tmp_path, **fields)

    with pytest.raises(ValueError, match=re.escape(message)):
        load_data_config(str(yaml_path), autodownload=False, **overrides)


@pytest.mark.parametrize(("fields", "message"), BAD_CLASS_FIELDS)
def test_load_data_config_checks_classes_before_downloading(
    tmp_path, monkeypatch, fields, message
):
    import libreyolo.data.utils as data_utils

    def fail_download(*args, **kwargs):
        raise AssertionError("check_dataset ran before the class check")

    monkeypatch.setattr(data_utils, "check_dataset", fail_download)
    yaml_path = _write_class_yaml(
        tmp_path, download="https://example.com/data.zip", **fields
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        load_data_config(str(yaml_path), autodownload=True)


@pytest.mark.parametrize(
    ("nc", "names_text", "names"),
    [
        (3, "['cat', 'dog']", ["cat", "dog"]),
        (2, "{0: cat, 2: bird}", {0: "cat", 2: "bird"}),
        (2, "{'1': dog, '0': cat}", {"1": "dog", "0": "cat"}),
    ],
    ids=["nc-mismatch", "sparse-keys", "string-keys"],
)
def test_load_data_config_can_skip_the_class_check(tmp_path, nc, names_text, names):
    yaml_path = _write_names_yaml(tmp_path, names_text, nc=nc)

    config = load_data_config(str(yaml_path), autodownload=False, validate_classes=False)

    assert config["nc"] == nc
    assert config["names"] == names
    assert list(config["names"]) == list(names)


def _write_names_yaml(tmp_path: Path, names_text: str, **fields) -> Path:
    """A dataset YAML with ``names`` written as YAML text.

    safe_dump cannot write mixed int and str keys, and the text form also
    checks how YAML itself reads keys such as ``true`` and ``'0'``.
    """
    yaml_path = _write_class_yaml(tmp_path, **fields)
    with yaml_path.open("a", encoding="utf-8") as f:
        f.write(f"names: {names_text}\n")
    return yaml_path


def _contiguous_message(yaml_path, expected_last, missing, unexpected) -> str:
    return (
        f"Dataset YAML {yaml_path} has 'names' keys that are not the class ids "
        f"0..{expected_last}; class ids are zero-indexed and contiguous: "
        f"missing {missing}, unexpected {unexpected}."
    )


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        ({0: "cat", 1: "dog"}, {0: "cat", 1: "dog"}),
        ({"0": "cat", "1": "dog"}, {0: "cat", 1: "dog"}),
        ({0: "cat", "1": "dog"}, {0: "cat", 1: "dog"}),
        ({" 1 ": "dog", 0: "cat"}, {0: "cat", 1: "dog"}),
        ({1: "dog", 0: "cat"}, {0: "cat", 1: "dog"}),
        ({"00": "cat", "01": "dog"}, {0: "cat", 1: "dog"}),
        ({0: 5, 1: None}, {0: 5, 1: None}),
        # Decimal digits of any script, as parse_nc reads them.
        ({"٠": "cat", "١": "dog"}, {0: "cat", 1: "dog"}),
        ({}, {}),
    ],
    ids=[
        "ints",
        "digit-strings",
        "mixed",
        "padded-string",
        "out-of-order",
        "leading-zeros",
        "values-as-written",
        "unicode-digits",
        "empty",
    ],
)
def test_parse_names_keys_reads_zero_indexed_contiguous_ids(names, expected):
    result = parse_names_keys(names, "data.yaml")

    assert result == expected
    assert list(result) == list(range(len(expected)))


@pytest.mark.parametrize(
    ("names", "expected_last", "missing", "unexpected"),
    [
        ({0: "a", 2: "c"}, 1, [1], [2]),
        ({1: "a", 2: "b"}, 1, [0], [2]),
        ({1: "a", 2: "b", 3: "c"}, 2, [0], [3]),
        ({"1": "a", "2": "b"}, 1, [0], [2]),
        ({-1: "a", 0: "b"}, 1, [1], [-1]),
        ({5: "a"}, 0, [0], [5]),
        # The message lists only the ids that differ, not every key.
        ({i: str(i) for i in range(1, 1001)}, 999, [0], [1000]),
    ],
    ids=[
        "gap",
        "one-based",
        "one-based-three",
        "one-based-strings",
        "negative",
        "single",
        "one-based-thousand",
    ],
)
def test_parse_names_keys_rejects_ids_that_are_not_zero_indexed_and_contiguous(
    tmp_path, names, expected_last, missing, unexpected
):
    yaml_path = tmp_path / "data.yaml"
    message = _contiguous_message(yaml_path, expected_last, missing, unexpected)

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        parse_names_keys(names, yaml_path)


@pytest.mark.parametrize(
    "key",
    [True, False, 1.0, 1.5, None, "a", "-1", "+1", "1.0", "1_0", "", " "],
    ids=[
        "true",
        "false",
        "float-whole",
        "float",
        "none",
        "word",
        "negative",
        "plus",
        "decimal-string",
        "underscore",
        "empty",
        "space",
    ],
)
def test_parse_names_keys_rejects_a_key_that_is_not_a_class_id(tmp_path, key):
    yaml_path = tmp_path / "data.yaml"
    message = (
        f"Dataset YAML {yaml_path} has 'names' key {key!r}, which is not a class "
        "id; class ids are zero-indexed, contiguous integers."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        parse_names_keys({key: "cat"}, yaml_path)


@pytest.mark.parametrize(
    ("names", "first", "second", "class_id"),
    [
        ({0: "a", "0": "b"}, 0, "0", 0),
        ({"0": "a", 0: "b"}, "0", 0, 0),
        ({0: "a", "1": "b", " 1": "c"}, "1", " 1", 1),
        ({"0": "a", "00": "b"}, "0", "00", 0),
    ],
    ids=["int-then-str", "str-then-int", "padded-duplicate", "leading-zero"],
)
def test_parse_names_keys_rejects_keys_that_name_the_same_class_id(
    tmp_path, names, first, second, class_id
):
    yaml_path = tmp_path / "data.yaml"
    message = (
        f"Dataset YAML {yaml_path} has 'names' keys {first!r} and {second!r}, "
        f"which are the same class id {class_id}; class ids are zero-indexed and "
        "contiguous."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        parse_names_keys(names, yaml_path)


@pytest.mark.skipif(
    not getattr(sys, "get_int_max_str_digits", lambda: 0)(),
    reason="this Python has no int-from-string digit limit",
)
def test_parse_names_keys_rejects_a_digit_string_past_the_int_digit_limit(tmp_path):
    key = "9" * (sys.get_int_max_str_digits() + 1)

    with pytest.raises(ValueError, match="which is not a class id"):
        parse_names_keys({key: "cat"}, tmp_path / "data.yaml")


@pytest.mark.parametrize("nc", [None, 2, 3])
@pytest.mark.parametrize(
    ("names_text", "message"),
    [
        ("{0: a, 2: c}", "not the class ids 0..1; class ids are zero-indexed"),
        ("{1: a, 2: b, 3: c}", "missing [0], unexpected [3]."),
        ("{true: a, 1: b}", "has 'names' key True, which is not a class id"),
        ("{yes: a}", "has 'names' key True, which is not a class id"),
        ("{0.0: a}", "has 'names' key 0.0, which is not a class id"),
        (
            "{0: a, '0': b}",
            "has 'names' keys 0 and '0', which are the same class id 0;",
        ),
    ],
    ids=["gap", "one-based", "bool", "yaml11-bool", "float", "collision"],
)
def test_load_data_config_rejects_names_keys_that_are_not_class_ids(
    tmp_path, names_text, message, nc
):
    # nc: 2 matches the number of names and nc: 3 does not; either way the
    # keys are reported, before the nc check, so the message never invites
    # the user to change nc.
    fields = {} if nc is None else {"nc": nc}
    yaml_path = _write_names_yaml(tmp_path, names_text, **fields)

    with pytest.raises(ValueError, match=re.escape(message)) as exc:
        load_data_config(str(yaml_path), autodownload=False)
    assert str(exc.value).startswith(f"Dataset YAML {yaml_path} has 'names' key")
    assert "nc=" not in str(exc.value)


@pytest.mark.parametrize("nc", [2, "2", None], ids=["int", "digit-string", "absent"])
@pytest.mark.parametrize(
    "names_text",
    ["{'0': cat, '1': dog}", "{'1': dog, 0: cat}", "{1: dog, 0: cat}"],
    ids=["strings", "mixed", "ints-reversed"],
)
def test_load_data_config_returns_names_keys_as_ints_in_id_order(
    tmp_path, names_text, nc
):
    fields = {} if nc is None else {"nc": nc}
    yaml_path = _write_names_yaml(tmp_path, names_text, **fields)

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["names"] == {0: "cat", 1: "dog"}
    assert list(config["names"]) == [0, 1]
    assert config.get("nc") == nc


@pytest.mark.parametrize("nc", [0, None])
def test_load_data_config_accepts_an_empty_names_mapping(tmp_path, nc):
    fields = {} if nc is None else {"nc": nc}
    yaml_path = _write_names_yaml(tmp_path, "{}", **fields)

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["names"] == {}
    assert config.get("nc") == nc


def test_load_data_config_rejects_nc_with_an_empty_names_mapping(tmp_path):
    yaml_path = _write_names_yaml(tmp_path, "{}", nc=1)

    with pytest.raises(ValueError, match="nc=1 but 'names' has 0;"):
        load_data_config(str(yaml_path), autodownload=False)


def test_load_data_config_keeps_normalized_names_for_single_cls(tmp_path):
    # Native COCO categories are mapped by name through _original_names.
    yaml_path = _write_names_yaml(tmp_path, "{'0': cat, '1': dog}", nc=2)

    config = load_data_config(str(yaml_path), autodownload=False, single_cls=True)

    assert config["names"] == {0: "object"}
    assert config["_original_names"] == {0: "cat", 1: "dog"}


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"nc": 3, "names": ["cat", "dog", "bird"]}, 3),
        ({"nc": 0, "names": []}, 0),
        ({"nc": 0}, 0),
        ({"nc": 5}, 5),
        ({"nc": "3"}, 3),
        ({"nc": " 2 "}, 2),
        ({"nc": 2.0}, 2),
        ({"nc": 2, "names": ["cat", "dog", "bird"]}, 2),
    ],
)
def test_resolve_dataset_nc_reads_an_explicit_nc(config, expected):
    result = resolve_dataset_nc(config, fallback=80)

    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize(
    "names",
    [["cat", "dog", "bird"], ("cat", "dog", "bird"), {0: "cat", 1: "dog", 2: "bird"}],
)
@pytest.mark.parametrize("nc", [{}, {"nc": None}], ids=["no-nc", "null-nc"])
def test_resolve_dataset_nc_counts_names_without_nc(names, nc):
    assert resolve_dataset_nc({**nc, "names": names}, fallback=80) == 3


@pytest.mark.parametrize("names", [[], {}])
def test_resolve_dataset_nc_counts_empty_names_as_zero(names):
    assert resolve_dataset_nc({"names": names}, fallback=80) == 0


@pytest.mark.parametrize(
    "config",
    [{}, {"nc": None}, {"names": None}, {"names": "abc"}, {"names": 3}],
)
def test_resolve_dataset_nc_falls_back_without_a_class_count(config):
    assert resolve_dataset_nc(config, fallback=80) == 80


@pytest.mark.parametrize("nc", ["two", True, -1, 2.5, "2.0"])
def test_resolve_dataset_nc_rejects_nc_with_the_loader_message(tmp_path, nc):
    yaml_path = tmp_path / "data.yaml"
    message = (
        f"Dataset YAML {yaml_path} declares nc={nc!r}, which is not a whole "
        "number of classes."
    )
    config = {"nc": nc, "yaml_file": str(yaml_path)}

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        resolve_dataset_nc(config, fallback=80)


@pytest.mark.parametrize(
    ("names_text", "fields", "expected"),
    [
        ("[cat, dog, bird]", {}, 3),
        ("[cat, dog, bird]", {"nc": None}, 3),
        ("{'0': cat, '1': dog, '2': bird}", {}, 3),
        ("[cat, dog, bird]", {"single_cls": True}, 1),
        ("[cat, dog, bird]", {"classes": [0, 2]}, 3),
        ("[cat, dog, bird]", {"nc": 3}, 3),
    ],
    ids=["names-only", "null-nc", "string-keys", "single-cls", "classes", "nc"],
)
def test_resolve_dataset_nc_reads_a_loaded_config(
    tmp_path, names_text, fields, expected
):
    fields = dict(fields)
    load_kwargs = {
        key: fields.pop(key) for key in ("single_cls", "classes") if key in fields
    }
    yaml_path = _write_names_yaml(tmp_path, names_text, **fields)

    config = load_data_config(str(yaml_path), autodownload=False, **load_kwargs)

    assert resolve_dataset_nc(config, fallback=80) == expected


def test_load_data_config_resolves_coco_annotation_paths(tmp_path):
    dataset_root = tmp_path / "dataset"
    (dataset_root / "annotations").mkdir(parents=True)
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root),
                "train": "images/train",
                "val": "images/val",
                "annotations": {
                    "train": "annotations/train.json",
                    "val": str(dataset_root / "annotations" / "valid.json"),
                },
                "names": ["marble"],
                "nc": 1,
            }
        )
    )

    config = load_data_config(str(yaml_path), autodownload=False)

    assert config["train_annotation_file"] == str(
        dataset_root / "annotations" / "train.json"
    )
    assert config["val_annotation_file"] == str(
        dataset_root / "annotations" / "valid.json"
    )


@pytest.mark.parametrize("split_value", [["images/a", "images/b"], "train.txt", "TRAIN.TXT"])
def test_coco_image_dir_requires_single_directory(split_value):
    with pytest.raises(ValueError, match="Native COCO JSON loading expects"):
        get_coco_image_dir({"train": split_value}, "train", "train2017")


def test_resolve_default_coco_image_dir_prefers_standard_images_layout(tmp_path):
    dataset_root = tmp_path / "dataset"
    (dataset_root / "images" / "train2017").mkdir(parents=True)

    assert (
        resolve_default_coco_image_dir(
            dataset_root,
            "train",
            "instances_train2017.json",
        )
        == "images/train2017"
    )
    assert (
        resolve_default_coco_image_dir(
            dataset_root,
            "val",
            "instances_val2017.json",
        )
        == "val2017"
    )


@pytest.mark.parametrize(
    ("image_path", "expected_label"),
    [
        (
            PurePosixPath("/home/user/dataset/images/train/sample.jpg"),
            "/home/user/dataset/labels/train/sample.txt",
        ),
        (
            PurePosixPath("/Users/user/dataset/images/val/sample.jpg"),
            "/Users/user/dataset/labels/val/sample.txt",
        ),
        (
            PureWindowsPath(r"C:\Users\user\dataset\images\test\sample.jpg"),
            r"C:\Users\user\dataset\labels\test\sample.txt",
        ),
    ],
)
def test_img2label_paths_handles_platform_path_styles(image_path, expected_label):
    labels = img2label_paths([image_path])

    assert str(labels[0]).replace("\\", "/") == expected_label.replace("\\", "/")


@pytest.mark.parametrize(
    ("image_path", "expected_label"),
    [
        ("/d/images/ds/images/val/a.png", "/d/images/ds/labels/val/a.txt"),
        ("/d/images/ds/images/a.png", "/d/images/ds/labels/a.txt"),
        ("images/train/a.png", "labels/train/a.txt"),
        ("/d/images_v2/train/a.png", "/d/images_v2/train/a.txt"),
        ("/d/images/train/images_0001.png", "/d/labels/train/images_0001.txt"),
    ],
)
def test_img2label_paths_replaces_only_the_last_images_directory(
    image_path, expected_label
):
    assert img2label_paths([Path(image_path)]) == [Path(expected_label)]


def test_labels_found_when_dataset_is_under_an_images_directory(tmp_path):
    root = tmp_path / "images" / "ds"
    for name in ("images", "labels"):
        (root / name / "train").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(root / "images" / "train" / "a.png")
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/train\n"
        "names: [thing]\n"
    )

    config = load_data_config(str(yaml_path))
    dataset = YOLODataset(
        img_files=config["train_img_files"],
        label_files=config["train_label_files"],
        img_size=(64, 64),
    )

    assert len(dataset.annotations[0][0]) == 1


@pytest.mark.parametrize(
    ("image_path", "expected"),
    [
        ("images/train/a.png", "masks/train/a.png"),
        (
            "/d/images_projects/city/images/train/a.png",
            "/d/images_projects/city/masks/train/a.png",
        ),
        ("/d/images/train/images_0001.png", "/d/masks/train/images_0001.png"),
        ("/d/images/ds/images/val/a.png", "/d/images/ds/masks/val/a.png"),
        ("/d/images_v2/train/a.png", "/d/images_v2/train/a.png"),
        ("/d/val/images", "/d/val/images"),
    ],
)
def test_replace_images_dir_swaps_only_the_last_images_directory(image_path, expected):
    assert replace_images_dir(image_path, "masks") == Path(expected)
    assert replace_images_dir(Path(image_path), "masks") == Path(expected)


def test_replace_images_dir_keeps_the_path_type():
    windows = replace_images_dir(PureWindowsPath(r"C:\d\images\val\a.png"), "masks")
    posix = replace_images_dir(PurePosixPath("/d/images/val/a.png"), "masks")

    assert type(windows) is PureWindowsPath
    assert windows == PureWindowsPath(r"C:\d\masks\val\a.png")
    assert type(posix) is PurePosixPath
    assert posix == PurePosixPath("/d/masks/val/a.png")


def test_is_same_file_matches_equal_paths_and_aliases_only(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    other = tmp_path / "b.png"
    other.write_bytes(b"x")
    hardlink = tmp_path / "link.png"
    os.link(image, hardlink)

    assert is_same_file(image, image)
    assert is_same_file(tmp_path / "missing.png", tmp_path / "missing.png")
    assert is_same_file(image, hardlink)
    assert not is_same_file(image, other)
    assert not is_same_file(image, tmp_path / "missing.png")


def test_is_same_file_matches_a_case_alias_on_case_insensitive_file_systems(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    alias = tmp_path / "a.PNG"
    if not alias.exists():
        pytest.skip("case-sensitive file system")

    assert is_same_file(image, alias)


def test_reject_self_target_raises_only_for_the_image_itself(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    target = tmp_path / "masks" / "a.png"

    assert reject_self_target(image, target, "masks") == target
    with pytest.raises(FileNotFoundError, match="resolves to the image itself"):
        reject_self_target(image, image, "masks")


def _img2flow_paths(img_paths):
    return [img2flow_path(path) for path in img_paths]


@pytest.mark.parametrize(
    ("mapper", "target_dir", "extension"),
    [
        (img2mask_paths, "masks", ".png"),
        (img2depth_paths, "depths", ".png"),
        (img2edge_paths, "edges", ".png"),
        (img2normal_paths, "normals", ".png"),
        (_img2flow_paths, "flows", ".flo"),
    ],
)
@pytest.mark.parametrize(
    ("image", "target"),
    [
        (
            "images_projects/city/images/train/a.jpg",
            "images_projects/city/{dir}/train/a{ext}",
        ),
        ("images/train/images_0001.jpg", "{dir}/train/images_0001{ext}"),
        ("images/ds/images/val/a.jpg", "images/ds/{dir}/val/a{ext}"),
        ("images_v2/train/a.jpg", "images_v2/train/a{ext}"),
    ],
)
def test_dense_target_mappers_replace_only_the_last_images_directory(
    tmp_path, monkeypatch, mapper, target_dir, extension, image, target
):
    monkeypatch.chdir(tmp_path)
    expected = target.format(dir=target_dir, ext=extension)

    assert mapper([tmp_path / image]) == [tmp_path / expected]
    assert mapper([Path(image)]) == [Path(expected)]


@pytest.mark.parametrize("mapper", [img2edge_mask_paths, img2normal_mask_paths])
@pytest.mark.parametrize(
    ("image", "mask"),
    [
        (
            "images_projects/city/images/val/a.png",
            "images_projects/city/masks/val/a.png",
        ),
        ("images/val/images_0001.png", "masks/val/images_0001.png"),
        ("images/ds/images/val/a.png", "images/ds/masks/val/a.png"),
    ],
)
def test_validity_mask_mappers_pair_masks_under_the_last_images_directory(
    tmp_path, mapper, image, mask
):
    for relative in (image, mask):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (4, 4)).save(tmp_path / relative)

    assert mapper([tmp_path / image]) == [tmp_path / mask]


def test_get_img_files_txt_keeps_existing_and_unmaterialized_entries(tmp_path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (16, 16), color="white").save(image_path)
    missing_path = tmp_path / "later.jpg"
    txt_path = tmp_path / "images.txt"
    txt_path.write_text(f"{image_path.name}\n{missing_path.name}\nnotes.txt\n")

    assert get_img_files(txt_path) == [missing_path, image_path]


def test_get_img_files_names_a_missing_directory(tmp_path):
    from libreyolo.data.utils import get_img_files

    with pytest.raises(FileNotFoundError, match="Image directory not found"):
        get_img_files(tmp_path / "datasets" / "coco5000" / "images" / "train")
    with pytest.raises(ValueError, match="Unsupported path format"):
        (tmp_path / "notes.md").write_text("x")
        get_img_files(tmp_path / "notes.md")



def _make_split_dataset(root: Path) -> None:
    for split in ("train", "valid"):
        img_dir = root / split / "images"
        lbl_dir = root / split / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(img_dir / "a.jpg")
        (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")


@pytest.fixture
def fake_datasets_dir(tmp_path, monkeypatch):
    """A populated ~/datasets and a CWD elsewhere, like a real user machine."""
    import libreyolo.data.utils as data_utils

    home = tmp_path / "home"
    datasets_dir = home / "datasets"
    (datasets_dir / "other" / "train" / "images").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(data_utils, "DATASETS_DIR", datasets_dir)
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return datasets_dir


@pytest.mark.parametrize("rel", [".", "./"])
def test_path_dot_resolves_to_yaml_folder(tmp_path, fake_datasets_dir, rel):
    ds = tmp_path / "hf_cache" / "cells-uyemf"
    _make_split_dataset(ds)
    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        f"path: {rel}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: [cell]\n"
    )

    cfg = load_data_config(str(yaml_path), autodownload=False)

    assert Path(cfg["path"]) == ds.resolve()
    assert len(cfg["train_img_files"]) == 1
    assert len(cfg["val_img_files"]) == 1


def test_path_subfolder_resolves_to_yaml_folder(tmp_path, fake_datasets_dir):
    ds = tmp_path / "proj"
    _make_split_dataset(ds / "sub")
    yaml_path = ds / "data.yaml"
    yaml_path.write_text("path: ./sub\ntrain: train/images\nval: valid/images\nnames: [cell]\n")

    cfg = load_data_config(str(yaml_path), autodownload=False)

    assert Path(cfg["path"]) == (ds / "sub").resolve()
    assert len(cfg["train_img_files"]) == 1


def test_named_path_still_falls_back_to_datasets_dir(tmp_path, fake_datasets_dir):
    _make_split_dataset(fake_datasets_dir / "mine")
    yaml_path = tmp_path / "mine.yaml"
    yaml_path.write_text("path: mine\ntrain: train/images\nval: valid/images\nnames: [x]\n")

    cfg = load_data_config(str(yaml_path), autodownload=False)

    assert Path(cfg["path"]) == fake_datasets_dir / "mine"
    assert len(cfg["train_img_files"]) == 1


def test_builtin_yaml_path_points_into_datasets_dir(fake_datasets_dir):
    cfg = load_data_config("coco8.yaml", autodownload=False)
    assert Path(cfg["path"]) == fake_datasets_dir / "coco8"


def test_zero_images_warning_names_resolved_path(tmp_path, fake_datasets_dir, caplog):
    ds = tmp_path / "empty"
    (ds / "train" / "images").mkdir(parents=True)
    yaml_path = ds / "data.yaml"
    yaml_path.write_text("path: .\ntrain: train/images\nnames: [x]\n")

    with caplog.at_level("WARNING"):
        load_data_config(str(yaml_path), autodownload=False)

    expected = str(ds.resolve() / "train" / "images")
    assert any("No images found" in r.getMessage() and expected in r.getMessage()
               for r in caplog.records)


def test_zip_download_never_deletes_existing_dest(tmp_path, monkeypatch):
    """A ZIP whose single root folder has another name must not wipe dest."""
    import zipfile

    import libreyolo.data.utils as data_utils

    src_zip = tmp_path / "ds.zip"
    with zipfile.ZipFile(src_zip, "w") as zf:
        zf.writestr("other-name/train/images/a.jpg", b"x")
        zf.writestr("other-name/data.yaml", b"from zip")

    def fake_download(url, dest, chunk_size=8192):
        dest.write_bytes(src_zip.read_bytes())

    monkeypatch.setattr(data_utils, "_download_file", fake_download)

    project = tmp_path / "parent" / "project"
    project.mkdir(parents=True)
    (project / "data.yaml").write_text("mine")
    (project / "notes.txt").write_text("keep me")
    sibling = tmp_path / "parent" / "other-name"
    sibling.mkdir()
    (sibling / "untouched.txt").write_text("sibling")

    data_utils._download_and_extract_zip("https://example.invalid/ds.zip", project)

    assert (project / "notes.txt").read_text() == "keep me"
    assert (project / "data.yaml").read_text() == "mine"  # not overwritten
    assert (project / "train" / "images" / "a.jpg").exists()
    assert (sibling / "untouched.txt").read_text() == "sibling"
    assert not list((tmp_path / "parent").glob(".libreyolo-extract-*"))


def test_zero_images_warning_includes_search_error(tmp_path, fake_datasets_dir, caplog):
    ds = tmp_path / "partial"
    _make_split_dataset(ds)
    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        "path: .\ntrain: [train/images, train/missing]\nval: valid/images\nnames: [x]\n"
    )

    with caplog.at_level("WARNING"):
        load_data_config(str(yaml_path), autodownload=False)

    msgs = [r.getMessage() for r in caplog.records if "No images found" in r.getMessage()]
    assert msgs and "missing" in msgs[0]


def _fake_zip_download(monkeypatch, tmp_path, entries):
    import zipfile

    import libreyolo.data.utils as data_utils

    src_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(src_zip, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)

    def fake_download(url, dest, chunk_size=8192):
        dest.write_bytes(src_zip.read_bytes())

    monkeypatch.setattr(data_utils, "_download_file", fake_download)
    return data_utils


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_zip_download_does_not_follow_symlinks_out_of_dest(tmp_path, monkeypatch):
    data_utils = _fake_zip_download(
        monkeypatch, tmp_path, {"bundle/assets/payload.txt": b"x", "bundle/ok.txt": b"y"}
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    project = tmp_path / "parent" / "project"
    project.mkdir(parents=True)
    (project / "assets").symlink_to(outside, target_is_directory=True)

    data_utils._download_and_extract_zip("https://example.invalid/evil.zip", project)

    assert not (outside / "payload.txt").exists()
    assert (project / "ok.txt").exists()


def test_zip_download_rejects_parent_dir_root(tmp_path, monkeypatch):
    data_utils = _fake_zip_download(monkeypatch, tmp_path, {"../payload.txt": b"x"})
    parent = tmp_path / "parent"
    project = parent / "project"
    project.mkdir(parents=True)
    neighbour = parent / "neighbour.txt"
    neighbour.write_text("stay here")

    data_utils._download_and_extract_zip("https://example.invalid/evil.zip", project)

    assert neighbour.read_text() == "stay here"
    assert not (project / "neighbour.txt").exists()
    assert not list(parent.glob(".libreyolo-extract-*"))


def test_zip_without_a_single_root_never_overwrites_dest(tmp_path, monkeypatch):
    """Several top-level entries merge into dest like a single-root archive."""
    data_utils = _fake_zip_download(
        monkeypatch,
        tmp_path,
        {"data.yaml": b"from zip", "train/images/a.jpg": b"x", "valid/images/b.jpg": b"y"},
    )
    project = tmp_path / "parent" / "project"
    project.mkdir(parents=True)
    (project / "data.yaml").write_text("mine")

    data_utils._download_and_extract_zip("https://example.invalid/evil.zip", project)

    assert (project / "data.yaml").read_text() == "mine"
    assert (project / "train" / "images" / "a.jpg").exists()
    assert (project / "valid" / "images" / "b.jpg").exists()
    assert not list(project.glob(".libreyolo-extract-*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_zip_download_needs_only_dest_to_be_writable(tmp_path, monkeypatch):
    data_utils = _fake_zip_download(monkeypatch, tmp_path, {"a.txt": b"x", "b/c.txt": b"y"})
    parent = tmp_path / "parent"
    project = parent / "project"
    project.mkdir(parents=True)
    parent.chmod(0o555)
    try:
        data_utils._download_and_extract_zip("https://example.invalid/evil.zip", project)
    finally:
        parent.chmod(0o755)
    assert (project / "a.txt").exists() and (project / "b" / "c.txt").exists()
    assert not list(project.glob(".libreyolo-extract-*"))
