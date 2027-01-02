"""YAML (config.*) and file-layout (files.*) checks."""

import pytest

from libreyolo.data.utils import load_data_config
from libreyolo.doctor.runner import diagnose

from .conftest import finding_ids, findings_for

pytestmark = pytest.mark.unit


def run_fast(ds, **kwargs):
    return diagnose(str(ds.yaml_path), fast=True, progress=False, **kwargs)


class TestConfigChecks:
    def test_nc_names_mismatch(self, make_dataset):
        ds = make_dataset(nc=5, names=["cat", "dog"])
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        report = run_fast(ds)
        assert "config.nc_names_mismatch" in finding_ids(report)

    def test_missing_val_split_warns(self, make_dataset, tmp_path):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        import yaml as yaml_mod

        config = yaml_mod.safe_load(ds.yaml_path.read_text())
        del config["val"]
        ds.yaml_path.write_text(yaml_mod.safe_dump(config))
        report = run_fast(ds)
        findings = findings_for(report, "config.missing_split")
        assert findings and findings[0].severity.value == "warning"

    def test_path_not_found(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.set_yaml(val="images/nonexistent")
        report = run_fast(ds)
        findings = findings_for(report, "config.path_not_found")
        assert findings and findings[0].split == "val"

    def test_duplicate_names(self, make_dataset):
        ds = make_dataset(nc=2, names=["cat", "cat"])
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        report = run_fast(ds)
        assert "config.duplicate_names" in finding_ids(report)

    def test_nc_as_float_still_checked(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc=5.0)  # YAML floats must not bypass the mismatch check
        report = run_fast(ds)
        assert "config.nc_names_mismatch" in finding_ids(report)

    def test_list_split_with_empty_dir(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        (ds.root / "images" / "train_extra").mkdir()
        ds.set_yaml(train=["images/train", "images/train_extra"])
        report = run_fast(ds)
        findings = [
            f
            for f in findings_for(report, "config.path_not_found")
            if f.split == "train"
        ]
        assert findings and "no images" in findings[0].message


CLASS_FINDINGS = {
    "config.names_not_contiguous",
    "config.invalid_nc",
    "config.nc_names_mismatch",
}


def loader_class_finding(yaml_path) -> str | None:
    """The finding Doctor owes for the class error load_data_config raises."""
    try:
        load_data_config(str(yaml_path), autodownload=False)
    except ValueError as exc:
        if "has 'names' key" in str(exc):
            return "config.names_not_contiguous"
        if "not a whole number of classes" in str(exc):
            return "config.invalid_nc"
        if "nc must equal the number of names" in str(exc):
            return "config.nc_names_mismatch"
        raise
    return None


class TestNcParsing:
    """Doctor reads nc with the loader's rule (parse_nc)."""

    @pytest.mark.parametrize(
        "nc",
        [None, 2, 2.0, "2", " 2 ", 3, "3", 1.5, True, "two", [2], -2, -2.0]
        + [float("inf"), float("nan")],
    )
    def test_nc_findings_match_the_loader(self, make_dataset, nc):
        ds = make_dataset(names=["cat", "dog"])
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc=nc)
        expected = loader_class_finding(ds.yaml_path)

        report = run_fast(ds)

        assert finding_ids(report) & CLASS_FINDINGS == ({expected} - {None})

    def test_digit_string_mismatch_fails_the_gate(self, make_dataset):
        # The issue's CI-gate case: train rejects nc: '3' next to two names.
        ds = make_dataset(names=["a", "b"])
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc="3")
        report = run_fast(ds)
        (f,) = findings_for(report, "config.nc_names_mismatch")
        assert f.details == {"nc": 3, "names": 2}
        assert report.exit_code() == 1

    def test_invalid_nc_message_is_the_loader_message(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc="two")
        report = run_fast(ds)
        (f,) = findings_for(report, "config.invalid_nc")
        with pytest.raises(ValueError) as exc:
            load_data_config(str(ds.yaml_path), autodownload=False)
        assert f.message == str(exc.value)
        assert f.severity.value == "error" and report.exit_code() == 1

    @pytest.mark.parametrize(
        ("nc", "invalid"),
        [("two", True), (3, False), ("3", False)],
        ids=["str-two", "int-3", "str-3"],
    )
    def test_nc_without_names(self, make_dataset, nc, invalid):
        # Without names there is no count to compare. Doctor reports
        # config.missing_names, no count mismatch, and an invalid nc on top.
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc=nc, names=None)
        ids = finding_ids(run_fast(ds))
        assert "config.missing_names" in ids
        assert "config.nc_names_mismatch" not in ids
        assert ("config.invalid_nc" in ids) is invalid

    def test_empty_project_is_missing_names_not_an_nc_error(self, make_dataset):
        # Valid for the loader, but Doctor wants class names by design.
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(nc=0, names=[])
        assert loader_class_finding(ds.yaml_path) is None
        report = run_fast(ds)
        assert "config.missing_names" in finding_ids(report)
        assert not finding_ids(report) & CLASS_FINDINGS


class TestFileChecks:
    def test_missing_label_counted(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.image("train", "nolabel.jpg")
        ds.sample("val", "b.jpg")
        report = run_fast(ds)
        train_findings = [
            f for f in findings_for(report, "files.missing_label") if f.split == "train"
        ]
        assert train_findings and train_findings[0].count == 1

    def test_orphan_label(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.label("train", "ghost.txt", "0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "files.orphan_label")
        assert f.count == 1 and "ghost" in str(f.paths[0])

    def test_classes_txt_not_orphan(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.label("train", "classes.txt", "cat\ndog\n")
        report = run_fast(ds)
        assert "files.orphan_label" not in finding_ids(report)

    def test_unsupported_ext(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        (ds.root / "images" / "train" / "video.mp4").write_bytes(b"\x00")
        report = run_fast(ds)
        (f,) = findings_for(report, "files.unsupported_ext")
        assert f.count == 1

    def test_missing_image_in_txt_split(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        (ds.root / "train_list.txt").write_text(
            "images/train/a.jpg\nimages/train/deleted.jpg\n"
        )
        ds.set_yaml(train="train_list.txt")
        report = run_fast(ds)
        (f,) = findings_for(report, "files.missing_image")
        assert f.severity.value == "error" and f.count == 1
        assert "deleted" in str(f.paths[0])

    def test_missing_image_not_double_reported(self, make_dataset):
        # A missing listed image is files.missing_image's finding alone:
        # not a decode failure, not background, not a missing label.
        from libreyolo.doctor.runner import diagnose

        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        (ds.root / "train_list.txt").write_text(
            "images/train/a.jpg\nimages/train/deleted.jpg\n"
        )
        ds.set_yaml(train="train_list.txt")
        report = diagnose(str(ds.yaml_path), progress=False)
        assert "files.missing_image" in finding_ids(report)
        assert "images.corrupt" not in finding_ids(report)
        train_missing_label = [
            f for f in findings_for(report, "files.missing_label") if f.split == "train"
        ]
        assert not train_missing_label

    def test_missing_names(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        ds.set_yaml(names=[])
        report = run_fast(ds)
        assert "config.missing_names" in finding_ids(report)

    def test_txt_split_with_no_images(self, make_dataset):
        # An existing list file that resolves to zero images must not pass.
        ds = make_dataset()
        ds.sample("val", "b.jpg")
        (ds.root / "train_list.txt").write_text("# nothing here\n")
        ds.set_yaml(train="train_list.txt")
        report = run_fast(ds)
        findings = [
            f
            for f in findings_for(report, "config.path_not_found")
            if f.split == "train"
        ]
        assert findings and "no images" in findings[0].message
        assert report.exit_code() == 1

    def test_no_orphans_when_splits_share_label_dir(self, make_dataset):
        # txt-list splits can point into the same images/labels directories;
        # a label claimed by another split is not an orphan.
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("train", "b.jpg")
        (ds.root / "val_list.txt").write_text("images/train/a.jpg\n")
        ds.set_yaml(val="val_list.txt")
        report = run_fast(ds)
        assert "files.orphan_label" not in finding_ids(report)

    def test_case_collision(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.image("train", "a.png")  # same stem -> same label file
        ds.sample("val", "b.jpg")
        report = run_fast(ds)
        (f,) = findings_for(report, "files.case_collision")
        assert f.count == 1


def set_names_text(ds, names_text: str, **extra) -> None:
    """Write ``names`` as YAML text: safe_dump cannot write mixed key types."""
    ds.set_yaml(names=None, **extra)
    text = ds.yaml_path.read_text(encoding="utf-8")
    assert "names: null\n" in text
    ds.yaml_path.write_text(
        text.replace("names: null\n", f"names: {names_text}\n"), encoding="utf-8"
    )


class TestNamesKeys:
    """Doctor reads the raw names keys with the loader's rule (parse_names_keys)."""

    @pytest.mark.parametrize(
        "names_text",
        [
            "{0: a, 2: c}",
            "{1: a, 2: b}",
            "{true: a, 1: b}",
            "{a: x, 1: b}",
            "{0.0: a, 1: b}",
            "{0: a, '0': b}",
            "{'0': a, '1': b}",
            "{0: a, 1: b}",
            "{1: b, 0: a}",
            "[a, b]",
        ],
        ids=[
            "gap",
            "one-based",
            "bool",
            "word",
            "float",
            "collision",
            "digit-strings",
            "ints",
            "out-of-order",
            "list",
        ],
    )
    @pytest.mark.parametrize("nc", [None, 2, 3])
    def test_names_findings_match_the_loader(self, make_dataset, names_text, nc):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, names_text, nc=nc)
        expected = loader_class_finding(ds.yaml_path)

        report = run_fast(ds)

        assert finding_ids(report) & CLASS_FINDINGS == ({expected} - {None})

    def test_names_not_contiguous_message_is_the_loader_message(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{0: a, 2: c}", nc=2)
        report = run_fast(ds)
        (f,) = findings_for(report, "config.names_not_contiguous")
        with pytest.raises(ValueError) as exc:
            load_data_config(str(ds.yaml_path), autodownload=False)
        assert f.message == str(exc.value)
        assert "missing [1], unexpected [2]" in f.message
        assert f.severity.value == "error" and report.exit_code() == 1

    def test_names_not_contiguous_replaces_the_nc_mismatch(self, make_dataset):
        # The issue's case: nc: 3 next to {0: a, 2: c} must not suggest nc: 2.
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{0: a, 2: c}", nc=3)
        ids = finding_ids(run_fast(ds))
        assert "config.names_not_contiguous" in ids
        assert "config.nc_names_mismatch" not in ids

    def test_an_invalid_nc_is_still_reported_next_to_the_names_keys(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{0: a, 2: c}", nc="two")
        ids = finding_ids(run_fast(ds))
        assert {"config.names_not_contiguous", "config.invalid_nc"} <= ids
        assert "config.nc_names_mismatch" not in ids

    def test_keys_that_are_not_ints_are_reported_from_the_raw_names(self, make_dataset):
        # normalize_names drops these keys, leaving snap.names empty; the
        # names are there, so config.missing_names would mislead.
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{a: x, b: y}", nc=2)
        report = run_fast(ds)
        (f,) = findings_for(report, "config.names_not_contiguous")
        assert "has 'names' key 'a', which is not a class id" in f.message
        assert "config.missing_names" not in finding_ids(report)

    def test_an_empty_names_mapping_is_missing_names_not_a_keys_error(
        self, make_dataset
    ):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{}", nc=0)
        ids = finding_ids(run_fast(ds))
        assert "config.missing_names" in ids
        assert not ids & CLASS_FINDINGS

    def test_doctor_still_scans_labels_of_a_yaml_with_sparse_names(self, make_dataset):
        # The loader would stop at the keys; Doctor loads the YAML anyway and
        # still flags the class-2 row against the two names.
        ds = make_dataset()
        ds.sample("train", "a.jpg", boxes="2 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "b.jpg")
        set_names_text(ds, "{0: a, 2: c}", nc=2)
        ids = finding_ids(run_fast(ds))
        assert "config.names_not_contiguous" in ids
        assert "labels.class_out_of_range" in ids
