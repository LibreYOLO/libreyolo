"""Label-content (labels.*) and class-balance (balance.*) checks."""

import pytest

from libreyolo.doctor.runner import diagnose

from .conftest import finding_ids, findings_for

pytestmark = pytest.mark.unit


def run_fast(ds, **kwargs):
    return diagnose(str(ds.yaml_path), fast=True, progress=False, **kwargs)


def clean(ds):
    ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    ds.sample("train", "b.jpg", boxes="0 0.4 0.4 0.2 0.2\n1 0.7 0.7 0.1 0.1\n")
    ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")


class TestLabelChecks:
    def test_clean_dataset_has_no_label_errors(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        report = run_fast(ds)
        assert not report.errors

    def test_polygon_minority_is_info_not_error(self, make_dataset):
        # A few segmentation-style rows train fine (polygon -> box extent),
        # so doctor must not fail the dataset; it informs instead.
        ds = make_dataset()
        clean(ds)
        ds.label(
            "train",
            "a.txt",
            "0 0.5 0.5 0.2 0.2\n1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n",
        )
        report = run_fast(ds)
        assert "labels.syntax" not in finding_ids(report)
        (f,) = findings_for(report, "labels.polygon_line")
        assert f.count == 1 and f.severity.value == "info"
        assert not report.errors

    def test_syntax(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.2 0.2\n0 0.5 oops 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.syntax")
        assert f.count == 1 and f.severity.value == "error"

    @pytest.mark.parametrize(
        "row",
        [
            pytest.param("0 0.5 0.5 0.2 0.2 0.87", id="box-plus-confidence"),
            pytest.param("0 0.10 0.10 0.90 0.10 0.90 0.90 0.10", id="7-coordinates"),
            pytest.param("0 0.10 0.10 0.90 0.10 0.90", id="5-coordinates"),
        ],
    )
    def test_malformed_polygon_is_syntax_error(self, make_dataset, row):
        # Training drops >5-field rows without a valid polygon, so doctor
        # must report them, not count them as polygons or boxes. The 5-field
        # box and the 3-vertex polygon next to it are positive controls.
        ds = make_dataset()
        clean(ds)
        ds.label(
            "train",
            "a.txt",
            f"0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.8 0.2 0.5 0.8\n{row}\n",
        )
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.syntax")
        assert f.count == 1 and f.severity.value == "error"
        (poly,) = findings_for(report, "labels.polygon_line")
        assert poly.count == 1
        assert "labels.degenerate_box" not in finding_ids(report)
        assert report.stats["splits"]["train"]["instances"] == 4
        assert {e.check_id for e in report.errors} == {"labels.syntax"}
        assert report.exit_code() == 1

    def test_only_confidence_rows_leave_no_instances(self, make_dataset):
        ds = make_dataset()
        rows = "0 0.5 0.5 0.2 0.2 0.87\n1 0.3 0.3 0.1 0.1 0.65\n"
        ds.sample("train", "a.jpg", boxes=rows)
        ds.sample("train", "b.jpg", boxes=rows)
        ds.sample("val", "c.jpg", boxes=rows)
        report = run_fast(ds)
        assert {e.check_id for e in report.errors} == {"labels.syntax"}
        assert report.exit_code() == 1
        assert {s: v["instances"] for s, v in report.stats["splits"].items()} == {
            "train": 0,
            "val": 0,
        }
        assert sum(f.count for f in findings_for(report, "labels.syntax")) == 6
        assert "labels.polygon_line" not in finding_ids(report)

    def test_class_out_of_range(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "5 0.5 0.5 0.2 0.2\n-1 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.class_out_of_range")
        assert f.count == 2

    def test_class_out_of_range_with_digit_string_nc(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.set_yaml(nc="2")
        ds.label("train", "a.txt", "2 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.class_out_of_range")
        assert f.count == 1 and "[0, 2)" in f.message

    def test_class_out_of_range_uses_names_when_nc_is_invalid(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.set_yaml(nc="two")
        ds.label("train", "a.txt", "2 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.class_out_of_range")
        assert f.count == 1 and "[0, 2)" in f.message
        assert "config.invalid_nc" in finding_ids(report)
        assert "config.nc_names_mismatch" not in finding_ids(report)

    def test_pixel_coords_flagged(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 320 240 100 80\n")
        report = run_fast(ds)
        errors = [
            f
            for f in findings_for(report, "labels.coords_out_of_range")
            if f.severity.value == "error"
        ]
        assert errors and "pixel" in errors[0].message

    def test_box_spill_is_warning(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.95 0.5 0.2 0.2\n")
        report = run_fast(ds)
        warnings = [
            f
            for f in findings_for(report, "labels.coords_out_of_range")
            if f.severity.value == "warning"
        ]
        assert warnings and warnings[0].count == 1

    def test_degenerate_box(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.0 0.2\n")
        report = run_fast(ds)
        assert "labels.degenerate_box" in finding_ids(report)

    def test_tiny_object(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        # 0.001 * 640 = 0.64 px on the short side.
        ds.label("train", "a.txt", "0 0.5 0.5 0.001 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.tiny_object")
        assert f.count == 1

    def test_huge_box(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.99 0.99\n")
        report = run_fast(ds)
        assert "labels.huge_box" in finding_ids(report)

    def test_extreme_aspect(self, make_dataset):
        # In fast mode (no image dims) the threshold is doubled to absorb
        # image-aspect uncertainty, so use a 180:1 sliver.
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.9 0.005\n")
        report = run_fast(ds)
        assert "labels.extreme_aspect" in finding_ids(report)

    def test_extreme_aspect_exact_with_image_dims(self, make_dataset):
        # With the decode pass, pixel dims make a 90:1 sliver detectable.
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.9 0.01\n")
        report = diagnose(str(ds.yaml_path), progress=False)
        assert "labels.extreme_aspect" in finding_ids(report)

    def test_duplicate_box(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.label("train", "a.txt", "0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.duplicate_box")
        assert f.count == 1

    def test_identical_files(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        for i in range(6):
            ds.sample("train", f"copy{i}.jpg", boxes="1 0.4 0.4 0.3 0.3\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.identical_files")
        assert f.count == 6


class TestBalanceChecks:
    def test_zero_and_few_instances(self, make_dataset):
        ds = make_dataset(nc=3, names=["cat", "dog", "bird"])
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n" * 3)
        ds.sample("train", "b.jpg", boxes="1 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (zero,) = findings_for(report, "balance.class_zero_instances")
        assert "bird" in zero.message
        (few,) = findings_for(report, "balance.class_few_instances")
        assert "dog" in few.message

    @pytest.mark.parametrize("nc", ["3", True])
    def test_zero_instances_with_string_or_invalid_nc(self, make_dataset, nc):
        # A digit string is read as the count; an invalid nc falls back to
        # the number of names. Either way the check keeps running.
        ds = make_dataset(nc=3, names=["cat", "dog", "bird"])
        ds.set_yaml(nc=nc)
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (zero,) = findings_for(report, "balance.class_zero_instances")
        assert "bird" in zero.message

    @pytest.mark.parametrize(
        ("nc", "names", "expected"),
        [
            # A large nc next to few names lists only the names (#1139).
            ("1000", ["cat", "dog"], ["dog"]),
            (1000, ["cat", "dog"], ["dog"]),
            # Negative ids and ids without a name are not listed.
            (3, {-1: "neg", 0: "cat", 1: "dog"}, ["dog"]),
            (3, {0: "cat", 2: "bird"}, ["bird"]),
            # Names past nc are not listed either.
            (2, ["cat", "dog", "bird"], ["dog"]),
        ],
        ids=["string-nc", "int-nc", "negative-id", "gap", "names-past-nc"],
    )
    def test_zero_instances_lists_only_named_classes(
        self, make_dataset, nc, names, expected
    ):
        ds = make_dataset()
        ds.set_yaml(nc=nc, names=names)
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (zero,) = findings_for(report, "balance.class_zero_instances")
        assert zero.count == len(expected)
        assert zero.details == {"classes": expected}

    def test_zero_instances_sorted_and_truncated(self, make_dataset):
        # Written by hand: yaml.safe_dump would sort the names keys.
        ds = make_dataset()
        keys = (11, 3, 0, 10, 2, 1, 4, 5, 6, 7, 8, 9)
        names = ", ".join(f"{i}: a{i}" for i in keys)
        ds.yaml_path.write_text(
            f"path: {ds.root.as_posix()}\ntrain: images/train\nval: images/val\n"
            f"nc: '1000'\nnames: {{{names}}}\n"
        )
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        (zero,) = findings_for(run_fast(ds), "balance.class_zero_instances")
        assert zero.count == 11
        assert zero.details == {"classes": [f"a{i}" for i in range(1, 12)]}
        assert "a10..." in zero.message
        assert "a11" not in zero.message

    def test_zero_instances_skipped_without_names(self, make_dataset):
        # config.missing_names already reports a YAML without names (#1139).
        ds = make_dataset(nc=3, names=["cat", "dog", "bird"])
        ds.set_yaml(names=None)
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        assert "config.missing_names" in finding_ids(report)
        assert not findings_for(report, "balance.class_zero_instances")

    def test_imbalance_warns_past_ratio(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n" * 150)
        ds.sample("train", "b.jpg", boxes="1 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "balance.imbalance")
        assert f.severity.value == "warning"

    def test_split_coverage(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "b.jpg", boxes="1 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        messages = [f.message for f in findings_for(report, "balance.split_coverage")]
        assert any("in val but never in train" in m for m in messages)
        assert any("in train but never in val" in m for m in messages)

    def test_background_ratio_warns(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg")
        for i in range(3):
            ds.image("train", f"bg{i}.jpg")
        ds.sample("val", "c.jpg")
        report = run_fast(ds)
        train_findings = [
            f
            for f in findings_for(report, "balance.background_ratio")
            if f.split == "train"
        ]
        assert train_findings and train_findings[0].severity.value == "warning"

    def test_background_ratio_info_when_low(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        ds.image("train", "bg.jpg")  # one background image: low but non-zero
        report = run_fast(ds)
        train_findings = [
            f
            for f in findings_for(report, "balance.background_ratio")
            if f.split == "train"
        ]
        assert train_findings and train_findings[0].severity.value == "info"

    def test_background_ratio_silent_at_zero(self, make_dataset):
        ds = make_dataset()
        clean(ds)
        report = run_fast(ds)
        assert "balance.background_ratio" not in finding_ids(report)

    def test_imbalance_silent_when_balanced(self, make_dataset):
        ds = make_dataset()
        clean(ds)  # cat:dog is 1:1
        report = run_fast(ds)
        assert "balance.imbalance" not in finding_ids(report)

    def test_split_skew(self, make_dataset):
        ds = make_dataset()
        ds.sample("train", "a.jpg", boxes="0 0.5 0.5 0.2 0.2\n" * 9)
        ds.sample("train", "b.jpg", boxes="1 0.5 0.5 0.2 0.2\n")
        ds.sample("val", "c.jpg", boxes="0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "balance.split_skew")
        assert f.severity.value == "info" and "cat" in f.message

    def test_crowded_image(self, make_dataset):
        ds = make_dataset()
        for i in range(100):
            ds.sample("train", f"t{i}.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        ds.sample("train", "crowd.jpg", boxes="0 0.5 0.5 0.01 0.01\n" * 60)
        ds.sample("val", "v.jpg", boxes="0 0.5 0.5 0.2 0.2\n")
        report = run_fast(ds)
        (f,) = findings_for(report, "labels.crowded_image")
        assert f.count == 1 and "crowd" in str(f.paths[0])
