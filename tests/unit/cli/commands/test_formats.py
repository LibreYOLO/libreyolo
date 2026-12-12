"""`libreyolo formats --family` reports only precisions export() accepts."""

import json

import pytest
import typer
from typer.testing import CliRunner

from libreyolo.cli.commands.special import formats_cmd
from libreyolo.cli.parsing import KeyValueCommand

pytestmark = pytest.mark.unit


def _formats(*args):
    application = typer.Typer()
    application.command("formats", cls=KeyValueCommand)(formats_cmd)
    result = CliRunner().invoke(application, [*args, "--json"])
    assert result.exit_code == 0, result.output
    return {row["name"]: row for row in json.loads(result.stdout)["formats"]}


def test_gtr_reports_fp32_only():
    rows = _formats("--family", "gtr", "--task", "semantic")
    assert rows["onnx"]["tier"] == "available"
    assert (rows["onnx"]["fp16"], rows["onnx"]["int8"]) == (False, False)


def test_blocked_rows_report_no_precision():
    rows = _formats("--family", "gtr", "--task", "semantic")
    assert rows["openvino"]["tier"] == "blocked"
    assert (rows["openvino"]["fp16"], rows["openvino"]["int8"]) == (False, False)


def test_onnx_int8_follows_the_exporter_gate():
    assert _formats("--family", "yolo9", "--task", "detect")["onnx"]["int8"] is True
    assert _formats("--family", "yolox", "--task", "detect")["onnx"]["int8"] is False


def test_without_family_rows_describe_the_format():
    rows = _formats()
    assert (rows["onnx"]["fp16"], rows["onnx"]["int8"]) == (True, True)


def test_qnn_targets_follow_chip_and_model_precision():
    targets = _formats("--family", "yolo9")["qnn"]["targets"]
    assert targets["qcs6490"]["w8a16"] and not targets["qcs6490"]["fp16"]
    assert targets["79"]["fp16"] and targets["79"]["w8a16"]
    pose = _formats("--family", "yolonas", "--task", "pose")["qnn"]["targets"]
    assert not pose["qcs6490"]["w8a16"] and pose["79"]["w8a16"]
    fp16 = _formats("--family", "gtr")["qnn"]["targets"]
    assert fp16["79"]["fp16"] and not fp16["79"]["w8a16"]


def test_formats_exposes_physical_rb3_limit_without_transformers(monkeypatch):
    monkeypatch.setattr("libreyolo.models.inventory.collect_model_inventory", lambda: {})
    targets = _formats("--family", "rfdetr")["qnn"]["targets"]
    assert "QNN_COMMON_ERROR_MEM_ALLOC" in targets["qcs6490"]["w8a16_limits_by_size"]["n"]
    assert "w8a16_limits_by_size" not in targets["79"]


def test_w8a8_sizes_are_distinct_from_w8a16_support():
    assert _formats("--family", "yolo9")["qnn"]["targets"]["79"]["w8a8_size"] == "t"
    assert _formats("--family", "yolonas")["qnn"]["targets"]["79"]["w8a8_size"] == "s"
    assert _formats("--family", "rfdetr")["qnn"]["targets"]["79"]["w8a8_size"] == "n"
    assert (
        _formats("--family", "rfdetr", "--task", "segment")["qnn"]["targets"]["79"][
            "w8a8_size"
        ]
        is None
    )


@pytest.mark.parametrize(
    "family,sizes",
    [
        ("yolo9", ["t", "s", "m", "c"]),
        ("yolo9_e2e", ["t", "s", "m", "c"]),
        ("picodet", ["l"]),
        ("ppyoloe", ["s"]),
        ("yolo9_p2", []),
    ],
)
def test_qnn_formats_lists_all_w8a8_sizes(family, sizes):
    targets = _formats("--family", family)["qnn"]["targets"]
    for chip in ("79", "qcs6490"):
        assert targets[chip]["w8a8_sizes"] == sizes
        assert targets[chip]["w8a8_size"] == (sizes[0] if sizes else None)


def test_qnn_formats_prints_every_w8a8_size():
    application = typer.Typer()
    application.command("formats", cls=KeyValueCommand)(formats_cmd)
    result = CliRunner().invoke(application, ["--family", "yolo9"])
    assert result.exit_code == 0, result.output
    assert "W8A8 (sizes t, s, m, c, opt-in)" in result.stdout
