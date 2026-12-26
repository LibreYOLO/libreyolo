from __future__ import annotations

import json

import pytest
import typer
from typer.testing import CliRunner

from libreyolo.cli.parsing import KeyValueCommand

pytestmark = pytest.mark.unit
runner = CliRunner()


def _build_app() -> typer.Typer:
    from libreyolo.cli.commands import export

    app = typer.Typer(add_completion=False)
    app.command("export", cls=KeyValueCommand)(export.export_cmd)
    return app


def _parse_json_output(output: str) -> dict:
    for line in output.strip().splitlines():
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise ValueError(f"No JSON found in output:\n{output}")


class _LoadedModel:
    FAMILY = "yolo9"
    size = "t"
    INPUT_SIZES = {"t": 128}

    def __init__(self, output_path, captured):
        self.output_path = output_path
        self.captured = captured

    def _get_input_size(self):
        return 128

    def export(self, format, **kwargs):
        self.captured["format"] = format
        self.captured["kwargs"] = kwargs
        self.output_path.mkdir()
        return str(self.output_path)


def test_export_cli_allows_coreml_embedded_nms(monkeypatch, tmp_path):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _LoadedModel(
            tmp_path / "model.mlpackage", captured
        ),
    )

    result = runner.invoke(
        _build_app(),
        [
            "model=dummy.pt",
            "format=coreml",
            "nms=true",
            "conf=0.2",
            "iou=0.4",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    data = _parse_json_output(result.output)
    assert data["format"] == "coreml"
    assert captured["format"] == "coreml"
    assert captured["kwargs"]["nms"] is True
    assert captured["kwargs"]["conf"] == 0.2
    assert captured["kwargs"]["iou"] == 0.4
    assert "max_det" not in captured["kwargs"]


def test_export_cli_rejects_coreml_max_det(monkeypatch):
    from libreyolo.cli.commands import export

    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)

    result = runner.invoke(
        _build_app(),
        [
            "model=dummy.pt",
            "format=coreml",
            "nms=true",
            "max_det=12",
            "--json",
        ],
    )

    assert result.exit_code == 2
    data = _parse_json_output(result.output)
    assert data["error"] == "config_unsupported"
    assert "max_det is only supported for ONNX" in data["message"]


def test_export_cli_passes_rknn_target_and_verify(monkeypatch, tmp_path):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _LoadedModel(
            tmp_path / "model.rknn", captured
        ),
    )

    result = runner.invoke(
        _build_app(),
        [
            "model=dummy.pt",
            "format=rknn",
            "name=rk3588",
            "verify=true",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    data = _parse_json_output(result.output)
    assert captured["format"] == "rknn"
    assert captured["kwargs"]["name"] == "rk3588"
    assert captured["kwargs"]["verify"] is True
    assert data["target"] == "rk3588"
    assert data["verified"] is True


@pytest.mark.parametrize("option", ["name=rk3588", "verify=true"])
def test_export_cli_rejects_rknn_only_options_for_other_formats(option):
    result = runner.invoke(
        _build_app(),
        ["model=dummy.pt", "format=onnx", option, "--json"],
    )

    assert result.exit_code == 2
    data = _parse_json_output(result.output)
    assert data["error"] == "config_unsupported"


def test_export_cli_forwards_paddle_static_defaults(monkeypatch, tmp_path):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _LoadedModel(
            tmp_path / "model_paddle", captured
        ),
    )

    result = runner.invoke(
        _build_app(),
        ["model=dummy.pt", "format=paddle", "--json"],
    )

    assert result.exit_code == 0, result.output
    data = _parse_json_output(result.output)
    assert data["format"] == "paddle"
    assert captured["format"] == "paddle"
    assert captured["kwargs"]["dynamic"] is False
    assert captured["kwargs"]["batch"] == 1
    assert captured["kwargs"]["simplify"] is True


@pytest.mark.parametrize("channels", [2, 3])
@pytest.mark.parametrize(
    "arguments",
    [["model=dummy.pt", "format=onnx"], ["--model", "dummy.pt", "--format", "onnx"]],
)
def test_export_cli_reports_histogram_channel_count(
    monkeypatch, tmp_path, channels, arguments
):
    from libreyolo.cli.commands import export

    loaded = _LoadedModel(tmp_path / "model.onnx", {})
    loaded.input_profile = {"format": "event_histogram"} if channels == 2 else None
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(export, "load_model_or_exit", lambda *args, **kwargs: loaded)
    result = runner.invoke(_build_app(), [*arguments, "--json"])
    assert result.exit_code == 0, result.output
    assert _parse_json_output(result.output)["input_shape"] == [1, channels, 128, 128]


@pytest.mark.parametrize(
    ("native", "exported", "expected"),
    [
        ((192, 320), (192, 320), [192, 320]),  # rectangular export (#899)
        ((192, 320), (320, 320), [320, 320]),  # square fallback for the format
    ],
)
def test_export_cli_reports_the_exported_canvas(
    monkeypatch, tmp_path, native, exported, expected
):
    from libreyolo.cli.commands import export

    class _RectModel(_LoadedModel):
        def _get_input_size(self):
            return native

        def export(self, format, **kwargs):
            self._last_export_imgsz = exported
            return super().export(format, **kwargs)

    loaded = _RectModel(tmp_path / "model.onnx", {})
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(export, "load_model_or_exit", lambda *args, **kwargs: loaded)
    result = runner.invoke(_build_app(), ["model=dummy.pt", "format=onnx", "--json"])

    assert result.exit_code == 0, result.output
    assert _parse_json_output(result.output)["input_shape"] == [1, 3, *expected]


@pytest.mark.parametrize(
    ("args", "half", "int8"),
    [
        (["quantize=16"], True, False),
        (["--quantize", "8"], False, True),
        (["quantize=32"], False, False),
        (["quantize=16", "half=true"], True, False),
    ],
)
def test_export_cli_quantize_selects_precision(monkeypatch, tmp_path, args, half, int8):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _LoadedModel(
            tmp_path / "model.onnx", captured
        ),
    )

    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=onnx", *args, "--json"]
    )

    assert result.exit_code == 0, result.output
    assert (captured["kwargs"]["half"], captured["kwargs"]["int8"]) == (half, int8)
    data = _parse_json_output(result.output)
    assert (data["half"], data["int8"]) == (half, int8)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["quantize=4"], "config_range_error"),
        (["quantize=8", "half=true"], "config_conflict"),
    ],
)
def test_export_cli_rejects_bad_quantize(monkeypatch, tmp_path, args, error):
    from libreyolo.cli.commands import export

    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)

    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=onnx", *args, "--json"]
    )

    assert result.exit_code == 2, result.output
    assert _parse_json_output(result.output)["error"] == error


@pytest.mark.parametrize(
    ("args", "expected_target", "expected_precision", "expected_half", "expected_int8"),
    [
        (["model=dummy.pt", "format=qnn", "quantize=w8a8"], "73", "w8a8", False, True),
        (["--model", "dummy.pt", "--format", "qnn", "--quantize", "8"], "73", "w8a8", False, True),
        (["model=dummy.pt", "format=qnn"], "73", "fp16", True, False),
        (["model=dummy.pt", "format=qnn", "name=68"], "68", "w8a16", False, True),
        (["model=dummy.pt", "format=qnn", "data=cal.yaml"], "73", "w8a16", False, True),
        (
            ["--model", "dummy.pt", "--format", "qnn", "--name", "v79", "--quantize", "16"],
            "79",
            "fp16",
            True,
            False,
        ),
        (
            ["model=dummy.pt", "format=qnn", "name=sc8380xp", "half=true"],
            "sc8380xp",
            "fp16",
            True,
            False,
        ),
        (
            ["model=dummy.pt", "format=qnn", "name=iq-8275", "quantize=w8a16"],
            "iq-8275",
            "w8a16",
            False,
            True,
        ),
    ],
)
def test_export_cli_qnn_target_and_precision(
    monkeypatch,
    tmp_path,
    args,
    expected_target,
    expected_precision,
    expected_half,
    expected_int8,
):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _LoadedModel(
            tmp_path / "model_qnn.onnx", captured
        ),
    )

    result = runner.invoke(_build_app(), [*args, "--json"])

    assert result.exit_code == 0, result.output
    data = _parse_json_output(result.output)
    assert data["format"] == "qnn"
    assert data["target"] == expected_target
    assert data["precision"] == expected_precision
    assert data["half"] is expected_half
    assert data["int8"] is expected_int8
    assert data["input_shape"] == [1, 128, 128, 3]
    assert captured["format"] == "qnn"
    assert captured["kwargs"]["name"] == expected_target
    assert captured["kwargs"]["quantize"] == expected_precision


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["name=79"], ("fp16", True, False, 0)),
        (["name=79", "quantize=w8a16"], ("w8a16", False, True, 0)),
        (["name=qcs6490"], None),
    ],
)
def test_export_cli_qnn_default_precision_follows_registry(
    monkeypatch, tmp_path, args, expected
):
    """RTMDet is validated in FP16 only, so the CLI default must not pick W8A16."""
    from libreyolo.cli.commands import export

    captured = {}

    class _RTMDet(_LoadedModel):
        FAMILY = "rtmdet"
        task = "detect"

    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, model, model_path, device: _RTMDet(
            tmp_path / "model_qnn.onnx", captured
        ),
    )
    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=qnn", *args, "--json"]
    )
    data = _parse_json_output(result.output)
    if expected is None:
        assert result.exit_code == 5, result.output
        assert data["error"] == "format_precision_unsupported"
        return
    precision, half, int8, code = expected
    assert result.exit_code == code, result.output
    assert data["precision"] == precision
    assert data["half"] is half and data["int8"] is int8
    assert captured["kwargs"]["quantize"] == precision


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["quantize=w8a8", "half=true"], "config_conflict"),
        (["quantize=32"], "config_range_error"),
        (["name=v68", "half=true"], "config_range_error"),
        (["name=unknown_soc"], "config_range_error"),
        (["quantize=16", "int8=true"], "config_conflict"),
        (["half=true", "int8=true"], "config_conflict"),
    ],
)
def test_export_cli_qnn_rejects_invalid_options(monkeypatch, args, error):
    from libreyolo.cli.commands import export

    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)

    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=qnn", *args, "--json"]
    )

    assert result.exit_code == 2, result.output
    assert _parse_json_output(result.output)["error"] == error


@pytest.mark.parametrize(
    "args",
    [
        ["name=snapdragon-8-elite", "verify=true", "verify_input=car.jpg"],
        ["--name", "Snapdragon 8 Elite", "--verify", "--verify-input", "car.jpg"],
    ],
)
def test_qnn_verify_cli(monkeypatch, tmp_path, args):
    from libreyolo.cli.commands import export

    captured = {}
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(
        export,
        "load_model_or_exit",
        lambda out, **kw: _LoadedModel(tmp_path / "model_qnn.onnx", captured),
    )
    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=qnn", *args, "--json"]
    )
    assert result.exit_code == 0, result.output
    data = _parse_json_output(result.output)
    assert data["verified"] and data["target"] == "79"
    assert captured["kwargs"]["verify"] is True
    assert captured["kwargs"]["verify_input"] == "car.jpg"


def test_qnn_cli_rejects_implicit_rb3_memory_failure(monkeypatch, tmp_path):
    from libreyolo.cli.commands import export

    model = _LoadedModel(tmp_path / "out.onnx", {})
    model.FAMILY, model.size, model.task = "rfdetr", "n", "detect"
    monkeypatch.setattr(export, "resolve_model_or_exit", lambda out, model: model)
    monkeypatch.setattr(export, "load_model_or_exit", lambda out, **kw: model)
    result = runner.invoke(
        _build_app(), ["model=dummy.pt", "format=qnn", "name=rb3-gen2", "--json"]
    )
    assert result.exit_code == 5
    assert "QNN_COMMON_ERROR_MEM_ALLOC" in result.output
    assert not model.output_path.exists()
