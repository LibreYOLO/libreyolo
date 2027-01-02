"""Unit tests for the ncnn export module."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import yaml

from libreyolo.export.exporter import BaseExporter, NcnnExporter

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _TinyModel(nn.Module):
    """Minimal model for export tests (no real weights needed)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def _make_wrapper(nb_classes=4, model_name="TESTYOLO", size="s", input_size=32):
    """Build a mock BaseModel-like wrapper around _TinyModel."""
    wrapper = MagicMock()
    wrapper.model = _TinyModel()
    wrapper.model.eval()
    wrapper.size = size
    wrapper.nb_classes = nb_classes
    wrapper.names = {i: f"class_{i}" for i in range(nb_classes)}
    wrapper.device = torch.device("cpu")
    wrapper._get_model_name.return_value = model_name
    wrapper._get_input_size.return_value = input_size
    return wrapper


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestNCNNFormatRegistration:
    """Test ncnn format is properly registered."""

    def test_ncnn_format_registered(self):
        """Verify ncnn is in registry."""
        assert "ncnn" in BaseExporter._registry

    def test_ncnn_format_config(self):
        """Verify ncnn format configuration."""
        assert NcnnExporter.suffix == "_ncnn"
        assert NcnnExporter.requires_onnx is False


class TestNCNNAvailabilityCheck:
    """Test ncnn/pnnx availability checking."""

    def test_check_ncnn_export_raises_helpful_error(self):
        """Verify helpful error message when pnnx not installed."""
        try:
            import pnnx  # noqa: F401

            pytest.skip("pnnx is installed, skipping missing pnnx test")
        except ImportError:
            pass

        from libreyolo.export.ncnn import check_ncnn_export_available

        with pytest.raises(ImportError) as exc_info:
            check_ncnn_export_available()

        error_msg = str(exc_info.value)
        assert "pnnx" in error_msg.lower()
        assert "pip install" in error_msg


class TestNCNNOutputPathGeneration:
    """Test output path generation for ncnn format."""

    def test_auto_path_ncnn(self):
        """ncnn export should generate path with _ncnn suffix."""
        wrapper = _make_wrapper(model_name="yolo9", size="t")
        exporter = NcnnExporter(wrapper)
        assert exporter.suffix == "_ncnn"

    def test_fp16_suffix_in_auto_path(self):
        """FP16 ncnn export should include _fp16 in auto-generated filename."""
        wrapper = _make_wrapper(model_name="TESTYOLO", size="s")
        exporter = NcnnExporter(wrapper)
        path = exporter._auto_output_path(half=True, int8=False)
        assert "_fp16_ncnn" in path


class TestNCNNMetadataYAML:
    """Test metadata YAML write/read round-trip."""

    def test_metadata_roundtrip(self):
        """Test that metadata can be written and read back correctly."""
        from libreyolo.export.ncnn import _save_metadata

        metadata = {
            "libreyolo_version": "0.1.5",
            "model_family": "yolo9",
            "model_size": "t",
            "nb_classes": 80,
            "names": {"0": "person", "1": "bicycle"},
            "imgsz": 640,
            "precision": "fp32",
            "dynamic": False,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            _save_metadata(output_dir, metadata)

            metadata_path = output_dir / "metadata.yaml"
            assert metadata_path.exists()

            with open(metadata_path) as f:
                loaded = yaml.safe_load(f)

            assert loaded["model_family"] == "yolo9"
            assert loaded["model_size"] == "t"
            assert loaded["nb_classes"] == 80
            assert loaded["precision"] == "fp32"
            assert loaded["imgsz"] == 640
            assert loaded["dynamic"] is False
            assert loaded["names"]["0"] == "person"
            assert loaded["names"]["1"] == "bicycle"

    def test_backend_reads_rectangular_metadata(self, tmp_path):
        """ncnn backend metadata must preserve non-square YOLO9 export shape."""
        from libreyolo.backends.ncnn import NcnnBackend

        metadata_path = tmp_path / "metadata.yaml"
        metadata_path.write_text(
            "\n".join(
                [
                    "model_family: yolo9",
                    "imgsz: 640",
                    "imgsz_h: 320",
                    "imgsz_w: 640",
                    "nc: 2",
                ]
            )
        )

        parsed = NcnnBackend._read_metadata(metadata_path)

        assert parsed[5] == (320, 640)

    def test_backend_reads_classification_preprocessing_metadata(self, tmp_path):
        """ncnn predict() must reuse the classifier's exported eval transform."""
        from libreyolo.backends.ncnn import NcnnBackend

        metadata_path = tmp_path / "metadata.yaml"
        metadata_path.write_text(
            "\n".join(
                [
                    "model_family: resnet",
                    "task: classify",
                    "crop_pct: 0.95",
                    "interpolation: bicubic",
                ]
            )
        )

        runtime_metadata = NcnnBackend._read_metadata(metadata_path)[9]

        assert runtime_metadata["crop_pct"] == pytest.approx(0.95)
        assert runtime_metadata["interpolation"] == "bicubic"


def test_ncnn_cpu_backend_disables_implicit_fp16_runtime(monkeypatch, tmp_path):
    from libreyolo.backends.ncnn import NcnnBackend

    class FakeNet:
        def __init__(self):
            self.opt = SimpleNamespace(
                use_fp16_arithmetic=True,
                use_fp16_packed=True,
                use_fp16_storage=True,
            )

        def load_param(self, _path):
            return 0

        def load_model(self, _path):
            return 0

        def input_names(self):
            return ("in0",)

        def output_names(self):
            return ("out0",)

    fake_ncnn = SimpleNamespace(Net=FakeNet, build_with_gpu=False)
    monkeypatch.setitem(sys.modules, "ncnn", fake_ncnn)
    (tmp_path / "model.ncnn.param").write_text("7767517\n")
    (tmp_path / "model.ncnn.bin").write_bytes(b"")

    backend = NcnnBackend(tmp_path, device="cpu")

    assert backend.net.opt.use_fp16_arithmetic is False
    assert backend.net.opt.use_fp16_packed is False
    assert backend.net.opt.use_fp16_storage is False


@pytest.mark.parametrize("family", ["ppyoloe", "yolonas"])
def test_ncnn_restores_pnnx_output_order_with_four_classes(
    monkeypatch, tmp_path, family
):
    """out1 (scores) listed first must not be read as boxes when nc == 4 (#1141)."""
    import numpy as np

    from libreyolo.backends.base import BaseBackend
    from libreyolo.backends.ncnn import NcnnBackend

    boxes = np.array([[10, 20, 30, 40], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([[0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.2, 0.0]], dtype=np.float32)
    blobs = {"out0": boxes, "out1": scores}

    class FakeExtractor:
        def input(self, _name, _mat):
            return 0

        def extract(self, name):
            return 0, blobs[name]

    class FakeNet:
        def __init__(self):
            self.opt = SimpleNamespace()

        def load_param(self, _path):
            return 0

        def load_model(self, _path):
            return 0

        def input_names(self):
            return ("in0",)

        def output_names(self):
            return ("out1", "out0")

        def create_extractor(self):
            return FakeExtractor()

    fake_ncnn = SimpleNamespace(Net=FakeNet, Mat=lambda a: a, build_with_gpu=False)
    monkeypatch.setitem(sys.modules, "ncnn", fake_ncnn)
    (tmp_path / "model.ncnn.param").write_text("7767517\n")
    (tmp_path / "model.ncnn.bin").write_bytes(b"")
    (tmp_path / "metadata.yaml").write_text(
        f"model_family: {family}\ntask: detect\nimgsz: 64\nnb_classes: 4\n"
    )

    backend = NcnnBackend(tmp_path, device="cpu")
    outputs = backend._run_inference(np.zeros((1, 3, 64, 64), dtype=np.float32))

    np.testing.assert_array_equal(outputs[0][0], boxes)
    np.testing.assert_array_equal(outputs[1][0], scores)
    if family == "ppyoloe":
        kept_boxes, kept_scores, kept_cls = BaseBackend._parse_ppyoloe(
            outputs, 64, 64, 64, 0.5
        )
        np.testing.assert_allclose(kept_boxes, boxes[:1])
        np.testing.assert_allclose(kept_scores, [0.9])
        assert kept_cls.tolist() == [0]


def test_order_by_pnnx_index_requires_out0_to_outn():
    from libreyolo.backends.ncnn import _order_by_pnnx_index

    assert _order_by_pnnx_index(["out1", "out0"], ["b", "a"]) == ["a", "b"]
    assert _order_by_pnnx_index(["boxes", "scores"], ["a", "b"]) is None
    assert _order_by_pnnx_index(["out0", "out2"], ["a", "b"]) is None
    assert _order_by_pnnx_index(["out0", "out0"], ["a", "b"]) is None
    assert _order_by_pnnx_index(["out0"], ["a", "b"]) is None


class TestNCNNExportValidation:
    """Test ncnn export validation in exporter."""

    def test_ncnn_export_fails_without_pnnx(self):
        """ncnn export without pnnx should raise ImportError."""
        try:
            import pnnx  # noqa: F401

            pytest.skip("pnnx is installed, skipping missing pnnx test")
        except ImportError:
            pass

        wrapper = _make_wrapper()
        exporter = NcnnExporter(wrapper)

        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ImportError, match="pnnx"):
                exporter(output_path=str(Path(tmpdir) / "model_ncnn"))

    def test_pnnx_direct_raises_clear_error_when_jit_trace_missing(
        self, tmp_path, monkeypatch
    ):
        from libreyolo.export.ncnn import _export_pnnx_direct

        monkeypatch.setitem(sys.modules, "pnnx", SimpleNamespace(__version__="0.0"))
        monkeypatch.delattr(torch.jit, "trace", raising=False)
        model = _TinyModel().eval()
        dummy = torch.zeros(1, 3, 32, 32)
        with pytest.raises(RuntimeError, match=r"libreyolo\[ncnn\]"):
            _export_pnnx_direct(model, dummy, tmp_path, half=False)

    def test_torchscript_export_raises_clear_error_when_jit_trace_missing(
        self, tmp_path, monkeypatch
    ):
        from libreyolo.export.torchscript import export_torchscript

        monkeypatch.delattr(torch.jit, "trace", raising=False)
        model = _TinyModel().eval()
        dummy = torch.zeros(1, 3, 32, 32)
        with pytest.raises(RuntimeError, match="torch<2.16"):
            export_torchscript(
                model, dummy, output_path=str(tmp_path / "model.torchscript")
            )

    def test_torchscript_public_exporter_rejects_missing_jit_trace_before_lora_merge(
        self, tmp_path, monkeypatch
    ):
        from libreyolo.export.exporter import TorchScriptExporter
        from libreyolo.training import lora as lora_mod

        monkeypatch.delattr(torch.jit, "trace", raising=False)
        monkeypatch.setattr(BaseExporter, "_preflight", lambda self, **kw: None)
        merge_spy = MagicMock(
            side_effect=AssertionError(
                "LoRA adapters must not be merged before jit.trace check"
            )
        )
        monkeypatch.setattr(lora_mod, "module_has_lora", lambda _m: True)
        monkeypatch.setattr(lora_mod, "merge_lora_adapters", merge_spy)

        exporter = TorchScriptExporter(_make_wrapper(model_name="rfdetr"))
        with pytest.raises(RuntimeError, match="torch<2.16"):
            exporter(output_path=str(tmp_path / "model.torchscript"))
        merge_spy.assert_not_called()

    def test_torchscript_backend_raises_clear_error_when_jit_load_missing(
        self, tmp_path, monkeypatch
    ):
        from libreyolo.backends.torchscript import TorchScriptBackend

        monkeypatch.delattr(torch.jit, "load", raising=False)
        fake_file = tmp_path / "model.torchscript"
        fake_file.write_bytes(b"")
        with pytest.raises(RuntimeError, match="torch<2.16"):
            TorchScriptBackend(str(fake_file), device="cpu")

    def test_pe_torchscript_export_raises_clear_error_when_jit_trace_missing(
        self, tmp_path, monkeypatch
    ):
        from libreyolo.models.pe.export import export_torchscript as export_pe_ts

        monkeypatch.delattr(torch.jit, "trace", raising=False)
        with pytest.raises(RuntimeError, match="torch<2.16"):
            export_pe_ts(
                MagicMock(),
                kind="embed",
                output=str(tmp_path / "pe.torchscript"),
            )

    def test_gtr_recurrent_gla_falls_back_when_jit_script_missing(self, monkeypatch):
        from libreyolo.models.gtr import attention as gtr_attn

        monkeypatch.delattr(torch.jit, "script", raising=False)
        monkeypatch.setattr(gtr_attn, "_scripted_recurrent_gla", None)
        q = torch.randn(1, 4, 2, 8)
        k = torch.randn(1, 4, 2, 8)
        v = torch.randn(1, 4, 2, 8)
        g = -torch.rand(1, 4, 2, 8)
        out = gtr_attn.recurrent_gla(q, k, v, g)
        assert out.shape == v.shape
        assert gtr_attn._scripted_recurrent_gla is gtr_attn._recurrent_gla
