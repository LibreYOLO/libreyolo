"""Unit tests for CoreML export. Mocks coremltools so it runs on every platform."""

import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

# Install a fake `coremltools` module so the import inside libreyolo.export.coreml
# succeeds even on machines without coremltools installed. Only do this if the
# real coremltools is genuinely unavailable, so we don't pollute sys.modules
# for any e2e test that runs in the same pytest session.
try:  # pragma: no cover - environment-dependent
    import coremltools  # noqa: F401
except ImportError:
    _fake_ct = MagicMock()
    _fake_ct.ComputeUnit.ALL = "ALL"
    _fake_ct.ComputeUnit.CPU_AND_GPU = "CPU_AND_GPU"
    _fake_ct.ComputeUnit.CPU_AND_NE = "CPU_AND_NE"
    _fake_ct.ComputeUnit.CPU_ONLY = "CPU_ONLY"
    _fake_ct.precision.FLOAT32 = "FLOAT32"
    _fake_ct.precision.FLOAT16 = "FLOAT16"
    _fake_ct.target.iOS15 = "iOS15"
    sys.modules["coremltools"] = _fake_ct

from libreyolo.export.coreml import _stringify_metadata, _to_compute_unit  # noqa: E402


pytestmark = pytest.mark.unit

_REQUIRES_JIT_TRACE = pytest.mark.skipif(
    not hasattr(torch.jit, "trace"),
    reason="CoreML export requires torch.jit.trace (removed in PyTorch 2.16)",
)


class TestToComputeUnit:
    def test_all(self):
        import coremltools as ct
        assert _to_compute_unit("all") == ct.ComputeUnit.ALL

    def test_cpu_and_gpu(self):
        import coremltools as ct
        assert _to_compute_unit("cpu_and_gpu") == ct.ComputeUnit.CPU_AND_GPU

    def test_cpu_and_ne(self):
        import coremltools as ct
        assert _to_compute_unit("cpu_and_ne") == ct.ComputeUnit.CPU_AND_NE

    def test_cpu_only(self):
        import coremltools as ct
        assert _to_compute_unit("cpu_only") == ct.ComputeUnit.CPU_ONLY

    def test_case_insensitive(self):
        import coremltools as ct
        assert _to_compute_unit("ALL") == ct.ComputeUnit.ALL
        assert _to_compute_unit("Cpu_And_Ne") == ct.ComputeUnit.CPU_AND_NE

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="compute_units"):
            _to_compute_unit("tpu")


class _DummyModel(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))


class _DummyYoloxExportModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return torch.zeros(batch, 10, 85, dtype=x.dtype, device=x.device)


class _DummyRtdetrExportModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        return {
            "pred_logits": torch.zeros(batch, 300, 80, dtype=x.dtype, device=x.device),
            "pred_boxes": torch.zeros(batch, 300, 4, dtype=x.dtype, device=x.device),
        }


def _patch_ct(monkeypatch):
    """Reset the fake coremltools module and return the mock for assertions."""
    # Create the main coremltools mock
    fake = MagicMock()
    fake.ComputeUnit.ALL = "ALL"
    fake.ComputeUnit.CPU_AND_GPU = "CPU_AND_GPU"
    fake.ComputeUnit.CPU_AND_NE = "CPU_AND_NE"
    fake.ComputeUnit.CPU_ONLY = "CPU_ONLY"
    fake.precision.FLOAT32 = "FLOAT32"
    fake.precision.FLOAT16 = "FLOAT16"
    fake.target.iOS15 = "iOS15"
    fake.ImageType = MagicMock(side_effect=lambda **kw: ("ImageType", kw))
    fake.TensorType = MagicMock(side_effect=lambda **kw: ("TensorType", kw))

    # Create models submodule mock
    fake_models = MagicMock()
    fake_models.pipeline = MagicMock()
    fake.models = fake_models
    # MLModel is in the models submodule
    fake.models.MLModel = MagicMock()

    # Create the MLModel mock that gets returned by convert
    mlmodel = MagicMock()
    mlmodel.user_defined_metadata = {}
    fake.convert = MagicMock(return_value=mlmodel)

    # Patch the module and submodules
    monkeypatch.setitem(sys.modules, "coremltools", fake)
    monkeypatch.setitem(sys.modules, "coremltools.models", fake_models)
    monkeypatch.setitem(
        sys.modules, "coremltools.models.pipeline", fake_models.pipeline
    )

    return fake, mlmodel


class TestExportCoreML:
    @_REQUIRES_JIT_TRACE
    @pytest.mark.parametrize("family,task", [("libreyolo26", "classify"), ("rfdetr", "detect")])
    def test_normalization_buffers_follow_trace_input(self, tmp_path, monkeypatch, family, task):
        from libreyolo.export.coreml import export_coreml

        _patch_ct(monkeypatch)
        # A non-CPU device catches misplaced buffers without requiring an accelerator.
        dummy = torch.empty(1, 3, 8, 8, device="meta")

        def check_trace(wrapper, example):
            assert wrapper._mean.device == wrapper._std.device == example.device == dummy.device
            assert wrapper(example).shape == example.shape
            return wrapper

        monkeypatch.setattr(torch.jit, "trace", check_trace)
        export_coreml(
            torch.nn.Identity(),
            dummy,
            output_path=str(tmp_path / "model.mlpackage"),
            metadata={"task": task},
            model_family=family,
        )

    @_REQUIRES_JIT_TRACE
    def test_fp32_basic_call(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        nn_model = _DummyModel().eval()
        dummy = torch.randn(1, 3, 640, 640)
        out = tmp_path / "model.mlpackage"

        result = export_coreml(
            nn_model, dummy,
            output_path=str(out),
            precision="fp32",
            compute_units="all",
            nms=False,
            metadata={"libreyolo_version": "0.0.1", "model_family": "yolox",
                      "names": {"0": "person"}, "imgsz": 640},
            model_family="yolox",
        )

        assert result == str(out)
        # ct.convert called with mlprogram + FLOAT32 + iOS15 + ImageType input
        kwargs = fake.convert.call_args.kwargs
        assert kwargs["convert_to"] == "mlprogram"
        assert kwargs["compute_precision"] == "FLOAT32"
        assert kwargs["minimum_deployment_target"] == "iOS15"
        # ImageType called with scale=1/255 and image input name 'image'
        img_kwargs = fake.ImageType.call_args.kwargs
        assert img_kwargs["name"] == "image"
        assert img_kwargs["scale"] == pytest.approx(1.0 / 255.0)
        assert img_kwargs["bias"] == [0.0, 0.0, 0.0]
        # Compute unit set
        assert mlmodel.compute_unit == "ALL"
        # Metadata was stringified and stored
        assert all(isinstance(v, str) for v in mlmodel.user_defined_metadata.values())
        assert mlmodel.user_defined_metadata["model_family"] == "yolox"
        # Save called
        mlmodel.save.assert_called_once_with(str(out))

    @_REQUIRES_JIT_TRACE
    def test_fp16_uses_float16_precision(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        export_coreml(
            _DummyModel().eval(),
            torch.randn(1, 3, 640, 640),
            output_path=str(tmp_path / "m.mlpackage"),
            precision="fp16",
            compute_units="cpu_and_ne",
            nms=False,
            metadata={"model_family": "yolox"},
            model_family="yolox",
        )
        assert fake.convert.call_args.kwargs["compute_precision"] == "FLOAT16"
        assert mlmodel.compute_unit == "CPU_AND_NE"

    @_REQUIRES_JIT_TRACE
    def test_metadata_names_json_encoded(self, tmp_path, monkeypatch):
        import json
        fake, mlmodel = _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        export_coreml(
            _DummyModel().eval(),
            torch.randn(1, 3, 640, 640),
            output_path=str(tmp_path / "m.mlpackage"),
            precision="fp32",
            compute_units="all",
            nms=False,
            metadata={"names": {"0": "person", "1": "cat"}, "imgsz": 640},
            model_family="yolox",
        )
        decoded = json.loads(mlmodel.user_defined_metadata["names"])
        assert decoded == {"0": "person", "1": "cat"}

    def test_supported_tasks_json_encoded(self):
        import json

        metadata = _stringify_metadata(
            {
                "supported_tasks": ["detect", "segment"],
                "default_task": "detect",
            }
        )

        assert json.loads(metadata["supported_tasks"]) == ["detect", "segment"]

    def test_rtdetr_dict_output_is_flattened_for_trace(self):
        from libreyolo.export.coreml import _wrap_for_family

        wrapped = _wrap_for_family(_DummyRtdetrExportModel().eval(), "rtdetr")
        logits, boxes = wrapped(torch.randn(1, 3, 640, 640))

        assert logits.shape == (1, 300, 80)
        assert boxes.shape == (1, 300, 4)


class TestUnsupportedFamily:
    def test_unknown_family_raises(self, tmp_path, monkeypatch):
        _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        with pytest.raises(NotImplementedError, match="not supported"):
            export_coreml(
                _DummyModel().eval(),
                torch.randn(1, 3, 640, 640),
                output_path=str(tmp_path / "m.mlpackage"),
                precision="fp32",
                compute_units="all",
                nms=False,
                metadata={"model_family": "yolonas"},
                model_family="yolonas",
            )


class TestNMSWrap:
    def test_rfdetr_raises(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        with pytest.raises(NotImplementedError, match="RF-DETR"):
            export_coreml(
                _DummyModel().eval(),
                torch.randn(1, 3, 640, 640),
                output_path=str(tmp_path / "m.mlpackage"),
                precision="fp32",
                compute_units="all",
                nms=True,
                metadata={"model_family": "rfdetr"},
                model_family="rfdetr",
            )

    def test_rtdetr_raises(self, tmp_path, monkeypatch):
        _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        with pytest.raises(NotImplementedError, match="RT-DETR"):
            export_coreml(
                _DummyModel().eval(),
                torch.randn(1, 3, 640, 640),
                output_path=str(tmp_path / "m.mlpackage"),
                precision="fp32",
                compute_units="all",
                nms=True,
                metadata={"model_family": "rtdetr"},
                model_family="rtdetr",
            )

    @_REQUIRES_JIT_TRACE
    def test_yolox_calls_pipeline(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)

        from libreyolo.export import coreml as coreml_mod

        wrap = MagicMock(return_value=mlmodel)
        monkeypatch.setattr(coreml_mod, "_wrap_with_nms", wrap)

        coreml_mod.export_coreml(
            _DummyYoloxExportModel().eval(),
            torch.randn(1, 3, 640, 640),
            output_path=str(tmp_path / "m.mlpackage"),
            precision="fp32",
            compute_units="all",
            nms=True,
            metadata={"model_family": "yolox", "nb_classes": 80},
            model_family="yolox",
        )
        kwargs = fake.convert.call_args.kwargs
        assert kwargs["outputs"] == [
            ("TensorType", {"name": "confidence"}),
            ("TensorType", {"name": "coordinates"}),
        ]
        wrap.assert_called_once_with(mlmodel, model_family="yolox", iou=0.45, conf=0.25)
        assert mlmodel.user_defined_metadata["nms"] == "True"


class TestCoreMLExporterRegistry:
    def test_format_registered(self):
        from libreyolo.export.exporter import BaseExporter, CoreMLExporter
        assert "coreml" in BaseExporter._registry
        assert BaseExporter._registry["coreml"] is CoreMLExporter

    def test_class_attrs(self):
        from libreyolo.export.exporter import CoreMLExporter
        assert CoreMLExporter.format_name == "coreml"
        assert CoreMLExporter.suffix == ".mlpackage"
        assert CoreMLExporter.requires_onnx is False
        assert CoreMLExporter.supports_int8 is False
        assert CoreMLExporter.apply_model_half is False


class TestCoreMLBackendModule:
    def test_backend_class_importable(self):
        # On non-macOS, importing the class itself must succeed (only
        # instantiation should refuse). Use the lazy import path.
        import libreyolo
        assert hasattr(libreyolo, "CoreMLBackend")
        cls = libreyolo.CoreMLBackend
        assert cls.__name__ == "CoreMLBackend"

    def test_dispatch_mlpackage(self, tmp_path, monkeypatch):
        # Create a fake .mlpackage directory and ensure the model factory
        # routes it to CoreMLBackend (we patch the class to a sentinel).
        pkg = tmp_path / "fake.mlpackage"
        pkg.mkdir()

        sentinel = MagicMock(name="CoreMLBackendSentinel")
        import libreyolo.backends.coreml as coreml_mod
        monkeypatch.setattr(coreml_mod, "CoreMLBackend", sentinel)

        from libreyolo.models import LibreYOLO
        LibreYOLO(str(pkg), nb_classes=80, device="cpu")
        sentinel.assert_called_once()

    def test_backend_preserves_task_metadata(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)
        monkeypatch.setattr(sys, "platform", "darwin")

        pkg = tmp_path / "fake.mlpackage"
        pkg.mkdir()

        mlmodel.user_defined_metadata = {
            "model_family": "rfdetr",
            "model_size": "n",
            "task": "segment",
            "default_task": "detect",
            "supported_tasks": '["detect", "segment"]',
            "names": '{"0": "person"}',
            "imgsz": "512",
        }
        mlmodel.get_spec.return_value = SimpleNamespace(
            description=SimpleNamespace(
                output=[
                    SimpleNamespace(name="boxes"),
                    SimpleNamespace(name="logits"),
                    SimpleNamespace(name="masks"),
                ]
            )
        )
        fake.models.MLModel.return_value = mlmodel

        from libreyolo.backends.coreml import CoreMLBackend

        backend = CoreMLBackend(str(pkg), nb_classes=80)

        assert backend.model_family == "rfdetr"
        assert backend.model_size == "n"
        assert backend.size == "n"
        assert backend.task == "segment"
        assert backend.DEFAULT_TASK == "detect"
        assert backend.SUPPORTED_TASKS == ("detect", "segment")
        assert backend.imgsz == 512
        assert backend.names == {0: "person"}

    def test_backend_parses_legacy_supported_tasks_repr(self):
        from libreyolo.backends.coreml import CoreMLBackend

        parsed = CoreMLBackend._parse_metadata(
            {
                "task": "segment",
                "default_task": "detect",
                "supported_tasks": "['detect', 'segment']",
            },
            default_nb_classes=80,
        )

        assert parsed[2] == "segment"
        assert parsed[3] == ("detect", "segment")
        assert parsed[4] == "detect"

    def test_backend_parses_rectangular_metadata(self):
        from libreyolo.backends.coreml import CoreMLBackend

        parsed = CoreMLBackend._parse_metadata(
            {
                "model_family": "yolo9",
                "imgsz": "640",
                "imgsz_h": "320",
                "imgsz_w": "640",
            },
            default_nb_classes=80,
        )

        assert parsed[6] == (320, 640)

    def test_backend_preprocess_accepts_rectangular_yolo9_imgsz(self):
        from libreyolo.backends.coreml import CoreMLBackend

        backend = CoreMLBackend.__new__(CoreMLBackend)
        backend.model_family = "yolo9"

        tensor, _original_img, original_size, ratio = backend._preprocess(
            np.zeros((8, 16, 3), dtype=np.uint8),
            (32, 64),
            "rgb",
        )

        assert tuple(tensor.shape) == (1, 3, 32, 64)
        assert original_size == (16, 8)
        assert ratio == 4.0

    @pytest.mark.parametrize("pad", ["topleft", "center"])
    def test_backend_preprocess_letterboxes_yolo9_like_pt(self, pad):
        from libreyolo.backends.coreml import CoreMLBackend
        from libreyolo.preprocess.yolo9 import preprocess_numpy

        backend = CoreMLBackend.__new__(CoreMLBackend)
        backend.model_family = "yolo9"
        backend.letterbox_pad = pad
        image = np.random.default_rng(0).integers(0, 256, (72, 128, 3), np.uint8)

        tensor, _img, original_size, ratio = backend._preprocess(image, 64, "rgb")

        expected, expected_ratio = preprocess_numpy(image, 64, letterbox_pad=pad)
        assert original_size == (128, 72)
        assert ratio == expected_ratio
        np.testing.assert_allclose(tensor[0].numpy() / 255.0, expected, atol=1e-6)

    def test_backend_embedded_nms_unletterboxes_center_yolo9(self):
        from libreyolo.backends.coreml import CoreMLBackend

        backend = CoreMLBackend.__new__(CoreMLBackend)
        backend.model_family = "yolo9"
        backend.letterbox_pad = "center"
        backend.output_names = ["confidence", "coordinates"]
        # 1280x720 into 128x128: ratio 0.1, 72 px tall, 28 px pad on top.
        confidence = np.array([[0.9, 0.1]], np.float32)
        coordinates = np.array([[64.0, 64.0, 20.0, 10.0]], np.float32)

        boxes, scores, class_ids, _ = backend._parse_embedded_nms(
            [confidence, coordinates], 128, (1280, 720), conf=0.5
        )

        np.testing.assert_allclose(boxes, [[540.0, 310.0, 740.0, 410.0]], atol=1e-3)
        assert scores.tolist() == pytest.approx([0.9])
        assert class_ids.tolist() == [0]

    def test_backend_reads_letterbox_pad_metadata(self, tmp_path, monkeypatch):
        fake, mlmodel = _patch_ct(monkeypatch)
        monkeypatch.setattr(sys, "platform", "darwin")
        pkg = tmp_path / "fake.mlpackage"
        pkg.mkdir()
        mlmodel.get_spec.return_value = SimpleNamespace(
            description=SimpleNamespace(output=[SimpleNamespace(name="out")])
        )
        fake.models.MLModel.return_value = mlmodel

        from libreyolo.backends.coreml import CoreMLBackend

        for meta, expected in (
            ({"letterbox_pad": "center"}, "center"),
            ({"letterbox_pad": "topleft"}, "topleft"),
            ({}, "topleft"),
        ):
            mlmodel.user_defined_metadata = {"model_family": "yolo9", **meta}
            assert CoreMLBackend(str(pkg)).letterbox_pad == expected


@_REQUIRES_JIT_TRACE
def test_yolo9_export_warm_up_freezes_the_anchor_grid():
    """CoreML export pins the head's anchor grid for the export canvas, so
    the traced graph carries constants instead of shape arithmetic that
    coremltools rejects; restore unfreezes it and keeps ``head.export``."""
    from libreyolo.export.coreml import _prepare_yolo9_static_eval
    from libreyolo.models.yolo9.model import LibreYOLO9

    model = LibreYOLO9(None, size="t", device="cpu").model.eval()
    model.head.export = True
    dummy = torch.zeros(1, 3, 64, 64)
    with torch.no_grad():
        live = model(dummy)

    restore = _prepare_yolo9_static_eval(model, dummy)
    try:
        sizes, anchors, strides = model.head._frozen_grid
        assert sizes == ((8, 8), (4, 4), (2, 2))
        assert tuple(anchors.shape) == (2, 64 + 16 + 4)
        assert tuple(strides.shape) == (1, 64 + 16 + 4)
        assert model.head.export is True
        with torch.no_grad():
            assert torch.equal(model(dummy), live)
        traced = torch.jit.trace(model, dummy)
        assert "aten::arange" not in str(traced.inlined_graph)
    finally:
        restore()
    assert model.head._frozen_grid is None
    assert model.head.export is True

@pytest.mark.parametrize(
    ("plat", "machine", "expected"),
    [
        ("darwin", "arm64", 'pip install "libreyolo[coreml]"'),
        ("linux", "x86_64", 'pip install "libreyolo[coreml]"'),
        ("win32", "AMD64", "wheels for macOS and Linux x86_64 only"),
        ("linux", "aarch64", "wheels for macOS and Linux x86_64 only"),
    ],
)
def test_missing_coremltools_message_fits_the_platform(
    monkeypatch, plat, machine, expected
):
    # The coreml extra skips coremltools where it has no wheels (#989), so
    # the install hint must not send those users in a circle.
    import libreyolo.export.coreml as coreml_export

    monkeypatch.setitem(sys.modules, "coremltools", None)
    # Pin a Python the extra supports; 3.14 has its own message below.
    monkeypatch.setattr(coreml_export.sys, "version_info", (3, 12, 0))
    monkeypatch.setattr(coreml_export.sys, "platform", plat)
    monkeypatch.setattr(coreml_export.platform, "machine", lambda: machine)
    with pytest.raises(ImportError, match=re.escape(expected)):
        coreml_export._require_coremltools()


def test_missing_coremltools_message_names_python_314(monkeypatch):
    # coremltools has no 3.14 wheels, so the extra's marker skips it there.
    import libreyolo.export.coreml as coreml_export

    monkeypatch.setitem(sys.modules, "coremltools", None)
    monkeypatch.setattr(coreml_export.sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(coreml_export.sys, "platform", "darwin")
    with pytest.raises(ImportError, match="Use Python 3.13 or earlier"):
        coreml_export._require_coremltools()


class TestYolo9SiblingFamilies:
    """YOLO9-P2 and YOLO9-E2E reuse YOLO9's CoreML contract (#1059)."""

    @_REQUIRES_JIT_TRACE
    @pytest.mark.parametrize("family", ["yolo9_p2", "yolo9_e2e"])
    @pytest.mark.parametrize("precision", ["fp32", "fp16"])
    def test_export_accepts_family(self, tmp_path, monkeypatch, family, precision):
        fake, mlmodel = _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        export_coreml(
            _DummyModel().eval(),
            torch.randn(1, 3, 64, 64),
            output_path=str(tmp_path / "m.mlpackage"),
            precision=precision,
            metadata={"model_family": family, "precision": precision},
            model_family=family,
        )

        expected = "FLOAT16" if precision == "fp16" else "FLOAT32"
        assert fake.convert.call_args.kwargs["compute_precision"] == expected
        assert mlmodel.user_defined_metadata["model_family"] == family
        assert mlmodel.user_defined_metadata["precision"] == precision

    def test_e2e_rejects_embedded_nms(self, tmp_path, monkeypatch):
        _patch_ct(monkeypatch)
        from libreyolo.export.coreml import export_coreml

        with pytest.raises(NotImplementedError, match="YOLO9-E2E"):
            export_coreml(
                _DummyModel().eval(),
                torch.randn(1, 3, 64, 64),
                output_path=str(tmp_path / "m.mlpackage"),
                nms=True,
                model_family="yolo9_e2e",
            )

    def test_p2_low_level_rejects_embedded_nms(self):
        """Apple's NMS layer is class-agnostic and the reader keeps one class
        per box, so P2 (multi-label, class-aware natively) stays blocked."""
        from libreyolo.export.coreml import _NMSOutputAdapter

        with pytest.raises(NotImplementedError, match="yolo9_p2"):
            _NMSOutputAdapter(_DummyModel(), "yolo9_p2")(torch.zeros(1, 3, 8, 8))

    @pytest.mark.parametrize("family", ["yolo9_p2", "yolo9_e2e"])
    def test_exporter_preflight_nms_routing(self, monkeypatch, family):
        from libreyolo.export.exporter import BaseExporter, CoreMLExporter

        calls = []
        monkeypatch.setattr(
            BaseExporter, "_preflight", lambda self, **kw: calls.append(kw)
        )
        monkeypatch.setattr(torch.jit, "trace", MagicMock(), raising=False)
        exporter = CoreMLExporter.__new__(CoreMLExporter)
        exporter.model = SimpleNamespace(_get_model_name=lambda: family, task="detect")

        match = "NMS-free" if family == "yolo9_e2e" else "YOLOX and YOLO9 detection"
        with pytest.raises(NotImplementedError, match=match):
            exporter._preflight(half=False, int8=False, data=None, nms=True)
        assert not calls
        # Without nms the family passes straight through to the shared checks.
        exporter._preflight(half=False, int8=False, data=None, nms=False)
        assert len(calls) == 1

    @pytest.mark.parametrize("family", ["yolo9_p2", "yolo9_e2e"])
    def test_backend_letterboxes_like_yolo9(self, family):
        from libreyolo.backends.coreml import CoreMLBackend
        from libreyolo.preprocess.yolo9 import preprocess_numpy

        backend = CoreMLBackend.__new__(CoreMLBackend)
        backend.model_family = family
        backend.letterbox_pad = "topleft"
        image = np.random.default_rng(0).integers(0, 256, (72, 128, 3), np.uint8)

        tensor, _img, _size, ratio = backend._preprocess(image, 64, "rgb")

        expected, expected_ratio = preprocess_numpy(image, 64, letterbox_pad="topleft")
        assert ratio == expected_ratio
        np.testing.assert_allclose(tensor[0].numpy() / 255.0, expected, atol=1e-6)

    def test_backend_family_set_matches_exporter(self):
        from libreyolo.backends.coreml import _YOLO9_FAMILIES as backend_families
        from libreyolo.export.coreml import _YOLO9_FAMILIES as export_families

        assert backend_families == export_families


_COREML_VAL_PARITY_CASES = [
    ("libreyolo26", (64, 64, 3)),
    ("yolo9", (48, 64, 3)),
    ("yolo9_p2", (48, 64, 3)),
    ("yolo9_e2e", (48, 64, 3)),
    # YOLOX native predict() uses PIL bilinear while YOLOXValPreprocessor uses
    # cv2 linear; (48, 64) exercises letterbox padding + BGR->RGB at scale 1.
    ("yolox", (48, 64, 3)),
    ("rtdetr", (64, 64, 3)),
    ("rfdetr", (64, 64, 3)),
]


def _make_stub_coreml_backend(family: str, seen: list, *, input_channels: int = 3):
    from libreyolo.backends.coreml import CoreMLBackend

    backend = CoreMLBackend.__new__(CoreMLBackend)
    backend.model_family = family
    backend.task = "detect"
    backend.imgsz = 64
    backend.letterbox_pad = "topleft"
    backend.output_names = ["out"]
    backend._fixed_input_hw = None
    backend.input_channels = input_channels
    backend.model = MagicMock()
    backend.model.predict.side_effect = lambda feed: (
        seen.append((feed["image"].mode, np.asarray(feed["image"]).copy()))
        or {"out": np.zeros((1, 1), dtype=np.float32)}
    )
    return backend


def test_val_pixel_parity_covers_all_supported_coreml_families():
    from libreyolo.export.coreml import _SUPPORTED_FAMILIES

    tested = {family for family, _shape in _COREML_VAL_PARITY_CASES}
    assert tested == _SUPPORTED_FAMILIES


@pytest.mark.parametrize(("family", "shape"), _COREML_VAL_PARITY_CASES)
def test_val_and_predict_feed_coreml_identical_pixels(family, shape):
    """val() hands _forward each family's val preprocessor tensor while
    predict() hands _run_inference RGB bytes; both must reach CoreML as the
    same RGB uint8 image (#1066, #1067)."""
    seen = []
    backend = _make_stub_coreml_backend(family, seen)
    rgb = np.random.default_rng(0).integers(0, 256, shape, np.uint8)
    rgb[0, 0] = (200, 100, 50)
    # Include the full byte range 0..255 so rounding errors show up.
    rgb[1:5, :, 0] = np.arange(256, dtype=np.uint8).reshape(4, 64)
    rgb[5:9, :, 1] = np.arange(256, dtype=np.uint8).reshape(4, 64)
    rgb[9:13, :, 2] = np.arange(256, dtype=np.uint8).reshape(4, 64)

    blob, *_ = backend._preprocess(rgb, 64, "rgb")
    backend._run_inference(blob.numpy())

    val_preproc = backend._get_val_preprocessor(img_size=64)
    val_img, _ = val_preproc(
        np.ascontiguousarray(rgb[..., ::-1]), np.zeros((0, 5)), (64, 64)
    )
    backend._forward(torch.from_numpy(np.asarray(val_img, np.float32)).unsqueeze(0))

    (predict_mode, predict_px), (val_mode, val_px) = seen
    assert predict_mode == val_mode == "RGB"
    assert val_px[0, 0].tolist() == [200, 100, 50]
    np.testing.assert_array_equal(val_px, predict_px)


@pytest.mark.parametrize(
    "family", ["libreyolo26", "yolo9", "yolo9_p2", "yolo9_e2e", "rtdetr", "rfdetr"]
)
def test_val_and_predict_feed_coreml_identical_pixels_when_resized(family):
    """Families whose native predict() and val() share OpenCV linear resize
    must feed CoreML byte-identical pixels even on a non-square downscale."""
    seen = []
    backend = _make_stub_coreml_backend(family, seen)
    rgb = np.random.default_rng(1).integers(0, 256, (91, 137, 3), np.uint8)

    blob, *_ = backend._preprocess(rgb, 64, "rgb")
    backend._run_inference(blob.numpy())

    val_preproc = backend._get_val_preprocessor(img_size=64)
    val_img, _ = val_preproc(
        np.ascontiguousarray(rgb[..., ::-1]), np.zeros((0, 5)), (64, 64)
    )
    backend._forward(torch.from_numpy(np.asarray(val_img, np.float32)).unsqueeze(0))

    (predict_mode, predict_px), (val_mode, val_px) = seen
    assert predict_mode == val_mode == "RGB"
    np.testing.assert_array_equal(val_px, predict_px)


@pytest.mark.parametrize("family", ["rtdetr", "yolox", "rfdetr"])
def test_val_forward_batched_feeds_exact_rgb_pixels(family):
    """Batched val() falls back to per-image CoreML calls and must invert each
    image's pixels accurately across the batch."""
    seen = []
    backend = _make_stub_coreml_backend(family, seen)
    val_preproc = backend._get_val_preprocessor(img_size=64)

    pixels = [(200, 100, 50), (30, 180, 240)]
    batch = []
    for px in pixels:
        rgb = np.full((64, 64, 3), px, dtype=np.uint8)
        val_img, _ = val_preproc(
            np.ascontiguousarray(rgb[..., ::-1]), np.zeros((0, 5)), (64, 64)
        )
        batch.append(np.asarray(val_img, np.float32))

    outputs = backend._forward(torch.from_numpy(np.stack(batch, axis=0)))

    assert len(outputs) == 1
    assert tuple(outputs[0].shape) == (2, 1)
    assert len(seen) == 2
    for (mode, arr), expected_px in zip(seen, pixels):
        assert mode == "RGB"
        assert arr[10, 10].tolist() == list(expected_px)


@pytest.mark.parametrize("family", ["yolo9", "rtdetr", "yolox", "rfdetr"])
def test_val_and_predict_grayscale_feed_coreml_identical_pixels(family):
    """Grayscale validation carries three identical channels through the val
    preprocessor; _forward must un-normalize before _fold_channels averages
    them down to a single 'L' plane."""
    seen = []
    backend = _make_stub_coreml_backend(family, seen, input_channels=1)
    gray = np.random.default_rng(1).integers(0, 256, (64, 64), np.uint8)
    gray[0, 0] = 173
    rgb_gray = np.repeat(gray[..., None], 3, axis=2)

    blob, *_ = backend._preprocess(rgb_gray, 64, "rgb")
    backend._run_inference(backend._fold_channels(blob.numpy()))

    val_preproc = backend._get_val_preprocessor(img_size=64)
    val_img, _ = val_preproc(
        np.ascontiguousarray(rgb_gray[..., ::-1]), np.zeros((0, 5)), (64, 64)
    )
    backend._forward(torch.from_numpy(np.asarray(val_img, np.float32)).unsqueeze(0))

    (predict_mode, predict_px), (val_mode, val_px) = seen
    assert predict_mode == val_mode == "L"
    assert int(val_px[0, 0]) == 173
    np.testing.assert_array_equal(val_px, predict_px)


def test_coreml_export_raises_clear_error_when_jit_trace_missing(
    tmp_path, monkeypatch
):
    from libreyolo.export import coreml as coreml_mod

    _patch_ct(monkeypatch)
    monkeypatch.delattr(torch.jit, "trace", raising=False)
    prepare_spy = MagicMock(
        side_effect=AssertionError("model must not be mutated before jit.trace check")
    )
    monkeypatch.setattr(coreml_mod, "_prepare_rtdetr_static_eval", prepare_spy)
    model = torch.nn.Conv2d(3, 3, 1).eval()
    dummy = torch.zeros(1, 3, 32, 32)
    with pytest.raises(RuntimeError, match="torch<2.16"):
        coreml_mod.export_coreml(
            model,
            dummy,
            output_path=str(tmp_path / "model.mlpackage"),
            model_family="rtdetr",
        )
    prepare_spy.assert_not_called()


def test_coreml_public_exporter_rejects_missing_jit_trace_before_lora_merge(
    tmp_path, monkeypatch
):
    from libreyolo.export.exporter import BaseExporter, CoreMLExporter
    from libreyolo.training import lora as lora_mod

    monkeypatch.delattr(torch.jit, "trace", raising=False)
    monkeypatch.setattr(BaseExporter, "_preflight", lambda self, **kw: None)
    merge_spy = MagicMock(
        side_effect=AssertionError("LoRA adapters must not be merged before jit.trace check")
    )
    monkeypatch.setattr(lora_mod, "module_has_lora", lambda _m: True)
    monkeypatch.setattr(lora_mod, "merge_lora_adapters", merge_spy)

    wrapper = MagicMock()
    wrapper.model = torch.nn.Conv2d(3, 3, 1).eval()
    wrapper._get_model_name.return_value = "rfdetr"
    wrapper.task = "detect"
    exporter = CoreMLExporter(wrapper)

    with pytest.raises(RuntimeError, match="torch<2.16"):
        exporter(output_path=str(tmp_path / "model.mlpackage"))
    merge_spy.assert_not_called()
