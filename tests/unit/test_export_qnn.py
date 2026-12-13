"""Hermetic unit tests for Qualcomm QNN export and QnnBackend."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from libreyolo.backends.qnn import QnnBackend, is_qnn_onnx_model
from libreyolo.export import qnn as qnn_module
from libreyolo.export.exporter import BaseExporter, QnnExporter

pytestmark = pytest.mark.unit


def _make_dummy_onnx(
    path: Path,
    *,
    input_shape: list[int] = (1, 32, 32, 3),
    output_shape: list[int] = (1, 84, 21),
    metadata: dict[str, str] | None = None,
    ep_context: bool = False,
) -> Path:
    """Create a tiny valid ONNX (or EPContext-style) file on disk."""
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, list(input_shape))
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, list(output_shape))
    if ep_context:
        node = helper.make_node(
            "EPContext",
            inputs=["images"],
            outputs=["output"],
            domain="com.microsoft",
            source="QNNExecutionProvider",
            ep_cache_context=b"fake_qnn_context",
            embed_mode=1,
        )
        opsets = [
            helper.make_opsetid("", 20),
            helper.make_opsetid("com.microsoft", 1),
        ]
    else:
        node = helper.make_node("Identity", inputs=["images"], outputs=["output"])
        opsets = [helper.make_opsetid("", 20)]
    graph = helper.make_graph([node], "test_graph", [inp], [out])
    model = helper.make_model(graph, opset_imports=opsets)
    if metadata:
        for key, value in metadata.items():
            entry = model.metadata_props.add()
            entry.key = str(key)
            entry.value = str(value)
    onnx.save(model, str(path))
    return path


class _TinyConvModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _FakeModelWrapper:
    FAMILY = "yolo9"
    SUPPORTED_TASKS = ("detect",)
    DEFAULT_TASK = "detect"
    FILENAME_PREFIX = "LibreYOLO9"

    def __init__(self, family: str = "yolo9", size: str = "t", task: str = "detect"):
        self.FAMILY = family
        self.size = size
        self.task = task
        self.nb_classes = 80
        self.names = {i: f"cls_{i}" for i in range(80)}
        self.device = torch.device("cpu")
        self.model = _TinyConvModel().eval()
        self.model_path = f"weights/LibreYOLO9{size}.pt"

    def _get_model_name(self) -> str:
        return self.FAMILY

    def _get_input_size(self) -> int:
        return 32


# =============================================================================
# Registration & Target / Precision resolution
# =============================================================================


def test_qnn_exporter_is_registered():
    assert BaseExporter._registry["qnn"] is QnnExporter
    assert QnnExporter.suffix == "_qnn.onnx"
    assert QnnExporter.supports_int8 is True
    assert QnnExporter.supports_fp16 is True


@pytest.mark.parametrize(
    ("raw_name", "expected_name", "expected_soc", "expected_arch", "fp16"),
    [
        (None, "73", "43", "73", True),
        ("73", "73", "43", "73", True),
        (73, "73", "43", "73", True),
        ("v73", "73", "43", "73", True),
        ("V79", "79", "69", "79", True),
        ("Snapdragon 8 Elite", "79", "69", "79", True),
        ("Arduino VENTUNO Q", "iq-8275", "82", "75", True),
        ("rb3_gen_2", "qcs6490", "35", "68", False),
        ("81", "81", "87", "81", True),
        ("85", "85", "103", None, True),
        ("sc8380xp", "sc8380xp", "60", "73", True),
        ("x-elite", "sc8380xp", "60", "73", True),
        ("sc8480xp", "sc8480xp", "88", "81", True),
        ("iq-8275", "iq-8275", "82", "75", True),
        ("qcs8275", "iq-8275", "82", "75", True),
        ("ventuno-q", "iq-8275", "82", "75", True),
        ("iq-9075", "iq-9075", "77", "73", True),
        ("qcs6490", "qcs6490", "35", "68", False),
        ("rb3gen2", "qcs6490", "35", "68", False),
        ("v68", "68", "30", "68", False),
    ],
)
def test_resolve_qnn_target(raw_name, expected_name, expected_soc, expected_arch, fp16):
    resolved = qnn_module.resolve_qnn_target(name=raw_name)
    assert resolved.name == expected_name
    assert resolved.soc_model == expected_soc
    assert resolved.htp_arch == expected_arch
    assert resolved.supports_fp16 is fp16


def test_resolve_qnn_target_conflicts_and_unknown():
    with pytest.raises(ValueError, match="Conflicting QNN targets"):
        qnn_module.resolve_qnn_target(name="73", target="79")
    # Same canonical target via alias is accepted
    assert qnn_module.resolve_qnn_target(name="v79", target="8elite").name == "79"
    with pytest.raises(ValueError, match="Unsupported QNN target"):
        qnn_module.resolve_qnn_target(name="rk3588")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "fp16"),
        ({"quantize": "w8a16"}, "w8a16"),
        ({"quantize": "W8A16"}, "w8a16"),
        ({"int8": True}, "w8a16"),
        ({"quantize": "w8a16", "int8": True}, "w8a16"),
        ({"quantize": "W8A8"}, "w8a8"),
        ({"quantize": 8}, "w8a8"),
        ({"quantize": "8", "int8": True}, "w8a8"),
        ({"quantize": 16}, "fp16"),
        ({"quantize": "16"}, "fp16"),
        ({"quantize": "fp16"}, "fp16"),
        ({"half": True}, "fp16"),
        ({"quantize": 16, "half": True}, "fp16"),
    ],
)
def test_resolve_qnn_precision_valid(kwargs, expected):
    target = qnn_module.resolve_qnn_target(name="73")
    assert qnn_module.resolve_qnn_precision(target=target, **kwargs) == expected


@pytest.mark.parametrize(
    ("kwargs", "target_name", "match"),
    [
        ({"half": True, "int8": True}, "73", "cannot combine"),
        ({"quantize": "fp16", "int8": True}, "73", "conflicts"),
        ({"quantize": "w8a16", "half": True}, "73", "conflicts"),
        ({"quantize": "w8a8", "half": True}, "73", "conflicts"),
        ({"quantize": 32}, "73", "Unsupported QNN quantize"),
        ({"quantize": "fp32"}, "73", "Unsupported QNN quantize"),
        ({"half": True}, "68", "does not support FP16"),
        ({"quantize": 16}, "qcs6490", "does not support FP16"),
    ],
)
def test_resolve_qnn_precision_invalid(kwargs, target_name, match):
    target = qnn_module.resolve_qnn_target(name=target_name)
    with pytest.raises(ValueError, match=match):
        qnn_module.resolve_qnn_precision(target=target, **kwargs)


# =============================================================================
# Preflight & Parameter Guards
# =============================================================================


def test_qnn_exporter_rejects_dynamic_batch_and_opset():
    exporter = QnnExporter(_FakeModelWrapper())
    with pytest.raises(ValueError, match="static input shapes"):
        exporter(dynamic=True)
    with pytest.raises(ValueError, match="batch must be >= 1"):
        exporter(batch=0)
    with pytest.raises(ValueError, match="opset >= 13"):
        exporter(opset=12)


def _capture_qnn_precision(monkeypatch, family, task="detect", **kwargs):
    captured = {}

    def fake_call(self, **kw):
        captured.update(half=kw["half"], int8=kw["int8"])
        return "out.onnx"

    monkeypatch.setattr(BaseExporter, "__call__", fake_call)
    QnnExporter(_FakeModelWrapper(family=family, task=task))(**kwargs)
    return captured


def test_qnn_default_precision_follows_registry(monkeypatch, caplog):
    for family in ("yolo9", "rfdetr"):
        assert _capture_qnn_precision(monkeypatch, family) == {
            "half": True,
            "int8": False,
        }
        for options in ({"data": "custom.yaml"}, {"int8": True}, {"name": "68"}):
            assert _capture_qnn_precision(monkeypatch, family, **options) == {
                "half": False,
                "int8": True,
            }
    # FP16-only pair (W8A16 loses parity) defaults to FP16 on an FP16 target.
    assert _capture_qnn_precision(monkeypatch, "rtmdet", name="79") == {
        "half": True,
        "int8": False,
    }
    # ...and refuses an HTP v68 target unless W8A16 is asked for explicitly.
    with pytest.raises(ValueError, match="validated only in FP16"):
        _capture_qnn_precision(monkeypatch, "rtmdet", name="qcs6490")
    with caplog.at_level("WARNING"):
        assert _capture_qnn_precision(
            monkeypatch, "rtmdet", name="qcs6490", quantize="w8a16"
        ) == {"half": False, "int8": True}
    assert "not validated" in caplog.text


@pytest.mark.parametrize(
    "family,task",
    [("yolonas", "pose"), ("ben2", "matte"), ("rfdetr", "pose"), ("gtr", "segment")],
)
def test_qnn_no_implicit_unvalidated_w8a16(monkeypatch, caplog, family, task):
    with pytest.raises(ValueError, match="v69"):
        _capture_qnn_precision(monkeypatch, family, task, name="qcs6490")
    assert _capture_qnn_precision(monkeypatch, family, task, name="79")["half"]
    with caplog.at_level("WARNING"):
        _capture_qnn_precision(monkeypatch, family, task, name="qcs6490", int8=True)
    assert "not validated" in caplog.text


def test_qnn_does_not_ignore_calibration(monkeypatch):
    with pytest.raises(ValueError, match="does not use calibration"):
        _capture_qnn_precision(monkeypatch, "yolo9", half=True, data="custom.yaml")
    with pytest.raises(ValueError, match="no validated W8A16"):
        _capture_qnn_precision(monkeypatch, "rfdetr", "pose", data="custom.yaml")


def test_qnn_verify_before_replacing_artifact(monkeypatch, tmp_path):
    model = _FakeModelWrapper()
    exporter = QnnExporter(model)
    destination = tmp_path / "custom.onnx"
    destination.write_bytes(b"old")
    model._last_export_imgsz = (32, 32)

    def stage(self, **kw):
        Path(kw["output_path"]).write_bytes(b"new")
        return kw["output_path"]

    monkeypatch.setattr(BaseExporter, "__call__", stage)
    check = MagicMock(side_effect=RuntimeError("parity failed"))
    monkeypatch.setattr(qnn_module, "verify_qnn_detections", check)
    with pytest.raises(RuntimeError, match="parity failed"):
        exporter(output_path=str(destination), verify=True)
    assert destination.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [destination]
    check.side_effect = None
    assert exporter(output_path=str(destination), verify=True) == str(destination)
    assert destination.read_bytes() == b"new"
    with pytest.raises(ValueError, match="requires verify"):
        exporter(verify_input="image.jpg")
    with pytest.raises(NotImplementedError, match="detection only"):
        QnnExporter(_FakeModelWrapper(task="segment"))(verify=True)


def test_qnn_verify_checks_unique_detections_and_classes(monkeypatch):
    def results(classes):
        r = MagicMock()
        r.__len__.return_value = len(classes)
        r.boxes.xyxy = torch.tensor([[0, 0, 12, 12]] * len(classes))
        r.boxes.cls = torch.tensor(classes)
        return r

    model = MagicMock()
    backend = MagicMock()
    monkeypatch.setattr("libreyolo.backends.qnn.QnnBackend", lambda path: backend)

    def check():
        qnn_module.verify_qnn_detections(model, "model.onnx", "sample.jpg", (32, 32))

    model.predict.return_value = results([])
    with pytest.raises(ValueError, match="native detection"):
        check()
    model.predict.return_value = results([0, 0])
    backend.predict.return_value = results([0, 1])
    for precision, hint in [
        ("w8a8", "quantize='w8a16'"),
        ("w8a16", "FP16 on HTP v69"),
        ("fp16", "verify_input"),
    ]:
        backend.qnn_precision = precision
        with pytest.raises(RuntimeError, match=f"1/2.*{hint}"):
            check()
    backend.predict.return_value = results([])
    with pytest.raises(RuntimeError, match="0/2"):
        check()
    backend.predict.return_value = results([0, 0])
    check()
    # The first native box matches either candidate, the second only the first.
    model.predict.return_value.boxes.xyxy = torch.tensor([[3, 0, 15, 12], [6, 0, 18, 12]])
    backend.predict.return_value.boxes.xyxy = torch.tensor([[3, 0, 15, 12], [0, 0, 12, 12]])
    check()


def test_qnn_calibration_uses_fixed_canvas_for_fcos_and_retinanet():
    for family, fixed in (("fcos", True), ("retinanet", True), ("yolo9", False)):
        wrapper = _FakeModelWrapper(family=family)

        def preprocess(img, fixed_canvas=False):
            return fixed_canvas

        wrapper._get_preprocess_numpy = lambda preprocess=preprocess: preprocess
        fn = QnnExporter(wrapper)._calibration_preprocess_numpy()
        assert fn(None) is fixed


def test_qnn_precision_support_follows_registry():
    from libreyolo.export.support import precision_support

    # GTR is FP32-only elsewhere, but its QNN rows are validated in FP16.
    assert precision_support("rfdetr", "pose", "qnn") == (True, False)
    assert precision_support("gtr", "detect", "qnn") == (True, False)
    assert precision_support("gtr", "detect", "onnx") == (False, False)
    assert precision_support("rtmdet", "detect", "qnn") == (True, False)
    assert precision_support("yolo9", "detect", "qnn") == (True, True)


def test_qnn_backend_declares_fixed_input_shape():
    from libreyolo.backends.qnn import QnnBackend

    # Restoration families pad and crop into the static QNN canvas.
    assert QnnBackend.fixed_input_shape is True


def test_qnn_exporter_auto_output_path():
    exporter = QnnExporter(_FakeModelWrapper())
    assert Path(exporter._auto_output_path(half=False, int8=True)) == Path(
        "weights/LibreYOLO9t_73_w8a16_qnn.onnx"
    )
    assert Path(exporter._auto_output_path(half=True, int8=False)) == Path(
        "weights/LibreYOLO9t_73_fp16_qnn.onnx"
    )


def test_qnn_preflight_platform_and_dependency_checks(monkeypatch):
    monkeypatch.setattr(
        qnn_module, "sys", types.SimpleNamespace(platform="darwin", version_info=(3, 12, 0))
    )
    with pytest.raises(ImportError, match="does not publish macOS wheels"):
        qnn_module.check_qnn_export_available()

    monkeypatch.setattr(
        qnn_module, "sys", types.SimpleNamespace(platform="linux", version_info=(3, 10, 12))
    )
    with pytest.raises(ImportError, match="Python 3.11 or newer"):
        qnn_module.check_qnn_export_available()

    monkeypatch.setattr(
        qnn_module, "sys", types.SimpleNamespace(platform="linux", version_info=(3, 11, 9))
    )
    monkeypatch.setattr(
        qnn_module.importlib.util,
        "find_spec",
        lambda name: None if name == "onnxruntime_qnn" else object(),
    )
    with pytest.raises(ImportError, match='libreyolo\\[qnn\\]'):
        qnn_module.check_qnn_export_available()


def test_qnn_exporter_rejects_nms_before_sdk(monkeypatch):
    exporter = QnnExporter(_FakeModelWrapper())
    with pytest.raises(NotImplementedError, match="embedded NMS"):
        exporter._preflight(half=False, int8=True, data=None, nms=True)


# =============================================================================
# Mocked End-to-End Export (W8A16 & FP16)
# =============================================================================


def _install_fake_ort_qnn(monkeypatch, captured: dict):
    """Install fake onnxruntime + onnxruntime_qnn + quantization modules."""
    monkeypatch.setattr(
        qnn_module, "sys", types.SimpleNamespace(platform="linux", version_info=(3, 11, 9))
    )
    monkeypatch.setattr(qnn_module, "_QNN_EP_REGISTERED", False)

    class _FakeEpDevice:
        ep_name = "QNNExecutionProvider"

    class _FakeSessionOptions:
        def __init__(self):
            self.config_entries = {}
            self.providers = []

        def add_session_config_entry(self, key, value):
            self.config_entries[key] = value

        def add_provider_for_devices(self, devices, opts):
            self.providers.append((devices, dict(opts)))

    class _FakeInferenceSession:
        def __init__(self, model_path, sess_options=None, **kwargs):
            captured["compile_source"] = model_path
            captured["config_entries"] = dict(sess_options.config_entries)
            captured["provider_options"] = dict(sess_options.providers[0][1])
            ctx_path = Path(sess_options.config_entries["ep.context_file_path"])
            src_proto = onnx.load(model_path)
            in_dims = [
                d.dim_value for d in src_proto.graph.input[0].type.tensor_type.shape.dim
            ]
            captured["compiled_input_shape"] = in_dims
            _make_dummy_onnx(ctx_path, input_shape=in_dims, ep_context=True)

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.__version__ = "1.32.0"
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.InferenceSession = _FakeInferenceSession
    fake_ort.register_execution_provider_library = lambda name, path: captured.setdefault(
        "registered", []
    ).append((name, path))
    fake_ort.get_ep_devices = lambda: [_FakeEpDevice()]

    class _FakeQuantType:
        QUInt16 = "QUInt16"
        QUInt8 = "QUInt8"
        QInt8 = "QInt8"

    class _FakeCalibrationMethod:
        MinMax = "MinMax"
        Entropy = "Entropy"
        Percentile = "Percentile"

    fake_quant = types.ModuleType("onnxruntime.quantization")
    fake_quant.QuantType = _FakeQuantType
    fake_quant.CalibrationMethod = _FakeCalibrationMethod

    def _fake_quantize(src, dst, config):
        captured["quantize_src"] = src
        captured["quantize_config"] = config
        Path(dst).write_bytes(Path(src).read_bytes())

    fake_quant.quantize = _fake_quantize

    fake_shape_infer = types.ModuleType("onnxruntime.quantization.shape_inference")

    def _fake_quant_pre_process(src, dst, **kwargs):
        captured["quant_pre_processed"] = True
        Path(dst).write_bytes(Path(src).read_bytes())

    fake_shape_infer.quant_pre_process = _fake_quant_pre_process

    fake_ep_pkg = types.ModuleType("onnxruntime.quantization.execution_providers")
    fake_qnn_quant = types.ModuleType("onnxruntime.quantization.execution_providers.qnn")

    def _fake_preprocess(src, dst):
        captured["preprocessed"] = True
        return False

    def _fake_qdq_config(src, reader, **kwargs):
        batches = []
        while True:
            item = reader.get_next()
            if item is None:
                break
            batches.append(item)
        captured["calib_batches"] = batches
        captured["qdq_kwargs"] = kwargs
        return {"src": src, **kwargs}

    fake_qnn_quant.qnn_preprocess_model = _fake_preprocess
    fake_qnn_quant.get_qnn_qdq_config = _fake_qdq_config

    fake_qnn_ep = types.ModuleType("onnxruntime_qnn")
    fake_qnn_ep.EP_NAME = "QNNExecutionProvider"
    fake_qnn_ep.get_ep_name = lambda: "QNNExecutionProvider"
    fake_qnn_ep.get_library_path = lambda: "/fake/libonnxruntime_providers_qnn.so"
    fake_qnn_ep.get_qnn_htp_path = lambda: "/fake/libQnnHtp.so"

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant)
    monkeypatch.setitem(
        sys.modules, "onnxruntime.quantization.shape_inference", fake_shape_infer
    )
    monkeypatch.setitem(
        sys.modules, "onnxruntime.quantization.execution_providers", fake_ep_pkg
    )
    monkeypatch.setitem(
        sys.modules, "onnxruntime.quantization.execution_providers.qnn", fake_qnn_quant
    )
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", fake_qnn_ep)
    monkeypatch.setattr(qnn_module.importlib.util, "find_spec", lambda name: object())


def test_export_qnn_w8a16_nhwc_metadata_roundtrip(monkeypatch, tmp_path):
    captured: dict = {}
    _install_fake_ort_qnn(monkeypatch, captured)

    model = _TinyConvModel().eval()
    dummy = torch.zeros(1, 3, 32, 32)
    calib = [np.zeros((1, 3, 32, 32), dtype=np.float32) for _ in range(2)]
    out_path = tmp_path / "model_qnn.onnx"

    result = qnn_module.export_qnn(
        model,
        dummy,
        output_path=str(out_path),
        target=qnn_module.resolve_qnn_target(name="79"),
        precision="w8a16",
        simplify=False,
        metadata={"model_family": "yolo9", "size": "t", "task": "detect", "nc": "80"},
        calibration_data=calib,
    )

    assert Path(result) == out_path
    assert out_path.is_file()
    assert captured["compiled_input_shape"] == [1, 32, 32, 3]
    assert captured["quant_pre_processed"] is True
    assert captured["preprocessed"] is True
    assert len(captured["calib_batches"]) == 2
    assert captured["calib_batches"][0]["images"].shape == (1, 32, 32, 3)
    assert captured["qdq_kwargs"]["activation_type"] == "QUInt16"
    assert captured["qdq_kwargs"]["weight_type"] == "QInt8"
    assert captured["qdq_kwargs"]["per_channel"] is True
    assert captured["config_entries"]["ep.context_enable"] == "1"
    assert captured["config_entries"]["ep.context_embed_mode"] == "1"
    assert captured["provider_options"]["soc_model"] == "69"
    assert captured["provider_options"]["htp_arch"] == "79"
    assert "enable_htp_fp16_precision" not in captured["provider_options"]

    proto = onnx.load(str(out_path))
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["format"] == "qnn"
    assert meta["input_layout"] == "nhwc"
    assert meta["qnn_target"] == "79"
    assert meta["qnn_soc_model"] == "69"
    assert meta["qnn_precision"] == "w8a16"
    assert meta["model_family"] == "yolo9"


def test_export_qnn_fp16_v85_omits_htp_arch_and_sets_soc_model(monkeypatch, tmp_path):
    captured: dict = {}
    _install_fake_ort_qnn(monkeypatch, captured)

    model = _TinyConvModel().eval()
    dummy = torch.zeros(1, 3, 32, 32)
    out_path = tmp_path / "model_fp16_qnn.onnx"

    qnn_module.export_qnn(
        model,
        dummy,
        output_path=str(out_path),
        target=qnn_module.resolve_qnn_target(name="85"),
        precision="fp16",
        simplify=False,
        metadata={"model_family": "yolo9", "size": "t", "task": "detect", "nc": "80"},
        calibration_data=None,
    )

    assert "preprocessed" not in captured
    assert captured["provider_options"]["soc_model"] == "103"
    assert "htp_arch" not in captured["provider_options"]
    assert captured["provider_options"]["enable_htp_fp16_precision"] == "1"

    proto = onnx.load(str(out_path))
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["qnn_precision"] == "fp16"
    assert meta["qnn_target"] == "85"
    assert meta["half"] == "True"


# =============================================================================
# Detection & QnnBackend Inference / Routing
# =============================================================================


def test_is_qnn_onnx_model_suffix_and_renamed_epcontext(tmp_path):
    assert not is_qnn_onnx_model(tmp_path / "missing_qnn.onnx")

    plain = _make_dummy_onnx(tmp_path / "ordinary_qnn.onnx", ep_context=False)
    assert is_qnn_onnx_model(plain) is False

    renamed_ep = _make_dummy_onnx(
        tmp_path / "aihub_compiled.onnx",
        input_shape=[1, 3, 32, 32],
        ep_context=True,
    )
    assert is_qnn_onnx_model(renamed_ep) is True

    renamed_meta = _make_dummy_onnx(
        tmp_path / "renamed_meta.onnx",
        metadata={"format": "qnn", "qnn_target": "73"},
        ep_context=False,
    )
    assert is_qnn_onnx_model(renamed_meta) is True


def _install_fake_qnn_runtime(
    monkeypatch,
    *,
    input_shape,
    metadata,
    run_recorder,
    input_name: str = "images",
    output_specs: list[tuple[str, list[int]]] | None = None,
):
    from libreyolo.backends import qnn as backend_mod

    monkeypatch.setattr(
        backend_mod,
        "sys",
        types.SimpleNamespace(platform="linux", version_info=(3, 11, 9)),
    )
    monkeypatch.setattr(backend_mod, "_QNN_EP_REGISTERED", False)

    effective_outputs = output_specs or [("output", [input_shape[0], 84, 21])]

    class _FakeEpDevice:
        ep_name = "QNNExecutionProvider"

    class _FakeIO:
        def __init__(self, name, shape, type_str="tensor(float)"):
            self.name = name
            self.shape = list(shape)
            self.type = type_str

    class _FakeMeta:
        def __init__(self, m):
            self.custom_metadata_map = dict(m)

    class _FakeSessionOptions:
        def __init__(self):
            self.providers = []

        def add_provider_for_devices(self, devices, opts):
            self.providers.append((devices, dict(opts)))

    class _FakeSession:
        def __init__(self, path, sess_options=None):
            run_recorder["provider_opts"] = dict(sess_options.providers[0][1])

        def get_inputs(self):
            return [_FakeIO(input_name, input_shape)]

        def get_outputs(self):
            return [_FakeIO(name, shape) for name, shape in effective_outputs]

        def get_modelmeta(self):
            return _FakeMeta(metadata)

        def run(self, output_names, feeds):
            arr = feeds[input_name]
            run_recorder.setdefault("inputs", []).append(arr.copy())
            return [
                np.ones((arr.shape[0], *shape[1:]), dtype=np.float32)
                for _, shape in effective_outputs
            ]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = _FakeSessionOptions
    fake_ort.InferenceSession = _FakeSession
    fake_ort.register_execution_provider_library = lambda *a, **kw: None
    fake_ort.get_ep_devices = lambda: [_FakeEpDevice()]

    fake_qnn_ep = types.ModuleType("onnxruntime_qnn")
    fake_qnn_ep.get_ep_name = lambda: "QNNExecutionProvider"
    fake_qnn_ep.get_library_path = lambda: "/fake/libonnxruntime_providers_qnn.so"
    fake_qnn_ep.get_qnn_htp_path = lambda: "/fake/libQnnHtp.so"
    fake_qnn_ep.get_qnn_cpu_path = lambda: "/fake/libQnnCpu.so"
    fake_qnn_ep.get_qnn_gpu_path = lambda: "/fake/libQnnGpu.so"

    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "onnxruntime_qnn", fake_qnn_ep)


def test_qnn_backend_nhwc_transpose_and_fixed_size_check(monkeypatch, tmp_path):
    model_file = _make_dummy_onnx(tmp_path / "det_qnn.onnx", ep_context=True)
    rec: dict = {}
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[1, 64, 48, 3],
        metadata={
            "model_family": "yolo9",
            "size": "t",
            "task": "detect",
            "nc": "80",
            "input_layout": "nhwc",
            "qnn_target": "79",
            "qnn_precision": "w8a16",
        },
        run_recorder=rec,
    )

    backend = QnnBackend(str(model_file))
    assert backend.input_layout == "nhwc"
    assert backend.imgsz == (64, 48)
    assert backend._fixed_input_hw == (64, 48)
    assert backend.qnn_target == "79"
    assert backend.qnn_precision == "w8a16"
    assert backend.device == "qnn:htp"

    blob = np.arange(1 * 3 * 64 * 48, dtype=np.float32).reshape(1, 3, 64, 48)
    outs = backend._run_inference(blob)
    assert outs[0].shape == (1, 84, 21)
    assert rec["inputs"][0].shape == (1, 64, 48, 3)
    np.testing.assert_array_equal(rec["inputs"][0], np.transpose(blob, (0, 2, 3, 1)))

    with pytest.raises(ValueError, match="fixed 64x48 input"):
        backend._run_inference(np.zeros((1, 3, 32, 32), dtype=np.float32))


def test_qnn_backend_nchw_and_static_batch_padding_chunking(monkeypatch, tmp_path):
    model_file = _make_dummy_onnx(
        tmp_path / "aihub.onnx", input_shape=[2, 3, 64, 64], ep_context=True
    )
    rec: dict = {}
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[2, 3, 64, 64],
        metadata={
            "model_family": "yolo9",
            "size": "t",
            "task": "detect",
            "nc": "80",
        },
        run_recorder=rec,
    )

    backend = QnnBackend(str(model_file), device="cpu")
    assert backend.input_layout == "nchw"
    assert backend.imgsz == 64
    assert backend.device == "qnn:cpu"
    assert rec["provider_opts"]["backend_path"] == "/fake/libQnnCpu.so"

    # Batch 1 -> padded to 2 -> sliced back to 1
    out1 = backend._run_inference(np.zeros((1, 3, 64, 64), dtype=np.float32))
    assert out1[0].shape == (1, 84, 21)
    assert rec["inputs"][-1].shape == (2, 3, 64, 64)

    # Batch 5 -> chunked into 2 + 2 + padded 1 -> concatenated back to 5
    rec["inputs"].clear()
    out5 = backend._run_inference(np.zeros((5, 3, 64, 64), dtype=np.float32))
    assert out5[0].shape == (5, 84, 21)
    assert [arr.shape for arr in rec["inputs"]] == [
        (2, 3, 64, 64),
        (2, 3, 64, 64),
        (2, 3, 64, 64),
    ]


def test_factory_dispatches_qnn_onnx_to_qnn_backend(monkeypatch, tmp_path):
    from libreyolo import LibreYOLO
    from libreyolo.backends import qnn as qnn_backend_mod

    sentinel = MagicMock(name="qnn_backend_instance")
    captured = {}

    def _fake_qnn_cls(path, nb_classes=None, device="auto", task=None):
        captured.update(path=path, nb_classes=nb_classes, device=device, task=task)
        return sentinel

    monkeypatch.setattr(qnn_backend_mod, "QnnBackend", _fake_qnn_cls)

    qnn_file = _make_dummy_onnx(tmp_path / "LibreYOLO9t_qnn.onnx", ep_context=True)
    result = LibreYOLO(str(qnn_file))
    assert result is sentinel
    assert captured["path"] == str(qnn_file)

    # Renamed EPContext file also routes to QnnBackend
    renamed = _make_dummy_onnx(tmp_path / "custom_compiled.onnx", ep_context=True)
    result2 = LibreYOLO(str(renamed))
    assert result2 is sentinel
    assert captured["path"] == str(renamed)

    # task='embed' on a QNN ONNX model must route to QnnBackend, not LibreFaceEmbedder
    captured.clear()
    embed_qnn = _make_dummy_onnx(tmp_path / "clip_qnn.onnx", ep_context=True)
    result3 = LibreYOLO(str(embed_qnn), task="embed")
    assert result3 is sentinel
    assert captured["path"] == str(embed_qnn)
    assert captured["task"] == "embed"


def test_is_qnn_onnx_model_handles_empty_and_chunk_fallback(monkeypatch, tmp_path):
    import mmap

    from libreyolo.backends.qnn import is_qnn_onnx_model

    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    assert is_qnn_onnx_model(empty) is False

    renamed = _make_dummy_onnx(tmp_path / "renamed_compiled.onnx", ep_context=True)
    plain = _make_dummy_onnx(tmp_path / "plain.onnx", ep_context=False)

    # Force mmap failure to exercise the bounded chunk-scan fallback path
    def _fail_mmap(*args, **kwargs):
        raise OSError("mmap unavailable")

    monkeypatch.setattr(mmap, "mmap", _fail_mmap)
    assert is_qnn_onnx_model(renamed) is True
    assert is_qnn_onnx_model(plain) is False


def test_rfdetr_multi_output_qnn_export_and_backend_reload(monkeypatch, tmp_path):
    """Verify flagship RF-DETR multi-output (dets, labels) contract end to end."""
    import onnx
    import torch
    from onnx import TensorProto, helper

    from libreyolo.backends.qnn import QnnBackend
    from libreyolo.export.exporter import QnnExporter

    class _DummyRFDETRModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, x):
            pooled = self.conv(x).mean(dim=(2, 3))
            dets = pooled.unsqueeze(1).repeat(1, 5, 1)  # (B, 5, 4)
            labels = torch.zeros((x.shape[0], 5, 91), dtype=x.dtype)
            return dets, labels

    class _DummyRFDETRWrapper:
        model_family = "rfdetr"
        size = "n"
        task = "detect"
        nb_classes = 80

        def __init__(self):
            self.names = {i: f"cls_{i}" for i in range(80)}
            self.model = _DummyRFDETRModule().eval()

        def _get_input_size(self):
            return 64

        def _get_model_name(self):
            return "rfdetr"

        def _get_onnx_output_names(self):
            return ["dets", "labels"]

    wrapper = _DummyRFDETRWrapper()

    def _fake_export_onnx(
        nn_model,
        dummy,
        *,
        output_path,
        opset=17,
        simplify=True,
        dynamic=False,
        half=False,
        metadata=None,
        **kwargs,
    ):
        assert metadata is not None and metadata["model_family"] == "rfdetr"
        shape = list(dummy.shape)
        in_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)
        out_dets = helper.make_tensor_value_info("dets", TensorProto.FLOAT, [shape[0], 5, 4])
        out_labels = helper.make_tensor_value_info("labels", TensorProto.FLOAT, [shape[0], 5, 91])
        node = helper.make_node("Identity", ["input"], ["dets"])
        graph = helper.make_graph([node], "rfdetr", [in_info], [out_dets, out_labels])
        model_proto = helper.make_model(graph)
        onnx.save(model_proto, output_path)
        return output_path

    def _fake_compile_qnn_context(input_onnx_path, output_qnn_onnx_path, *, metadata, **kwargs):
        from libreyolo.export.onnx import embed_onnx_metadata

        proto = onnx.load(input_onnx_path)
        ep_node = helper.make_node(
            "EPContext",
            [proto.graph.input[0].name],
            [o.name for o in proto.graph.output],
            domain="com.microsoft",
            source="QNNExecutionProvider",
            embed_mode=1,
            ep_cache_context="fake_qnn_context",
        )
        graph = helper.make_graph([ep_node], "rfdetr_qnn", list(proto.graph.input), list(proto.graph.output))
        out_proto = helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 17),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        onnx.save(out_proto, output_qnn_onnx_path)
        embed_onnx_metadata(output_qnn_onnx_path, metadata)
        return output_qnn_onnx_path

    fake_rfdetr_nn = types.ModuleType("libreyolo.models.rfdetr.nn")
    fake_rfdetr_nn.RFDETRExportWrapper = lambda m: m
    monkeypatch.setitem(sys.modules, "libreyolo.models.rfdetr.nn", fake_rfdetr_nn)
    monkeypatch.setattr("libreyolo.export.qnn.check_qnn_export_available", lambda precision="w8a16": None)
    monkeypatch.setattr("libreyolo.export.onnx.export_onnx", _fake_export_onnx)
    monkeypatch.setattr("libreyolo.export.qnn.compile_qnn_context", _fake_compile_qnn_context)

    exporter = QnnExporter(wrapper)
    out_path = tmp_path / "LibreRFDETRn_qnn.onnx"
    exported = exporter(
        output_path=str(out_path),
        imgsz=64,
        name="79",
        quantize="fp16",
    )
    assert Path(exported).is_file()

    proto = onnx.load(exported)
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["model_family"] == "rfdetr"
    assert meta["size"] == "n"
    assert meta["format"] == "qnn"
    assert meta["input_layout"] == "nhwc"
    assert [o.name for o in proto.graph.output] == ["dets", "labels"]

    # Reload via QnnBackend with mocked ORT/QNN EP session
    rec: dict = {}
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[1, 64, 64, 3],
        metadata=meta,
        run_recorder=rec,
        input_name="input",
        output_specs=[("dets", [1, 5, 4]), ("labels", [1, 5, 91])],
    )

    backend = QnnBackend(exported, device="cpu")
    assert backend.model_family == "rfdetr"
    assert backend.input_layout == "nhwc"
    outputs = backend._run_inference(np.zeros((1, 3, 64, 64), dtype=np.float32))
    assert len(outputs) == 2
    assert outputs[0].shape == (1, 5, 4)
    assert outputs[1].shape == (1, 5, 91)
    assert rec["inputs"][-1].shape == (1, 64, 64, 3)


def test_quantize_qnn_int8_strips_metadata_props_for_preprocess(monkeypatch, tmp_path):
    """Regression test for ORT 1.32 qnn_preprocess_model metadata_props TypeError."""
    import onnx

    from libreyolo.export.qnn import _quantize_qnn_int8

    fp32_path = _make_dummy_onnx(
        tmp_path / "model_with_meta.onnx",
        metadata={"model_family": "yolo9", "format": "qnn"},
    )
    assert len(onnx.load(str(fp32_path)).metadata_props) == 2

    seen = {}

    def _fake_qnn_preprocess(model_input, model_output):
        # Mimic ORT 1.32 failure when metadata_props is non-empty
        proto = onnx.load(model_input)
        assert len(proto.metadata_props) == 0, "metadata_props must be stripped!"
        seen["preprocessed"] = model_input
        onnx.save(proto, model_output)
        return True

    def _fake_get_qnn_qdq_config(source_path, reader, **kwargs):
        seen["config_kwargs"] = kwargs
        return {"source": source_path}

    def _fake_quantize(source_path, output_path, config):
        seen["quantized_out"] = output_path
        Path(output_path).write_bytes(Path(source_path).read_bytes())

    def _fake_quant_pre_process(src, dst, **kwargs):
        # Mimic ORT quant_pre_process adding metadata_props to the model
        proto = onnx.load(src)
        prop = proto.metadata_props.add()
        prop.key = "onnx.quant_pre_process"
        prop.value = "1"
        onnx.save(proto, dst)
        seen["quant_pre_processed"] = True

    fake_shape_mod = MagicMock(quant_pre_process=_fake_quant_pre_process)
    fake_qnn_mod = MagicMock(
        qnn_preprocess_model=_fake_qnn_preprocess,
        get_qnn_qdq_config=_fake_get_qnn_qdq_config,
    )
    fake_quant_mod = MagicMock(
        QuantType=MagicMock(QUInt16="QUInt16", QUInt8="QUInt8", QInt8="QInt8"),
        CalibrationMethod=MagicMock(MinMax="MinMax"),
        quantize=_fake_quantize,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)
    monkeypatch.setitem(
        sys.modules, "onnxruntime.quantization.shape_inference", fake_shape_mod
    )
    monkeypatch.setitem(
        sys.modules, "onnxruntime.quantization.execution_providers.qnn", fake_qnn_mod
    )

    out_qdq = str(tmp_path / "model_qdq.onnx")
    result = _quantize_qnn_int8(
        str(fp32_path),
        out_qdq,
        calibration_data=[np.zeros((1, 3, 64, 64), dtype=np.float32)],
    )
    assert result == out_qdq
    assert Path(out_qdq).is_file()
    assert seen["quant_pre_processed"] is True
    assert seen["config_kwargs"]["activation_type"] == "QUInt16"
    assert seen["config_kwargs"]["weight_type"] == "QInt8"
    assert seen["config_kwargs"]["per_channel"] is True


def test_qnn_additional_target_aliases():
    sa = qnn_module.resolve_qnn_target(name="sa8775p")
    assert sa.name == "sa8775p"
    assert sa.soc_model == "52"
    assert sa.htp_arch == "73"
    assert sa.supports_fp16 is True
    assert qnn_module.resolve_qnn_target(name="ride-sa8775p") == sa
    assert qnn_module.resolve_qnn_target(name="sm8950").name == "85"


def test_quantize_qnn_int8_falls_back_to_skip_symbolic_shape(monkeypatch, tmp_path):
    """When symbolic shape inference raises TypeError (e.g. EC/transformer), retry with skip_symbolic_shape=True."""
    import onnx

    from libreyolo.export.qnn import _quantize_qnn_int8

    fp32_path = _make_dummy_onnx(tmp_path / "ec_fp32.onnx")
    calls = []

    def _flaky_quant_pre_process(src, dst, *, skip_symbolic_shape=False, **kwargs):
        calls.append(skip_symbolic_shape)
        if not skip_symbolic_shape:
            raise TypeError("object of type 'NoneType' has no len()")
        onnx.save(onnx.load(src), dst)

    def _fake_qnn_preprocess(model_input, model_output):
        onnx.save(onnx.load(model_input), model_output)
        return True

    def _fake_get_qnn_qdq_config(source_path, reader, **kwargs):
        return {"source": source_path}

    def _fake_quantize(source_path, output_path, config):
        Path(output_path).write_bytes(Path(source_path).read_bytes())

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization.shape_inference",
        MagicMock(quant_pre_process=_flaky_quant_pre_process),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization.execution_providers.qnn",
        MagicMock(
            qnn_preprocess_model=_fake_qnn_preprocess,
            get_qnn_qdq_config=_fake_get_qnn_qdq_config,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization",
        MagicMock(
            QuantType=MagicMock(QUInt16="QUInt16", QInt8="QInt8"),
            CalibrationMethod=MagicMock(MinMax="MinMax"),
            quantize=_fake_quantize,
        ),
    )

    out_qdq = str(tmp_path / "ec_qdq.onnx")
    assert (
        _quantize_qnn_int8(
            str(fp32_path),
            out_qdq,
            calibration_data=[np.zeros((1, 3, 64, 64), dtype=np.float32)],
        )
        == out_qdq
    )
    assert calls == [False, True]
    assert Path(out_qdq).is_file()


@pytest.mark.parametrize(
    ("module_path", "class_name", "attrs"),
    [
        ("libreyolo.models.dekr.model", "LibreDEKR", {}),
        ("libreyolo.models.hrnet.model", "LibreHRNet", {}),
        ("libreyolo.models.l2cs.model", "LibreL2CS", {}),
        ("libreyolo.models.depth_anything3.model", "LibreDepthAnything3", {}),
        ("libreyolo.models.dinov2.model", "LibreDINOv2", {"task": "embed"}),
        ("libreyolo.models.dinov2.model", "LibreDINOv2", {"task": "classify"}),
        ("libreyolo.models.clip.model", "LibreCLIP", {"task": "embed"}),
        (
            "libreyolo.models.clip.model",
            "LibreCLIP",
            {"task": "classify", "_text_embeds": object()},
        ),
        ("libreyolo.models.siglip2.model", "LibreSigLIP2", {"task": "embed"}),
        (
            "libreyolo.models.siglip2.model",
            "LibreSigLIP2",
            {"task": "classify", "_text_embeds": object(), "_multi_label": False},
        ),
    ],
)
def test_specialized_model_export_routes_qnn_to_base_exporter(
    monkeypatch, module_path, class_name, attrs
):
    import importlib

    from libreyolo.models.base.model import BaseModel

    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    inst = object.__new__(cls)
    for k, v in attrs.items():
        setattr(inst, k, v)

    called = {}

    def _fake_base_export(self, format="onnx", **kwargs):
        called["format"] = format
        called["kwargs"] = kwargs
        return "/tmp/fake_qnn.onnx"

    monkeypatch.setattr(BaseModel, "export", _fake_base_export)
    result = inst.export(format="qnn", name="79", quantize="fp16")
    assert result == "/tmp/fake_qnn.onnx"
    assert called["format"] == "qnn"
    assert called["kwargs"]["name"] == "79"
    assert called["kwargs"]["quantize"] == "fp16"


def test_qnn_calibration_reader_rewinds_single_pass_generator(tmp_path):
    from libreyolo.export.qnn import _QnnCalibrationDataReader

    def _gen():
        for i in range(3):
            yield np.full((1, 3, 4, 4), float(i), dtype=np.float32)

    spool_dir = tmp_path / "spool"
    with _QnnCalibrationDataReader(
        _gen(), input_name="images", nhwc=True, spool_dir=spool_dir
    ) as reader:
        assert not reader._is_reiterable
        first_pass = []
        while (item := reader.get_next()) is not None:
            first_pass.append(item["images"])
        assert len(first_pass) == 3
        assert first_pass[0].shape == (1, 4, 4, 3)
        assert len(list(spool_dir.glob("*.npy"))) == 3

        reader.rewind()
        second_pass = []
        while (item := reader.get_next()) is not None:
            second_pass.append(item["images"])
        assert len(second_pass) == 3
        for a, b in zip(first_pass, second_pass):
            np.testing.assert_array_equal(a, b)

    assert list(spool_dir.glob("*.npy")) == []


def test_qnn_calibration_reader_streams_reiterable_without_buffering(tmp_path):
    from libreyolo.export.qnn import _QnnCalibrationDataReader

    class _ReiterableLoader:
        def __init__(self) -> None:
            self.passes = 0

        def __iter__(self):
            self.passes += 1
            for i in range(3):
                yield np.full((1, 3, 4, 4), float(i), dtype=np.float32)

    loader = _ReiterableLoader()
    spool_dir = tmp_path / "unused_spool"
    with _QnnCalibrationDataReader(
        loader, input_name="images", nhwc=True, spool_dir=spool_dir
    ) as reader:
        assert reader._is_reiterable
        first_pass = []
        while (item := reader.get_next()) is not None:
            first_pass.append(item["images"])
        assert len(first_pass) == 3
        assert not spool_dir.exists()
        assert reader._spool_paths == []

        reader.rewind()
        second_pass = []
        while (item := reader.get_next()) is not None:
            second_pass.append(item["images"])
        assert len(second_pass) == 3
        assert loader.passes == 2
        for a, b in zip(first_pass, second_pass):
            np.testing.assert_array_equal(a, b)


def test_calibration_dataloader_falls_back_to_scalar_imgsz_for_int_only_preprocess(tmp_path):
    import cv2

    from libreyolo.export.calibration import CalibrationDataLoader

    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.full((32, 32, 3), 127, dtype=np.uint8))

    seen_sizes = []

    def _int_only_4d_preprocess(img_rgb, size):
        seen_sizes.append(size)
        if not isinstance(size, int):
            raise TypeError("expected int size")
        return np.zeros((1, 3, size, size), dtype=np.float32), 1.0

    loader = CalibrationDataLoader.__new__(CalibrationDataLoader)
    loader.imgsz = (16, 16)
    loader._preprocess_fn = _int_only_4d_preprocess
    out = loader._preprocess(img_path)
    assert out.shape == (3, 16, 16)
    assert seen_sizes == [(16, 16), 16]


def test_rewrite_stride1_avgpool_to_dwconv_bit_exact_and_preserves_other_pools(tmp_path):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    from libreyolo.export.qnn import _rewrite_stride1_avgpool_to_dwconv

    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 3, 3])

    # Node 1: stride-1 2x2 pad-0 AveragePool (should be rewritten to depthwise Conv)
    n_s1 = helper.make_node(
        "AveragePool",
        inputs=["x"],
        outputs=["h1"],
        name="adown_avg",
        kernel_shape=[2, 2],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
    )
    # Node 2: stride-2 2x2 AveragePool (must remain untouched)
    n_s2 = helper.make_node(
        "AveragePool",
        inputs=["h1"],
        outputs=["y"],
        name="downsample_avg",
        kernel_shape=[2, 2],
        strides=[2, 2],
        pads=[0, 0, 0, 0],
    )
    graph = helper.make_graph([n_s1, n_s2], "avgpool_test", [x_in], [y_out])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9
    )
    onnx.checker.check_model(model)

    raw_path = tmp_path / "raw.onnx"
    rewritten_path = tmp_path / "rewritten.onnx"
    onnx.save(model, str(raw_path))
    onnx.save(model, str(rewritten_path))

    replaced = _rewrite_stride1_avgpool_to_dwconv(str(rewritten_path))
    assert replaced == 1

    loaded = onnx.load(str(rewritten_path))
    op_types = [n.op_type for n in loaded.graph.node]
    assert op_types == ["Conv", "AveragePool"]
    conv_node = loaded.graph.node[0]
    attrs = {a.name: a for a in conv_node.attribute}
    assert attrs["group"].i == 4
    assert list(attrs["kernel_shape"].ints) == [2, 2]
    assert list(attrs["strides"].ints) == [1, 1]

    rng = np.random.default_rng(7)
    arr = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    s_raw = ort.InferenceSession(str(raw_path), providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(rewritten_path), providers=["CPUExecutionProvider"])
    out_raw = s_raw.run(None, {"x": arr})[0]
    out_new = s_new.run(None, {"x": arr})[0]
    np.testing.assert_allclose(out_new, out_raw, atol=1e-6, rtol=0.0)


def test_rewrite_degenerate_dilated_conv_to_1x1_exact_and_preserves_valid_dilations(
    tmp_path,
):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _rewrite_degenerate_dilated_conv_to_1x1

    rng = np.random.default_rng(13)
    w_shared = rng.standard_normal((4, 4, 3, 3)).astype(np.float32)
    b1 = rng.standard_normal((4,)).astype(np.float32)
    b2 = rng.standard_normal((4,)).astype(np.float32)

    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y_deg = helper.make_tensor_value_info("y_deg", TensorProto.FLOAT, [1, 4, 8, 8])
    y_val = helper.make_tensor_value_info("y_val", TensorProto.FLOAT, [1, 4, 8, 8])

    # Node 1: dilation=12 >= 8x8 with symmetric pad=12 -> degenerate, must fold to 1x1
    n_deg = helper.make_node(
        "Conv",
        inputs=["x", "w_shared", "b1"],
        outputs=["y_deg"],
        name="aspp_d12",
        kernel_shape=[3, 3],
        strides=[1, 1],
        pads=[12, 12, 12, 12],
        dilations=[12, 12],
    )
    # Node 2: shares w_shared, dilation=4 < 8 -> non-degenerate, must remain 3x3 d=4
    n_val = helper.make_node(
        "Conv",
        inputs=["x", "w_shared", "b2"],
        outputs=["y_val"],
        name="aspp_d4",
        kernel_shape=[3, 3],
        strides=[1, 1],
        pads=[4, 4, 4, 4],
        dilations=[4, 4],
    )
    graph = helper.make_graph(
        [n_deg, n_val],
        "dilated_conv_test",
        [x_in],
        [y_deg, y_val],
        initializer=[
            numpy_helper.from_array(w_shared, name="w_shared"),
            numpy_helper.from_array(b1, name="b1"),
            numpy_helper.from_array(b2, name="b2"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9
    )
    onnx.checker.check_model(model)

    raw_path = tmp_path / "raw_dil.onnx"
    opt_path = tmp_path / "opt_dil.onnx"
    onnx.save(model, str(raw_path))
    onnx.save(model, str(opt_path))

    replaced = _rewrite_degenerate_dilated_conv_to_1x1(str(opt_path))
    assert replaced == 1

    loaded = onnx.load(str(opt_path))
    deg_attrs = {a.name: list(a.ints) for a in loaded.graph.node[0].attribute if a.ints}
    val_attrs = {a.name: list(a.ints) for a in loaded.graph.node[1].attribute if a.ints}
    assert deg_attrs["kernel_shape"] == [1, 1]
    assert deg_attrs["dilations"] == [1, 1]
    assert deg_attrs["pads"] == [0, 0, 0, 0]
    assert val_attrs["kernel_shape"] == [3, 3]
    assert val_attrs["dilations"] == [4, 4]
    assert loaded.graph.node[0].input[1] != "w_shared"
    assert loaded.graph.node[1].input[1] == "w_shared"

    arr = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    s_raw = ort.InferenceSession(str(raw_path), providers=["CPUExecutionProvider"])
    s_opt = ort.InferenceSession(str(opt_path), providers=["CPUExecutionProvider"])
    out_raw = s_raw.run(None, {"x": arr})
    out_opt = s_opt.run(None, {"x": arr})
    np.testing.assert_allclose(out_opt[0], out_raw[0], atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(out_opt[1], out_raw[1], atol=1e-5, rtol=0.0)


def test_rewrite_stack_reduce_sum_to_add_exact_and_preserves_other_reduces(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _rewrite_stack_reduce_sum_to_add

    ax_neg1 = numpy_helper.from_array(np.array([-1], dtype=np.int64), name="ax_neg1")
    ax_c = numpy_helper.from_array(np.array([1], dtype=np.int64), name="ax_c")

    # 3-input Unsqueeze(-1) -> Concat(-1) -> ReduceSum([-1], keepdims=0) should fold to 2 Adds,
    # while a separate ReduceSum(axes=[1], keepdims=1) must remain untouched.
    nodes = [
        helper.make_node("Unsqueeze", ["a", "ax_neg1"], ["ua"], name="u_a"),
        helper.make_node("Unsqueeze", ["b", "ax_neg1"], ["ub"], name="u_b"),
        helper.make_node("Unsqueeze", ["c", "ax_neg1"], ["uc"], name="u_c"),
        helper.make_node("Concat", ["ua", "ub", "uc"], ["stacked"], axis=-1, name="cat"),
        helper.make_node(
            "ReduceSum", ["stacked", "ax_neg1"], ["y_sum"], keepdims=0, name="rsum"
        ),
        helper.make_node(
            "ReduceSum", ["a", "ax_c"], ["y_keep"], keepdims=1, name="rkeep"
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "stack_rsum_test",
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4, 8, 8]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 4, 8, 8]),
            helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 4, 8, 8]),
        ],
        [
            helper.make_tensor_value_info("y_sum", TensorProto.FLOAT, [1, 4, 8, 8]),
            helper.make_tensor_value_info("y_keep", TensorProto.FLOAT, [1, 1, 8, 8]),
        ],
        initializer=[ax_neg1, ax_c],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.checker.check_model(model)

    raw_path = tmp_path / "raw_stack.onnx"
    opt_path = tmp_path / "opt_stack.onnx"
    onnx.save(model, str(raw_path))
    onnx.save(model, str(opt_path))

    replaced = _rewrite_stack_reduce_sum_to_add(str(opt_path))
    assert replaced == 1

    loaded = onnx.load(str(opt_path))
    ops = [n.op_type for n in loaded.graph.node]
    assert ops.count("Add") == 2
    assert ops.count("Concat") == 0
    assert ops.count("Unsqueeze") == 0
    assert ops.count("ReduceSum") == 1
    assert [init.name for init in loaded.graph.initializer] == ["ax_c"]

    rng = np.random.default_rng(7)
    feed = {
        "a": rng.standard_normal((1, 4, 8, 8)).astype(np.float32),
        "b": rng.standard_normal((1, 4, 8, 8)).astype(np.float32),
        "c": rng.standard_normal((1, 4, 8, 8)).astype(np.float32),
    }
    out_raw = ort.InferenceSession(str(raw_path), providers=["CPUExecutionProvider"]).run(
        None, feed
    )
    out_opt = ort.InferenceSession(str(opt_path), providers=["CPUExecutionProvider"]).run(
        None, feed
    )
    np.testing.assert_array_equal(out_opt[0], out_raw[0])
    np.testing.assert_array_equal(out_opt[1], out_raw[1])


def test_qnn_calibration_reader_resizes_mismatched_spatial_hw():
    from libreyolo.export.qnn import _QnnCalibrationDataReader

    batch_mismatch = np.linspace(0.0, 1.0, 1 * 3 * 12 * 16, dtype=np.float32).reshape(
        1, 3, 12, 16
    )
    batch_exact = np.full((1, 3, 8, 10), 0.25, dtype=np.float32)

    with _QnnCalibrationDataReader(
        [batch_mismatch, batch_exact],
        input_name="images",
        nhwc=True,
        expected_hw=(8, 10),
    ) as reader_nhwc:
        first = reader_nhwc.get_next()["images"]
        second = reader_nhwc.get_next()["images"]
        assert first.shape == (1, 8, 10, 3)
        assert second.shape == (1, 8, 10, 3)
        np.testing.assert_allclose(second, 0.25)

    with _QnnCalibrationDataReader(
        [batch_mismatch, batch_exact],
        input_name="images",
        nhwc=False,
        expected_hw=(8, 10),
    ) as reader_nchw:
        first = reader_nchw.get_next()["images"]
        second = reader_nchw.get_next()["images"]
        assert first.shape == (1, 3, 8, 10)
        assert second.shape == (1, 3, 8, 10)
        np.testing.assert_array_equal(second, batch_exact)


def test_first_input_spatial_hw_reads_nhwc_and_nchw(tmp_path):
    from libreyolo.export.qnn import _first_input_spatial_hw

    nhwc_onnx = _make_dummy_onnx(tmp_path / "nhwc.onnx", input_shape=(1, 128, 256, 3))
    nchw_onnx = _make_dummy_onnx(tmp_path / "nchw.onnx", input_shape=(1, 3, 192, 320))
    assert _first_input_spatial_hw(str(nhwc_onnx), nhwc=True) == (128, 256)
    assert _first_input_spatial_hw(str(nchw_onnx), nhwc=False) == (192, 320)
    assert _first_input_spatial_hw(str(tmp_path / "missing.onnx"), nhwc=True) is None


def test_quantize_qnn_int8_falls_back_when_qnn_preprocess_fails(monkeypatch, tmp_path):
    """When qnn_preprocess_model raises on incomplete symbolic shape inference (e.g. Swin/MiDaS), continue cleanly."""
    import onnx

    from libreyolo.export.qnn import _quantize_qnn_int8

    fp32_path = _make_dummy_onnx(tmp_path / "swin_fp32.onnx")
    seen = {}

    def _failing_qnn_preprocess(model_input, model_output):
        raise Exception("Incomplete symbolic shape inference")  # noqa: TRY002

    def _fake_quant_pre_process(src, dst, **kwargs):
        onnx.save(onnx.load(src), dst)

    def _fake_get_qnn_qdq_config(source_path, reader, **kwargs):
        seen["source_path"] = source_path
        return {"source": source_path}

    def _fake_quantize(source_path, output_path, config):
        Path(output_path).write_bytes(Path(source_path).read_bytes())

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization.shape_inference",
        MagicMock(quant_pre_process=_fake_quant_pre_process),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization.execution_providers.qnn",
        MagicMock(
            qnn_preprocess_model=_failing_qnn_preprocess,
            get_qnn_qdq_config=_fake_get_qnn_qdq_config,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.quantization",
        MagicMock(
            QuantType=MagicMock(QUInt16="QUInt16", QInt8="QInt8"),
            CalibrationMethod=MagicMock(MinMax="MinMax"),
            quantize=_fake_quantize,
        ),
    )

    out_qdq = str(tmp_path / "swin_qdq.onnx")
    assert (
        _quantize_qnn_int8(
            str(fp32_path),
            out_qdq,
            calibration_data=[np.zeros((1, 3, 64, 64), dtype=np.float32)],
        )
        == out_qdq
    )
    assert Path(out_qdq).is_file()
    assert seen["source_path"].endswith("_qpp.onnx")


def test_prefer_native_grid_sample_toggles_and_restores_all_modules():
    from libreyolo.export.qnn import _prefer_native_grid_sample
    from libreyolo.models.deim import ms_deform as deim_ms
    from libreyolo.models.dfine import ms_deform as dfine_ms
    from libreyolo.models.ec import utils as ec_utils

    flags = (
        dfine_ms._PREFER_NATIVE_GRID_SAMPLE,
        deim_ms._PREFER_NATIVE_GRID_SAMPLE,
        ec_utils._PREFER_NATIVE_GRID_SAMPLE,
    )
    assert all(not f.get() for f in flags)

    with _prefer_native_grid_sample(enabled=False):
        assert all(not f.get() for f in flags)

    with _prefer_native_grid_sample(enabled=True):
        assert all(f.get() for f in flags)
    assert all(not f.get() for f in flags)

    with pytest.raises(RuntimeError, match="boom"), _prefer_native_grid_sample(enabled=True):
        assert all(f.get() for f in flags)
        raise RuntimeError("boom")
    assert all(not f.get() for f in flags)


def test_prefer_native_grid_sample_emits_onnx_gridsample_op(tmp_path):
    """QNN tracing emits native ONNX GridSample while plain ONNX keeps manual gather."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.export.qnn import _prefer_native_grid_sample
    from libreyolo.models.dfine.ms_deform import deformable_attention_core_func_v2

    class _DeformTiny(torch.nn.Module):
        def forward(self, v0, locs, attn):
            return deformable_attention_core_func_v2(
                [v0],
                [(4, 4)],
                locs,
                attn,
                [2],
                method="default",
            )

    torch.manual_seed(0)
    mod = _DeformTiny().eval()
    v0 = torch.randn(1, 2, 4, 16)
    locs = torch.rand(1, 3, 2, 2, 2)
    attn = torch.softmax(torch.randn(1, 3, 2, 2), dim=-1)

    manual_path = tmp_path / "manual.onnx"
    native_path = tmp_path / "native.onnx"

    torch.onnx.export(
        mod,
        (v0, locs, attn),
        str(manual_path),
        opset_version=20,
        input_names=["v0", "locs", "attn"],
        output_names=["out"],
        dynamo=False,
    )
    with _prefer_native_grid_sample(enabled=True):
        torch.onnx.export(
            mod,
            (v0, locs, attn),
            str(native_path),
            opset_version=20,
            input_names=["v0", "locs", "attn"],
            output_names=["out"],
            dynamo=False,
        )

    manual_ops = [n.op_type for n in onnx.load(str(manual_path)).graph.node]
    native_ops = [n.op_type for n in onnx.load(str(native_path)).graph.node]
    assert "GridSample" not in manual_ops
    assert "GridSample" in native_ops
    assert len(native_ops) < len(manual_ops)

    feeds = {"v0": v0.numpy(), "locs": locs.numpy(), "attn": attn.numpy()}
    out_manual = ort.InferenceSession(str(manual_path), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )[0]
    out_native = ort.InferenceSession(str(native_path), providers=["CPUExecutionProvider"]).run(
        None, feeds
    )[0]
    np.testing.assert_allclose(out_native, out_manual, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["rtdetrv2", "riodetrv2"])
def test_obb_cross_attention_avoids_onnx_einsum(tmp_path, family):
    """OBB 2x2 rotated sampling offsets must not emit ONNX Einsum (unsupported on QNN HTP)."""
    import onnx
    import torch

    if family == "rtdetrv2":
        from libreyolo.models.rtdetrv2.obb_decoder import (
            OBBMSDeformableAttention as AttnCls,
        )
    else:
        from libreyolo.models.riodetrv2.decoder import (
            RiOMSDeformableAttention as AttnCls,
        )

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = AttnCls(embed_dim=32, num_heads=4, num_levels=1, num_points=2)

        def forward(self, query, ref, value):
            return self.attn(query, ref, value, [(4, 4)])

    torch.manual_seed(0)
    mod = _Wrap().eval()
    query = torch.randn(1, 5, 32)
    ref = torch.rand(1, 5, 1, 5)
    value = torch.randn(1, 16, 32)

    out_path = tmp_path / f"{family}_obb_attn.onnx"
    torch.onnx.export(
        mod,
        (query, ref, value),
        str(out_path),
        opset_version=17,
        input_names=["query", "ref", "value"],
        output_names=["out"],
        dynamo=False,
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    ops = [n.op_type for n in proto.graph.node]
    assert "Einsum" not in ops
    assert "ScatterND" not in ops
    assert "GridSample" in ops

    vi_shapes = {
        vi.name: len(vi.type.tensor_type.shape.dim)
        for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output)
    }
    for node in proto.graph.node:
        if node.op_type in ("Cos", "Sin"):
            for out_name in node.output:
                assert vi_shapes.get(out_name, 0) <= 4, (
                    f"{node.op_type} output {out_name} must stay <=4D for QNN HTP"
                )


def test_riodetrv2_wrap_angle_avoids_onnx_mod(tmp_path):
    """wrap_angle_01 must use Floor+Sub instead of ONNX Mod (fmod=1 is unsupported on QNN HTP)."""
    import onnx
    import torch

    from libreyolo.models.riodetrv2.decoder import wrap_angle_01

    class _Wrap(torch.nn.Module):
        def forward(self, angle):
            return wrap_angle_01(angle)

    sample = torch.tensor([-1.25, -0.25, 0.0, 0.25, 1.0, 1.25, 2.75], dtype=torch.float32)
    expected = torch.tensor([0.75, 0.75, 0.0, 0.25, 0.0, 0.25, 0.75], dtype=torch.float32)
    torch.testing.assert_close(wrap_angle_01(sample), expected, atol=1e-6, rtol=0)

    out_path = tmp_path / "wrap_angle.onnx"
    torch.onnx.export(
        _Wrap().eval(),
        (sample,),
        str(out_path),
        opset_version=17,
        input_names=["angle"],
        output_names=["wrapped"],
        dynamo=False,
    )
    ops = [n.op_type for n in onnx.load(str(out_path)).graph.node]
    assert "Mod" not in ops
    assert "Floor" in ops


def test_strip_identity_nodes_removes_internal_identities_and_preserves_outputs(tmp_path):
    """_strip_identity_nodes removes dead/internal Identity ops bit-exactly."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _strip_identity_nodes

    w = np.array([[[[0.5]]]], dtype=np.float32)
    b = np.array([0.25], dtype=np.float32)
    graph = helper.make_graph(
        nodes=[
            helper.make_node("Identity", ["b"], ["b_dead"]),
            helper.make_node("Identity", ["x"], ["x_id"]),
            helper.make_node("Conv", ["x_id", "w", "b"], ["y_conv"]),
            helper.make_node("Identity", ["y_conv"], ["y"]),
        ],
        name="id_test",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])],
        initializer=[
            numpy_helper.from_array(w, name="w"),
            numpy_helper.from_array(b, name="b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    path = tmp_path / "identity.onnx"
    onnx.save(model, str(path))

    x = np.random.default_rng(7).standard_normal((1, 1, 4, 4)).astype(np.float32)
    ref = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    removed = _strip_identity_nodes(str(path))
    assert removed == 2  # b_dead and x_id removed; output-defining Identity preserved

    after = onnx.load(str(path))
    assert [n.op_type for n in after.graph.node] == ["Conv", "Identity"]
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_array_equal(ref, got)


def test_fold_conv_relu_affine_to_clip_exact_parity_and_guards(tmp_path):
    """_fold_conv_relu_affine_to_clip folds positive-scale LAB blocks and skips negative scale."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _fold_conv_relu_affine_to_clip

    rng = np.random.default_rng(123)
    w1 = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)
    b1 = rng.standard_normal((4,)).astype(np.float32)
    w2 = rng.standard_normal((4, 4, 1, 1)).astype(np.float32)
    w3 = rng.standard_normal((4, 4, 1, 1)).astype(np.float32)

    graph = helper.make_graph(
        nodes=[
            # Block 1: Conv(with bias) -> Relu -> Mul(s=1.35) -> Add(c=-0.12) => Conv -> Clip
            helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c1"], ["r1"]),
            helper.make_node("Mul", ["r1", "s1"], ["m1"]),
            helper.make_node("Add", ["m1", "a1"], ["y1"]),
            # Block 2: Conv(no bias) -> Relu -> Mul(s=0.75) -> Add(c=0.0) => Conv -> Relu
            helper.make_node("Conv", ["y1", "w2"], ["c2"]),
            helper.make_node("Relu", ["c2"], ["r2"]),
            helper.make_node("Mul", ["r2", "s2"], ["m2"]),
            helper.make_node("Add", ["m2", "a2"], ["y2"]),
            # Block 3: negative scale must NOT be folded
            helper.make_node("Conv", ["y2", "w3"], ["c3"]),
            helper.make_node("Relu", ["c3"], ["r3"]),
            helper.make_node("Mul", ["r3", "s_neg"], ["y"]),
        ],
        name="lab_fold_test",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=[
            numpy_helper.from_array(w1, name="w1"),
            numpy_helper.from_array(b1, name="b1"),
            numpy_helper.from_array(np.array([1.35], dtype=np.float32), name="s1"),
            numpy_helper.from_array(np.array([-0.12], dtype=np.float32), name="a1"),
            numpy_helper.from_array(w2, name="w2"),
            numpy_helper.from_array(np.array([0.75], dtype=np.float32), name="s2"),
            numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="a2"),
            numpy_helper.from_array(w3, name="w3"),
            numpy_helper.from_array(np.array([-0.5], dtype=np.float32), name="s_neg"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    path = tmp_path / "lab_fold.onnx"
    onnx.save(model, str(path))

    x = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    folded = _fold_conv_relu_affine_to_clip(str(path))
    assert folded == 2

    after = onnx.load(str(path))
    ops = [n.op_type for n in after.graph.node]
    assert ops == ["Conv", "Clip", "Conv", "Relu", "Conv", "Relu", "Mul"]
    init_names = {i.name for i in after.graph.initializer}
    assert "s1" not in init_names
    assert "a1" not in init_names
    assert "s2" not in init_names
    assert "a2" not in init_names
    assert "s_neg" in init_names

    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_collect_layernorm_overrides(tmp_path):
    """LayerNormalization scale/bias initializers get QUInt16 overrides unless shared or excluded."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType

    from libreyolo.export.qnn import _collect_layernorm_overrides

    graph = helper.make_graph(
        nodes=[
            helper.make_node("LayerNormalization", ["x", "ln1_w", "ln1_b"], ["h1"], name="ln1", axis=-1),
            helper.make_node("LayerNormalization", ["h1", "shared_w", "ln2_b"], ["h2"], name="ln2", axis=-1),
            helper.make_node("Add", ["h2", "shared_w"], ["h3"], name="add_shared"),
            helper.make_node("LayerNormalization", ["h3", "ln3_w", "ln3_b"], ["y"], name="ln3", axis=-1),
        ],
        name="ln_overrides_test",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8])],
        initializer=[
            numpy_helper.from_array(np.ones(8, dtype=np.float32), name="ln1_w"),
            numpy_helper.from_array(np.zeros(8, dtype=np.float32), name="ln1_b"),
            numpy_helper.from_array(np.ones(8, dtype=np.float32), name="shared_w"),
            numpy_helper.from_array(np.zeros(8, dtype=np.float32), name="ln2_b"),
            numpy_helper.from_array(np.ones(8, dtype=np.float32), name="ln3_w"),
            numpy_helper.from_array(np.zeros(8, dtype=np.float32), name="ln3_b"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    path = tmp_path / "ln.onnx"
    onnx.save(model, str(path))

    overrides = _collect_layernorm_overrides(str(path), excluded_nodes={"ln3"})
    assert set(overrides.keys()) == {"ln1_w", "ln1_b", "ln2_b"}
    assert "shared_w" not in overrides
    assert "ln3_w" not in overrides
    assert "ln3_b" not in overrides
    for val in overrides.values():
        assert val == [{"quant_type": QuantType.QUInt16}]


def test_ec_attention_and_pose_deform_attn_stay_4d(tmp_path):
    """EC ViT attention and pose MSDeformAttn keep ONNX intermediates <= 4D."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.export.qnn import _prefer_native_grid_sample
    from libreyolo.models.ec.backbone import VisionTransformer
    from libreyolo.models.ec.decoder import MSDeformAttnPose

    torch.manual_seed(0)

    # 1. EC VisionTransformer: padded RoPE matches unpadded RoPE bit-for-bit and exports <=4D
    vit = VisionTransformer(embed_dim=96, num_heads=3, depth=1, patch_size=16).eval()
    x = torch.randn(1, 3, 64, 64)
    sin, cos = vit.rope_embed(H=4, W=4)
    sin_p = torch.cat((torch.zeros_like(sin[:, :, :1, :]), sin), dim=2)
    cos_p = torch.cat((torch.ones_like(cos[:, :, :1, :]), cos), dim=2)
    toks = torch.randn(1, 17, 96)
    with torch.no_grad():
        a_unpad = vit.blocks[0].attn(toks, (sin, cos))
        a_pad = vit.blocks[0].attn(toks, (sin_p, cos_p))
    torch.testing.assert_close(a_pad, a_unpad, atol=1e-6, rtol=1e-6)

    vit_path = tmp_path / "ec_vit.onnx"
    torch.onnx.export(vit, (x,), str(vit_path), opset_version=17, dynamo=False)
    vit_model = onnx.shape_inference.infer_shapes(onnx.load(str(vit_path)))
    vit_max_rank = max(
        (len(vi.type.tensor_type.shape.dim) for vi in vit_model.graph.value_info),
        default=0,
    )
    assert vit_max_rank <= 4

    # 2. MSDeformAttnPose: pure <=4D export matches eager 6D output for broadcast (1) & per-level (3) refs
    for n_lvl_ref, ref_dim in ((1, 2), (3, 2), (1, 4)):
        mod = MSDeformAttnPose(d_model=64, n_levels=3, n_heads=4, n_points=4).eval()
        bs, nq, nk = 1, 4, 5
        len_q = nq * nk
        query = torch.randn(bs, len_q, 64)
        ref = torch.rand(bs, nq, n_lvl_ref, nk, ref_dim)
        shapes = [(8, 8), (4, 4), (2, 2)]
        vals = (
            torch.randn(bs * 4, 16, 64),
            torch.randn(bs * 4, 16, 16),
            torch.randn(bs * 4, 16, 4),
        )

        class _Wrap(torch.nn.Module):
            def __init__(self, inner, spatial_shapes):
                super().__init__()
                self.inner = inner
                self.spatial_shapes = spatial_shapes

            def forward(self, q, r, v0, v1, v2):
                return self.inner(q, r, (v0, v1, v2), self.spatial_shapes)

        wrap = _Wrap(mod, shapes).eval()
        with torch.no_grad():
            eager = wrap(query, ref, *vals).numpy()

        pose_path = tmp_path / f"ec_pose_{n_lvl_ref}_{ref_dim}.onnx"
        with _prefer_native_grid_sample(True):
            torch.onnx.export(
                wrap, (query, ref, *vals), str(pose_path), opset_version=17, dynamo=False
            )
        pose_model = onnx.shape_inference.infer_shapes(onnx.load(str(pose_path)))
        pose_max_rank = max(
            (len(vi.type.tensor_type.shape.dim) for vi in pose_model.graph.value_info),
            default=0,
        )
        assert pose_max_rank <= 4
        sess = ort.InferenceSession(str(pose_path), providers=["CPUExecutionProvider"])
        inps = [query, ref, *vals]
        got = sess.run(
            None, {inp.name: t.numpy() for inp, t in zip(sess.get_inputs(), inps)}
        )[0]
        np.testing.assert_allclose(got, eager, atol=1e-5, rtol=1e-5)


def test_fold_1x1_depthwise_conv_to_mul_add(tmp_path):
    """1x1 depthwise Conv folds into exact Mul(+Add); pointwise & 3x3 DW stay untouched."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _fold_1x1_depthwise_conv_to_mul_add

    rng = np.random.default_rng(11)
    c = 6
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, 8, 8])
    y_bias = helper.make_tensor_value_info("y_bias", TensorProto.FLOAT, [1, c, 8, 8])
    y_nobias = helper.make_tensor_value_info("y_nobias", TensorProto.FLOAT, [1, c, 8, 8])
    y_pw = helper.make_tensor_value_info("y_pw", TensorProto.FLOAT, [1, c, 8, 8])
    y_dw3 = helper.make_tensor_value_info("y_dw3", TensorProto.FLOAT, [1, c, 8, 8])

    w1 = rng.standard_normal((c, 1, 1, 1)).astype(np.float32)
    b1 = rng.standard_normal((c,)).astype(np.float32)
    w2 = rng.standard_normal((c, 1, 1, 1)).astype(np.float32)
    w_pw = rng.standard_normal((c, c, 1, 1)).astype(np.float32)
    w_dw3 = rng.standard_normal((c, 1, 3, 3)).astype(np.float32)

    nodes = [
        helper.make_node(
            "Conv", ["x", "w1", "b1"], ["y_bias"], name="dw1x1_bias", kernel_shape=[1, 1], group=c
        ),
        helper.make_node(
            "Conv", ["x", "w2"], ["y_nobias"], name="dw1x1_nobias", kernel_shape=[1, 1], group=c
        ),
        helper.make_node(
            "Conv", ["x", "w_pw"], ["y_pw"], name="pw1x1_keep", kernel_shape=[1, 1], group=1
        ),
        helper.make_node(
            "Conv",
            ["x", "w_dw3"],
            ["y_dw3"],
            name="dw3x3_keep",
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
            group=c,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "dw1x1_fold",
        [x],
        [y_bias, y_nobias, y_pw, y_dw3],
        initializer=[
            numpy_helper.from_array(w1, name="w1"),
            numpy_helper.from_array(b1, name="b1"),
            numpy_helper.from_array(w2, name="w2"),
            numpy_helper.from_array(w_pw, name="w_pw"),
            numpy_helper.from_array(w_dw3, name="w_dw3"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.checker.check_model(model)
    path = tmp_path / "dw1x1_fold.onnx"
    onnx.save(model, str(path))

    inp = rng.standard_normal((1, c, 8, 8)).astype(np.float32)
    ref_outs = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"x": inp}
    )

    replaced = _fold_1x1_depthwise_conv_to_mul_add(str(path))
    assert replaced == 2

    rewritten = onnx.load(str(path))
    op_types = [n.op_type for n in rewritten.graph.node]
    assert op_types.count("Conv") == 2
    assert op_types.count("Mul") == 2
    assert op_types.count("Add") == 1
    init_names = {i.name for i in rewritten.graph.initializer}
    assert "w1" not in init_names and "b1" not in init_names and "w2" not in init_names

    got_outs = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"x": inp}
    )
    for ref, got in zip(ref_outs, got_outs):
        np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_efficientdet_export_wrapper_two_stage_topk_exact(tmp_path):
    """Two-stage anchor TopK matches single-stage decode_candidates and emits zero Mod ops."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.models.efficientdet.nn import EfficientDetExportWrapper
    from libreyolo.postprocess.efficientdet import decode_candidates

    torch.manual_seed(0)
    num_classes = 90
    input_size = 512
    # Match EfficientDet-D0 feature map sizes: 64, 32, 16, 8, 4 (49,104 anchors)
    feat_hw = [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4)]

    class _StubEfficientDet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = num_classes
            self.cls_outs = [
                torch.randn(1, 9 * num_classes, h, w) for h, w in feat_hw
            ]
            self.box_outs = [torch.randn(1, 9 * 4, h, w) * 0.1 for h, w in feat_hw]

        def forward(self, x):
            scale = x.mean() * 0.0
            return (
                [t + scale for t in self.cls_outs],
                [t + scale for t in self.box_outs],
            )

    stub = _StubEfficientDet().eval()
    wrapper = EfficientDetExportWrapper(
        stub, input_size=input_size, max_candidates=200, sparse_coco=True
    ).eval()
    dummy = torch.zeros(1, 3, input_size, input_size)
    with torch.no_grad():
        ref = decode_candidates(
            stub(dummy), input_size=input_size, max_candidates=200, sparse_coco=True
        ).numpy()
        got_eager = wrapper(dummy).numpy()
    np.testing.assert_allclose(got_eager, ref, atol=1e-6, rtol=1e-6)

    onnx_path = tmp_path / "effdet_topk2.onnx"
    torch.onnx.export(wrapper, (dummy,), str(onnx_path), opset_version=17, dynamo=False)
    model = onnx.load(str(onnx_path))
    op_types = [n.op_type for n in model.graph.node]
    assert "Mod" not in op_types
    assert op_types.count("TopK") == 2

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got_ort = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0]
    np.testing.assert_allclose(got_ort, ref, atol=1e-5, rtol=1e-5)


def test_fuse_reparam_copy_fuses_without_mutating_caller():
    """_fuse_reparam_copy fuses full_fusion / RepVGG blocks on a copy only."""
    import torch

    from libreyolo.export.qnn import _fuse_reparam_copy
    from libreyolo.models.ppyoloe.nn import RepVGGBlock
    from libreyolo.models.yolonas.nn import QARepVGGBlock

    torch.manual_seed(0)

    class _Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

    plain = _Plain().eval()
    assert _fuse_reparam_copy(plain) is plain

    class _YoloNASStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = QARepVGGBlock(8, 8, use_post_bn=True)

        def fuse_reparam(self, full_fusion: bool = False):
            self.blk.prep_model_for_conversion(full_fusion=full_fusion)

        def forward(self, x):
            return self.blk(x)

    yn = _YoloNASStub().eval()
    x = torch.randn(1, 8, 16, 16)
    with torch.no_grad():
        ref_yn = yn(x)
    fused_yn = _fuse_reparam_copy(yn)
    assert fused_yn is not yn
    assert not yn.blk.fully_fused
    assert hasattr(yn.blk, "branch_3x3")
    assert fused_yn.blk.fully_fused
    assert not hasattr(fused_yn.blk, "branch_3x3")
    assert not hasattr(fused_yn.blk, "post_bn")
    with torch.no_grad():
        got_yn = fused_yn(x)
    torch.testing.assert_close(got_yn, ref_yn, atol=1e-4, rtol=1e-4)

    class _RepStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = RepVGGBlock(8, 8, activation_type=torch.nn.SiLU)

        def fuse_reparam(self):
            self.blk.fuse_block_residual_branches()

        def forward(self, x):
            return self.blk(x)

    rep = _RepStub().eval()
    with torch.no_grad():
        ref_rep = rep(x)
    fused_rep = _fuse_reparam_copy(rep)
    assert fused_rep is not rep
    assert hasattr(rep.blk, "branch_3x3")
    assert not hasattr(fused_rep.blk, "branch_3x3")
    with torch.no_grad():
        got_rep = fused_rep(x)
    torch.testing.assert_close(got_rep, ref_rep, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ref_dim", [2, 4])
def test_deformable_detr_ms_deform_attn_exports_pure_4d_onnx(tmp_path, ref_dim):
    """MSDeformAttn ONNX export must keep every intermediate <=4D for QNN Hexagon HTP."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.models.deformable_detr.ms_deform_attn import MSDeformAttn

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = MSDeformAttn(d_model=32, n_levels=2, n_heads=4, n_points=2)
            self.register_buffer(
                "spatial_shapes", torch.tensor([[4, 4], [2, 2]], dtype=torch.int64)
            )
            self.register_buffer(
                "level_start_index", torch.tensor([0, 16], dtype=torch.int64)
            )

        def forward(self, query, ref, value):
            return self.attn(
                query, ref, value, self.spatial_shapes, self.level_start_index
            )

    torch.manual_seed(0)
    mod = _Wrap().eval()
    query = torch.randn(1, 5, 32)
    ref = torch.rand(1, 5, 2, ref_dim)
    value = torch.randn(1, 20, 32)
    with torch.no_grad():
        expected = mod(query, ref, value).numpy()

    out_path = tmp_path / f"msda_ref{ref_dim}.onnx"
    torch.onnx.export(
        mod,
        (query, ref, value),
        str(out_path),
        opset_version=17,
        input_names=["query", "ref", "value"],
        output_names=["out"],
        dynamo=False,
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"Tensor {vi.name!r} has rank {rank} > 4 (unsupported by QNN HTP)"

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(
        None, {"query": query.numpy(), "ref": ref.numpy(), "value": value.numpy()}
    )[0]
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_pe_qnn_export_routes_image_tasks_and_rejects_video(monkeypatch, tmp_path):
    """LibrePE routes image classify/embed to export_qnn and rejects video=True."""
    import torch

    from libreyolo.export.exporter import _ImageEmbeddingExportWrapper
    from libreyolo.models.pe.export import _FrozenPEClassifier
    from libreyolo.models.pe.model import LibrePE

    seen: list[dict] = []

    def _fake_export_qnn(nn_model, dummy, *, metadata=None, **kwargs):
        seen.append(
            {
                "nn_model": nn_model,
                "dummy_shape": tuple(dummy.shape),
                "metadata": metadata or {},
                "kwargs": kwargs,
            }
        )
        return str(tmp_path / "pe_qnn.onnx")

    monkeypatch.setattr("libreyolo.export.qnn.export_qnn", _fake_export_qnn)
    monkeypatch.setattr(
        "libreyolo.export.qnn.check_qnn_export_available",
        lambda precision="w8a16": None,
    )
    monkeypatch.setattr(
        "libreyolo.models.clip.tokenizer.SimpleTokenizer",
        lambda context_length=72: (
            lambda texts: torch.zeros((len(texts), context_length), dtype=torch.long)
        ),
    )

    # Routing only: random init weights keep the PR gate offline.
    monkeypatch.setattr(LibrePE, "_load_weights", lambda self, source: None)

    model = LibrePE(None, size="t16", task="embed", device="cpu")
    with pytest.raises(NotImplementedError, match="5D video clip"):
        model.export(format="qnn", video=True)

    out_emb = model.export(format="qnn", target="79", quantize="fp16")
    assert out_emb.endswith("pe_qnn.onnx")
    assert seen[-1]["metadata"]["task"] == "embed"
    assert seen[-1]["metadata"]["model_family"] == "pe"
    assert seen[-1]["dummy_shape"] == (1, 3, 384, 384)
    assert isinstance(seen[-1]["nn_model"], _ImageEmbeddingExportWrapper)

    cls_model = LibrePE(
        None, size="t16", task="classify", classes=["cat", "dog"], device="cpu"
    )
    out_cls = cls_model.export(format="qnn", target="79", quantize="fp16")
    assert out_cls.endswith("pe_qnn.onnx")
    assert seen[-1]["metadata"]["task"] == "classify"
    assert seen[-1]["metadata"]["model_family"] == "pe"
    assert seen[-1]["dummy_shape"] == (1, 3, 384, 384)
    assert isinstance(seen[-1]["nn_model"], _FrozenPEClassifier)

    cls_model._text_embeds = None
    with pytest.raises(RuntimeError, match="set_classes"):
        cls_model.export(format="qnn", target="79", quantize="fp16")


@pytest.mark.parametrize("ref_dim", [2, 4])
def test_rfdetr_ms_deform_attn_exports_pure_4d_onnx(tmp_path, ref_dim):
    """RF-DETR MSDeformAttn portable/export path stays <=4D with zero numeric drift."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.models.rfdetr.transformer import (
        MSDeformAttn,
        ms_deform_attn_core_pytorch,
    )

    shapes = [(4, 4), (2, 2)]
    total = sum(h * w for h, w in shapes)

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = MSDeformAttn(d_model=32, n_levels=2, n_heads=4, n_points=3)
            self.attn.export()
            self.register_buffer("sp", torch.tensor(shapes, dtype=torch.long))
            self.register_buffer("lsi", torch.tensor([0, 16], dtype=torch.long))

        def forward(self, query, ref, value):
            return self.attn(
                query,
                ref,
                value,
                self.sp,
                self.lsi,
                input_spatial_shapes_hw=shapes,
            )

    torch.manual_seed(0)
    mod = _Wrap().eval()
    query = torch.randn(2, 6, 32)
    ref = torch.rand(2, 6, 2, ref_dim)
    value = torch.randn(2, total, 32)

    with torch.no_grad():
        got_pt = mod(query, ref, value)
        # Reference 6D implementation
        attn = mod.attn
        v_ref = attn.value_proj(value).transpose(1, 2).contiguous().view(2, 4, 8, total)
        so = attn.sampling_offsets(query).view(2, 6, 4, 2, 3, 2)
        aw = torch.softmax(attn.attention_weights(query).view(2, 6, 4, 6), -1)
        if ref_dim == 2:
            on = torch.stack([mod.sp[..., 1], mod.sp[..., 0]], -1)
            sl = ref[:, :, None, :, None, :] + so / on[None, None, None, :, None, :]
        else:
            sl = ref[:, :, None, :, None, :2] + so / 3 * ref[:, :, None, :, None, 2:] * 0.5
        expected = attn.output_proj(
            ms_deform_attn_core_pytorch(v_ref, mod.sp, sl, aw, value_spatial_shapes_hw=shapes)
        )
    np.testing.assert_allclose(got_pt.numpy(), expected.numpy(), atol=1e-6, rtol=1e-6)

    out_path = tmp_path / f"rfdetr_msda_ref{ref_dim}.onnx"
    torch.onnx.export(
        mod,
        (query, ref, value),
        str(out_path),
        opset_version=17,
        input_names=["query", "ref", "value"],
        output_names=["out"],
        dynamo=False,
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"Tensor {vi.name!r} has rank {rank} > 4 (unsupported by QNN HTP)"

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got_ort = sess.run(
        None, {"query": query.numpy(), "ref": ref.numpy(), "value": value.numpy()}
    )[0]
    np.testing.assert_allclose(got_ort, expected.numpy(), atol=1e-5, rtol=1e-5)


def test_ben2_and_swinir_window_ops_stay_pure_4d(tmp_path):
    """BEN2 patch split/merge and Swin window/attention ops emit strictly <=4D ONNX."""
    import onnx
    import torch

    from libreyolo.models.ben2.nn import _image_to_patches, _patches_to_image
    from libreyolo.models.birefnet.nn import (
        WindowAttention as BfWindowAttention,
    )
    from libreyolo.models.birefnet.nn import (
        window_partition as bf_window_partition,
    )
    from libreyolo.models.birefnet.nn import (
        window_reverse as bf_window_reverse,
    )
    from libreyolo.models.swinir.nn import (
        WindowAttention as SwinIRWindowAttention,
    )
    from libreyolo.models.swinir.nn import (
        window_partition as swinir_window_partition,
    )
    from libreyolo.models.swinir.nn import (
        window_reverse as swinir_window_reverse,
    )

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bf_attn = BfWindowAttention(dim=16, window_size=(4, 4), num_heads=4)
            self.si_attn = SwinIRWindowAttention(dim=16, window_size=(4, 4), num_heads=4)
            self.register_buffer("mask", torch.zeros(4, 16, 16))

        def forward(self, img, feat):
            patches = _image_to_patches(img)
            rebuilt = _patches_to_image(patches)
            w1 = bf_window_partition(feat, 4).reshape(-1, 16, 16)
            w1 = self.bf_attn(w1, mask=self.mask).reshape(-1, 4, 4, 16)
            y1 = bf_window_reverse(w1, 4, 8, 8)
            w2 = swinir_window_partition(feat, 4).reshape(-1, 16, 16)
            w2 = self.si_attn(w2, mask=self.mask).reshape(-1, 4, 4, 16)
            y2 = swinir_window_reverse(w2, 4, 8, 8)
            return rebuilt, y1 + y2

    torch.manual_seed(0)
    mod = _Wrap().eval()
    img = torch.randn(1, 3, 16, 16)
    feat = torch.randn(2, 8, 8, 16)
    out_path = tmp_path / "ben2_swin_4d.onnx"
    torch.onnx.export(mod, (img, feat), str(out_path), opset_version=17, dynamo=False)
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"Tensor {vi.name!r} has rank {rank} > 4 (unsupported by QNN HTP)"


def test_ppdoclayoutv3_order_head_emits_no_trilu(tmp_path):
    """GlobalPointer + reading_order_votes avoid ONNX Trilu ops unsupported on QNN HTP."""
    import onnx
    import torch

    from libreyolo.models.ppdoclayoutv3.nn import GlobalPointer
    from libreyolo.postprocess.ppdoclayoutv3 import reading_order_votes

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gp = GlobalPointer(32, 16)

        def forward(self, x):
            return reading_order_votes(self.gp(x))

    torch.manual_seed(0)
    mod = _Wrap().eval()
    x = torch.randn(1, 12, 32)
    with torch.no_grad():
        logits = mod.gp(x)
        got = reading_order_votes(logits)
        scores = torch.sigmoid(logits)
        expected = scores.triu(diagonal=1).sum(dim=1) + (
            1.0 - scores.transpose(1, 2)
        ).tril(diagonal=-1).sum(dim=1)
    np.testing.assert_allclose(got.numpy(), expected.numpy(), atol=1e-6, rtol=1e-6)

    out_path = tmp_path / "ppdoc_order.onnx"
    torch.onnx.export(mod, (x,), str(out_path), opset_version=17, dynamo=False)
    proto = onnx.load(str(out_path))
    ops = {n.op_type for n in proto.graph.node}
    assert "Trilu" not in ops, f"Unexpected Trilu op(s) in PP-DocLayoutV3 order graph: {ops}"


def test_retinanet_and_fcos_heads_stay_pure_4d(tmp_path):
    """RetinaNet and FCOS dense heads emit strictly <=4D ONNX graphs with bit-exact parity."""
    import onnx
    import torch

    from libreyolo.models.fcos.nn import FCOSClassificationHead, FCOSRegressionHead
    from libreyolo.models.retinanet.nn import (
        RetinaNetClassificationHead,
        RetinaNetRegressionHead,
    )

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.r_cls = RetinaNetClassificationHead(32, num_anchors=3, num_classes=5)
            self.r_reg = RetinaNetRegressionHead(32, num_anchors=3)
            self.f_cls = FCOSClassificationHead(32, num_anchors=1, num_classes=5, num_convs=1)
            self.f_reg = FCOSRegressionHead(32, num_anchors=1, num_convs=1)

        def forward(self, f1, f2):
            feats = [f1, f2]
            rc = self.r_cls(feats)
            rr = self.r_reg(feats)
            fc = self.f_cls(feats)
            fr, fctr = self.f_reg(feats)
            return rc, rr, fc, fr, fctr

    torch.manual_seed(0)
    mod = _Wrap().eval()
    f1 = torch.randn(1, 32, 8, 8)
    f2 = torch.randn(1, 32, 4, 4)
    out_path = tmp_path / "retinanet_fcos_4d.onnx"
    torch.onnx.export(mod, (f1, f2), str(out_path), opset_version=17, dynamo=False)
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"Tensor {vi.name!r} has rank {rank} > 4 (unsupported by QNN HTP)"


def test_loopdvr_and_gtr_deform_attn_stay_pure_4d(tmp_path):
    """LoopDVR BoxAttention/PoseAttention and GTR MSDeformableAttention emit <=4D ONNX."""
    import onnx
    import torch

    from libreyolo.models.gtr.decoder import MSDeformableAttention as GTRMSDeformAttn
    from libreyolo.models.loopdvr.decoder import BoxAttention, PoseAttention

    class _Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.box_attn = BoxAttention(dim=32, heads=4, points=(2, 2))
            self.pose_attn = PoseAttention(dim=32, heads=4, levels=2, points=2)
            self.gtr_attn = GTRMSDeformAttn(
                embed_dim=32, num_heads=4, num_levels=2, num_points=[2, 2]
            )

        def forward(self, q, ref4, ref_pose, v0, v1, vp0, vp1):
            shapes = [(4, 4), (2, 2)]
            y_box = self.box_attn(q, ref4, (v0, v1), shapes)
            y_pose = self.pose_attn(q, ref_pose, (vp0, vp1), shapes)
            y_gtr = self.gtr_attn(q, ref4.unsqueeze(2), (v0, v1), shapes)
            return y_box + y_pose + y_gtr

    torch.manual_seed(0)
    mod = _Wrap().eval()
    q = torch.randn(1, 6, 32)
    ref4 = torch.rand(1, 6, 4)
    ref_pose = torch.rand(1, 2, 3, 2)
    v0 = torch.randn(4, 8, 4, 4)
    v1 = torch.randn(4, 8, 2, 2)
    vp0 = torch.randn(4, 8, 16)
    vp1 = torch.randn(4, 8, 4)
    out_path = tmp_path / "loopdvr_gtr_4d.onnx"
    torch.onnx.export(
        mod, (q, ref4, ref_pose, v0, v1, vp0, vp1), str(out_path), opset_version=17, dynamo=False
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"Tensor {vi.name!r} has rank {rank} > 4 (unsupported by QNN HTP)"


def test_rewrite_mask_einsum_to_nhwc_matmul(tmp_path):
    """Mask Einsum (+ scalar bias Add / Sigmoid) rewrites to bit-exact NHWC MatMul."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.export.qnn import _rewrite_mask_einsum_to_nhwc_matmul

    class _MaskHeads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor([-0.35], dtype=torch.float32))

        def forward(self, mask_feat, mask_embed):
            y_dfine = torch.sigmoid(torch.einsum("bqc,bchw->bqhw", mask_embed, mask_feat))
            y_ec = torch.einsum("bchw,bnc->bnhw", mask_feat, mask_embed) + self.bias
            return y_dfine, y_ec

    torch.manual_seed(0)
    mod = _MaskHeads().eval()
    mf = torch.randn(1, 16, 12, 10)
    me = torch.randn(1, 24, 16)
    out_path = tmp_path / "mask_einsum.onnx"
    torch.onnx.export(
        mod,
        (mf, me),
        str(out_path),
        opset_version=17,
        input_names=["mf", "me"],
        output_names=["y_dfine", "y_ec"],
        dynamo=False,
    )

    ref_outs = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"mf": mf.numpy(), "me": me.numpy()}
    )

    replaced = _rewrite_mask_einsum_to_nhwc_matmul(str(out_path))
    assert replaced == 2

    rewritten = onnx.load(str(out_path))
    ops = [n.op_type for n in rewritten.graph.node]
    assert "Einsum" not in ops
    assert ops.count("MatMul") == 2
    assert ops.count("Sigmoid") == 1
    assert ops.count("Add") == 1

    got_outs = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"mf": mf.numpy(), "me": me.numpy()}
    )
    for ref, got in zip(ref_outs, got_outs):
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_rewrite_mask_einsum_falls_back_to_ort_shape_probe(tmp_path, monkeypatch):
    """When ONNX static shape_inference drops intermediate dims, ORT probing still rewrites."""
    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.export.qnn import _rewrite_mask_einsum_to_nhwc_matmul

    class _DeepMask(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(8, 16, 1)
            self.proj = torch.nn.Linear(8, 16)

        def forward(self, x_img, x_tok):
            mf = torch.relu(self.conv(x_img))
            me = torch.relu(self.proj(x_tok))
            return torch.sigmoid(torch.einsum("bqc,bchw->bqhw", me, mf))

    torch.manual_seed(0)
    mod = _DeepMask().eval()
    x_img = torch.randn(1, 8, 10, 12)
    x_tok = torch.randn(1, 20, 8)
    out_path = tmp_path / "deep_mask_einsum.onnx"
    torch.onnx.export(
        mod,
        (x_img, x_tok),
        str(out_path),
        opset_version=17,
        input_names=["x_img", "x_tok"],
        output_names=["masks"],
        dynamo=False,
    )
    ref = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"x_img": x_img.numpy(), "x_tok": x_tok.numpy()}
    )[0]

    monkeypatch.setattr(
        onnx.shape_inference,
        "infer_shapes",
        lambda m: (_ for _ in ()).throw(RuntimeError("simulated shape inference failure")),
    )

    replaced = _rewrite_mask_einsum_to_nhwc_matmul(str(out_path))
    assert replaced == 1

    rewritten = onnx.load(str(out_path))
    ops = [n.op_type for n in rewritten.graph.node]
    assert "Einsum" not in ops
    assert "MatMul" in ops

    got = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"]).run(
        None, {"x_img": x_img.numpy(), "x_tok": x_tok.numpy()}
    )[0]
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_loopdvr_pose_query_position_pure_4d_and_add_before_slice(tmp_path):
    """LoopDVR PoseGroups.query_position must stay <=4D and avoid Slice+Add on joint tokens."""
    import onnx
    import torch

    from libreyolo.models.loopdvr.decoder import PoseDecoder, PoseGroups

    torch.manual_seed(0)
    groups = PoseGroups(
        dim=32,
        ffn=64,
        adapter_dim=16,
        heads=4,
        levels=2,
        points=2,
        activation="relu",
        group_sizes=(2,),
    ).eval()
    class _QPWrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, c):
            return self.inner.query_position(c)

    coords = torch.rand(1, 6, 5, 2)
    qp_path = tmp_path / "loopdvr_pose_qp.onnx"
    torch.onnx.export(_QPWrap(groups).eval(), (coords,), str(qp_path), opset_version=17, dynamo=False)
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(qp_path)))
    for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"PoseGroups.query_position tensor {vi.name!r} has rank {rank} > 4"

    # Also verify full PoseDecoder eval export stays <=4D and has zero Add(Slice, Slice)
    dec = PoseDecoder(
        hidden_dim=32,
        dim_feedforward=64,
        adapter_hidden_dim=16,
        num_queries=6,
        eval_spatial_size=(32, 32),
        num_classes=2,
        num_points=2,
        group_sizes=(2,),
        feat_strides=(8, 16),
        nhead=4,
        reg_max=8,
        reg_scale=4,
        num_body_points=5,
    ).eval()

    class _DecWrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, f0, f1):
            out = self.inner([f0, f1])
            return out["pred_logits"], out["pred_keypoints"]

    f0 = torch.randn(1, 32, 4, 4)
    f1 = torch.randn(1, 32, 2, 2)
    dec_path = tmp_path / "loopdvr_pose_dec.onnx"
    torch.onnx.export(_DecWrap(dec).eval(), (f0, f1), str(dec_path), opset_version=17, dynamo=False)
    dec_proto = onnx.shape_inference.infer_shapes(onnx.load(str(dec_path)))
    for vi in list(dec_proto.graph.value_info) + list(dec_proto.graph.input) + list(dec_proto.graph.output):
        rank = len(vi.type.tensor_type.shape.dim)
        assert rank <= 4, f"PoseDecoder tensor {vi.name!r} has rank {rank} > 4"
    producers = {out: node.op_type for node in dec_proto.graph.node for out in node.output}
    for node in dec_proto.graph.node:
        if node.op_type == "Add":
            in_ops = [producers.get(inp) for inp in node.input]
            assert in_ops != ["Slice", "Slice"], f"Avoid Add(Slice, Slice) on QNN HTP: {node.name}"


@pytest.mark.parametrize("orthogonal_attn", [False, True])
def test_gtr_obb_deform_attn_4d_trig_and_scale(tmp_path, orthogonal_attn):
    """GTR OBB OBBMSDeformableAttention must compute offset scaling and cos/sin in <=4D."""
    import math

    import onnx
    import onnxruntime as ort
    import torch

    from libreyolo.models.gtr.obb_decoder import (
        OBBMSDeformableAttention as OBBDeformAttn,
    )

    torch.manual_seed(0)
    attn = OBBDeformAttn(
        embed_dim=32,
        num_heads=4,
        num_levels=2,
        num_points=[2, 2],
        orthogonal_attn=orthogonal_attn,
    ).eval()

    shapes = [[4, 4], [2, 2]]
    q = torch.randn(1, 5, 32)
    ref = torch.rand(1, 5, 1, 5) * 0.8 + 0.1
    v0 = torch.randn(4, 8, 4, 4)
    v1 = torch.randn(4, 8, 2, 2)

    with torch.no_grad():
        got_pt = attn(q, ref, (v0, v1), shapes)
        # Reference 5D algebra
        bs, len_q = q.shape[:2]
        so = attn.sampling_offsets(q).reshape(bs, len_q, 4, 4, 2)
        aw = torch.softmax(attn.attention_weights(q).reshape(bs, len_q, 4, 4), dim=-1)
        off = so * attn.num_points_scale.unsqueeze(-1) * ref[:, :, None, :, 2:4] * attn.offset_scale
        theta = ref[:, :, None, :, 4:5] * math.pi
        if orthogonal_attn:
            hp = torch.zeros(4, dtype=theta.dtype)
            hp[2:] = math.pi / 2
            theta = theta + hp.view(1, 1, 4, 1, 1)
        ct, st = torch.cos(theta), torch.sin(theta)
        ox, oy = off[..., 0:1], off[..., 1:2]
        sl = ref[:, :, None, :, :2] + torch.cat([ct * ox - st * oy, st * ox + ct * oy], dim=-1)
        expected = attn.ms_deformable_attn_core((v0, v1), shapes, sl, aw, attn.num_points_list)
    np.testing.assert_allclose(got_pt.numpy(), expected.numpy(), atol=1e-6, rtol=1e-6)

    class _Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, query, rp, val0, val1):
            return self.inner(query, rp, (val0, val1), shapes)

    out_path = tmp_path / f"gtr_obb_ca_ortho{int(orthogonal_attn)}.onnx"
    torch.onnx.export(
        _Wrap(attn).eval(), (q, ref, v0, v1), str(out_path), opset_version=18, dynamo=False
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    ranks = {
        vi.name: len(vi.type.tensor_type.shape.dim)
        for vi in list(proto.graph.value_info) + list(proto.graph.input) + list(proto.graph.output)
    }
    for node in proto.graph.node:
        if node.op_type in ("Cos", "Sin"):
            for name in list(node.input) + list(node.output):
                assert ranks.get(name, 0) <= 4, f"{node.op_type} tensor {name!r} has rank > 4"
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got_ort = sess.run(
        None,
        {
            sess.get_inputs()[0].name: q.numpy(),
            sess.get_inputs()[1].name: ref.numpy(),
            sess.get_inputs()[2].name: v0.numpy(),
            sess.get_inputs()[3].name: v1.numpy(),
        },
    )[0]
    np.testing.assert_allclose(got_ort, expected.numpy(), atol=1e-5, rtol=1e-5)


def test_gtr_obb_safe_atan2_onnx_bounded_first_quadrant(tmp_path):
    """_safe_atan2 ONNX path avoids Atan(inf) at x=0 and matches torch.atan2 on [0, inf)^2."""
    import onnxruntime as ort
    import torch

    from libreyolo.models.gtr.obb_rbox import _safe_atan2

    class _Wrap(torch.nn.Module):
        def forward(self, y, x):
            return _safe_atan2(y, x)

    y = torch.tensor([0.0, 0.0, 1.0, 2.5, 0.25, 1.0, 5.0], dtype=torch.float32)
    x = torch.tensor([0.0, 1.0, 0.0, 2.5, 4.0, 0.01, 0.0], dtype=torch.float32)
    expected = torch.atan2(y, x).numpy()

    out_path = tmp_path / "safe_atan2.onnx"
    torch.onnx.export(_Wrap().eval(), (y, x), str(out_path), opset_version=18, dynamo=False)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(
        None, {sess.get_inputs()[0].name: y.numpy(), sess.get_inputs()[1].name: x.numpy()}
    )[0]
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)


def test_ec_pose_decoder_avoids_slice_add_and_stays_4d(tmp_path):
    """EC/GTR PoseTransformerDecoder avoids 4D Add(Slice, Slice) for QNN HTP FP16."""
    import onnx
    import torch

    from libreyolo.models.ec.decoder import (
        ECPoseTransformer,
        PoseDeformableTransformerDecoderLayer,
    )

    class _NoAliasLayer(PoseDeformableTransformerDecoderLayer):
        eval_pos_aliases_input = False

    torch.manual_seed(0)
    dec = ECPoseTransformer(
        num_classes=1,
        hidden_dim=32,
        num_queries=4,
        feat_strides=(8, 16),
        num_feature_levels=2,
        dec_n_points=2,
        nhead=4,
        num_decoder_layers=2,
        dim_feedforward=64,
        eval_spatial_size=(32, 32),
        num_keypoints=5,
        reg_max=8,
        reg_scale=4.0,
    ).eval()
    # Swap layers to non-aliasing subclass (matching GTRPoseDecoderLayer)
    dec.decoder.layers = torch.nn.ModuleList(
        [
            _NoAliasLayer(d_model=32, d_ffn=64, n_levels=2, n_heads=4, n_points=2).eval()
            for _ in range(2)
        ]
    )

    class _Wrap(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, f0, f1):
            out = self.inner([f0, f1])
            return out["pred_logits"], out["pred_keypoints"]

    f0 = torch.randn(1, 32, 4, 4)
    f1 = torch.randn(1, 32, 2, 2)
    out_path = tmp_path / "ec_pose_dec.onnx"
    torch.onnx.export(
        _Wrap(dec).eval(), (f0, f1), str(out_path), opset_version=18, dynamo=False
    )
    proto = onnx.shape_inference.infer_shapes(onnx.load(str(out_path)))
    producers = {out: node.op_type for node in proto.graph.node for out in node.output}
    for node in proto.graph.node:
        if node.op_type == "Add":
            in_ops = [producers.get(inp) for inp in node.input]
            assert in_ops != ["Slice", "Slice"], f"Avoid Add(Slice, Slice) on QNN HTP: {node.name}"


def test_sanitize_nonfinite_constants_preserves_finite_large_values(tmp_path):
    """Non-finite sentinel constants (±inf/NaN) are clipped while finite 10000.0 stays intact."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _sanitize_nonfinite_constants_for_qnn

    anchors = np.array([0.5, np.inf, -np.inf, np.nan, 10000.0], dtype=np.float32)
    const_vals = np.array([10000.0, np.inf], dtype=np.float32)

    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                inputs=[],
                outputs=["c_out"],
                value=numpy_helper.from_array(const_vals),
            ),
            helper.make_node("Add", inputs=["x", "anchors"], outputs=["t1"]),
            helper.make_node("Add", inputs=["t1", "c_out"], outputs=["y"]),
        ],
        "nonfinite_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [5])],
        initializer=[numpy_helper.from_array(anchors, name="anchors")],
    )
    src = tmp_path / "nonfinite.onnx"
    dst = tmp_path / "sanitized.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10), str(src))

    count = _sanitize_nonfinite_constants_for_qnn(str(src), str(dst))
    assert count == 2
    cleaned = onnx.load(str(dst))
    init_arr = numpy_helper.to_array(cleaned.graph.initializer[0])
    np.testing.assert_allclose(init_arr, [0.5, 15.0, -15.0, 0.0, 10000.0])
    c_node = next(n for n in cleaned.graph.node if n.op_type == "Constant")
    c_arr = numpy_helper.to_array(c_node.attribute[0].t)
    np.testing.assert_allclose(c_arr, [10000.0, 15.0])
    # Second pass is a no-op
    assert _sanitize_nonfinite_constants_for_qnn(str(dst)) == 0


def test_rewrite_log_div_to_sub_log_exact_and_guarded(tmp_path):
    """Log(Div(Clip(x, eps), Clip(1-x, eps))) rewrites to exact Sub(Log, Log); unguarded Div is skipped."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from libreyolo.export.qnn import _rewrite_log_div_to_sub_log

    eps = numpy_helper.from_array(np.array(1e-5, dtype=np.float32), name="eps")
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="one")
    graph = helper.make_graph(
        [
            helper.make_node("Sub", ["one", "x"], ["one_minus_x"]),
            helper.make_node("Clip", ["x", "eps"], ["cx"]),
            helper.make_node("Clip", ["one_minus_x", "eps"], ["c1mx"]),
            helper.make_node("Div", ["cx", "c1mx"], ["ratio"]),
            helper.make_node("Log", ["ratio"], ["y"]),
            # Unguarded Div (not proven strictly positive) must remain untouched
            helper.make_node("Div", ["x", "one"], ["raw_div"]),
            helper.make_node("Log", ["raw_div"], ["y_raw"]),
        ],
        "inv_sig_test",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [
            helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8]),
            helper.make_tensor_value_info("y_raw", TensorProto.FLOAT, [1, 8]),
        ],
        initializer=[eps, one],
    )
    src = tmp_path / "inv_sig.onnx"
    dst = tmp_path / "inv_sig_rewritten.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10), str(src))

    count = _rewrite_log_div_to_sub_log(str(src), str(dst))
    assert count == 1

    rewritten = onnx.load(str(dst))
    ops = [n.op_type for n in rewritten.graph.node]
    assert ops.count("Div") == 1  # only raw_div remains
    assert ops.count("Log") == 3  # Log(cx), Log(c1mx), Log(raw_div)

    rng = np.random.default_rng(42)
    x_val = rng.uniform(0.01, 0.99, size=(1, 8)).astype(np.float32)
    s_before = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    s_after = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    y0, yr0 = s_before.run(None, {"x": x_val})
    y1, yr1 = s_after.run(None, {"x": x_val})
    np.testing.assert_allclose(y1, y0, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(yr1, yr0, atol=1e-6)


def test_export_qnn_gates_conv_relu_affine_fold_to_fp16(monkeypatch, tmp_path):
    """_fold_conv_relu_affine_to_clip runs for FP16 only and is skipped for W8A16."""
    import torch

    import libreyolo.export.qnn as qnn_mod
    from libreyolo.export.qnn import export_qnn, resolve_qnn_target

    fold_calls: list[str] = []
    monkeypatch.setattr(qnn_mod, "check_qnn_export_available", lambda precision="w8a16": None)
    monkeypatch.setattr(
        qnn_mod,
        "_fold_conv_relu_affine_to_clip",
        lambda path: fold_calls.append(path) or 0,
    )
    monkeypatch.setattr(
        qnn_mod,
        "_quantize_qnn_int8",
        lambda fp32_path, qdq_path, **_kw: fp32_path,
    )
    monkeypatch.setattr(
        qnn_mod,
        "compile_qnn_context",
        lambda src, dst, **_kw: dst,
    )
    monkeypatch.setattr(
        "libreyolo.export.onnx.export_onnx",
        lambda _m, _d, *, output_path, **_kw: _make_dummy_onnx(
            Path(output_path), input_shape=[1, 8, 8, 3]
        ),
    )

    dummy_mod = torch.nn.Conv2d(3, 4, 1).eval()
    dummy_in = torch.zeros(1, 3, 8, 8)
    target = resolve_qnn_target(target="79")

    export_qnn(
        dummy_mod,
        dummy_in,
        output_path=str(tmp_path / "w8a16.onnx"),
        target=target,
        precision="w8a16",
        metadata={},
        calibration_data=[np.zeros((1, 3, 8, 8), dtype=np.float32)],
    )
    assert len(fold_calls) == 0

    export_qnn(
        dummy_mod,
        dummy_in,
        output_path=str(tmp_path / "fp16.onnx"),
        target=target,
        precision="fp16",
        metadata={},
    )
    assert len(fold_calls) == 1


def test_quantize_qnn_int8_passes_keep_removable_activations(monkeypatch, tmp_path):
    """_quantize_qnn_int8 sets keep_removable_activations=True for Hexagon HTP."""
    from libreyolo.export.qnn import _quantize_qnn_int8

    captured: dict = {}
    _install_fake_ort_qnn(monkeypatch, captured)

    fp32 = tmp_path / "simple.onnx"
    _make_dummy_onnx(fp32, input_shape=[1, 8, 8, 3])
    qdq = tmp_path / "simple_qdq.onnx"
    _quantize_qnn_int8(
        str(fp32),
        str(qdq),
        calibration_data=[np.zeros((1, 3, 8, 8), dtype=np.float32)],
    )
    assert captured["qdq_kwargs"]["keep_removable_activations"] is True


def test_rtdetr_and_rfdetr_export_allow_qnn_default_opset(monkeypatch):
    """RT-DETR and RF-DETR let QnnExporter use DEFAULT_QNN_OPSET while keeping opset=17 for ONNX."""
    import importlib.util

    from libreyolo.models.base.model import BaseModel
    from libreyolo.models.rtdetr.model import LibreRTDETR

    calls: list[tuple[str, dict]] = []

    def _fake_super_export(self, format="onnx", **kwargs):
        calls.append((format, kwargs))
        return "out.onnx"

    monkeypatch.setattr(BaseModel, "export", _fake_super_export)

    rt = LibreRTDETR.__new__(LibreRTDETR)
    rt.export("qnn")
    rt.export("onnx")
    rt.export("qnn", opset=18)

    assert calls[:3] == [("qnn", {}), ("onnx", {"opset": 17}), ("qnn", {"opset": 18})]

    if importlib.util.find_spec("transformers") is not None:
        from libreyolo.models.rfdetr.model import LibreRFDETR

        rf = LibreRFDETR.__new__(LibreRFDETR)
        rf.task = "detect"  # _is_obb is a read-only property derived from task
        rf._get_input_size = lambda: 560
        rf.export("qnn")
        rf.export("onnx")
        rf.export("qnn", opset=18)
        assert calls[3:] == [("qnn", {}), ("onnx", {"opset": 17}), ("qnn", {"opset": 18})]


def _layout_concat_model(path: Path, *, split_root: bool = False) -> None:
    """x -> Relu -> (Reshape, Transpose) chains -> Concat, optionally Split-rooted."""
    nodes = [helper.make_node("Relu", ["x"], ["a"], name="relu")]
    if split_root:
        nodes.append(helper.make_node("Split", ["a"], ["s0", "s1"], name="split", axis=1, num_outputs=2))
        roots = ["s0", "s1"]
        shape = [1, 2, 4]
    else:
        nodes.append(helper.make_node("Sigmoid", ["x"], ["b"], name="sig"))
        roots = ["a", "b"]
        shape = [1, 4, 4]
    nodes += [
        helper.make_node("Reshape", [roots[0], "shape"], ["r0"], name="reshape0"),
        helper.make_node("Reshape", [roots[1], "shape"], ["r1"], name="reshape1"),
        helper.make_node("Transpose", ["r1"], ["t1"], name="transpose1", perm=[0, 1, 2]),
        helper.make_node("Concat", ["r0", "t1"], ["y"], name="concat", axis=1),
    ]
    in_c = 4
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, in_c, 2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        initializer=[helper.make_tensor("shape", TensorProto.INT64, [3], shape)],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), str(path))


def test_concat_layout_chain_groups_collects_chains_and_skips_split_roots(tmp_path):
    from libreyolo.export.qnn import _concat_layout_chain_groups

    plain = tmp_path / "plain.onnx"
    _layout_concat_model(plain)
    assert _concat_layout_chain_groups(str(plain)) == [["y", "r0", "a", "t1", "r1", "b"]]

    split = tmp_path / "split.onnx"
    _layout_concat_model(split, split_root=True)
    assert _concat_layout_chain_groups(str(split)) == []


def test_shared_concat_range_overrides_unions_mismatched_ranges():
    from libreyolo.export.qnn import _shared_concat_range_overrides

    qparams = {"y": (0.002, 30000), "r0": (0.001, 0), "a": (0.001, 0), "t1": (0.0005, 40000)}
    out = _shared_concat_range_overrides([["y", "r0", "a", "t1", "missing"]], qparams)
    assert set(out) == {"y", "r0", "a", "t1"}
    rng = {(float(v[0]["rmin"]), float(v[0]["rmax"])) for v in out.values()}
    assert len(rng) == 1
    lo, hi = rng.pop()
    assert lo == pytest.approx(min(0.002 * -30000, 0.0005 * -40000), rel=1e-6)
    assert hi == pytest.approx(max(0.002 * 35535, 0.001 * 65535, 0.0005 * 25535), rel=1e-6)

    # Already-shared qparams need no override.
    same = {"y": (0.001, 0), "r0": (0.001, 0)}
    assert _shared_concat_range_overrides([["y", "r0"]], same) == {}


def test_rfdetr_w8a8_wide_nodes_selects_residual_stream_decoder_and_heads(tmp_path):
    from libreyolo.export.qnn import _rfdetr_w8a8_wide_nodes

    enc = "/model/model/backbone/backbone.0/encoder/encoder"
    spec = [
        # (op, name, inputs, output)
        ("Transpose", "/model/Transpose", ["images"], "/model/Transpose_output_0"),
        ("Conv", f"{enc}/embeddings/patch_embeddings/projection/Conv", ["/model/Transpose_output_0", "pw"], "e0"),
        ("Reshape", f"{enc}/embeddings/patch_embeddings/Reshape", ["e0", "shape"], "e1"),
        ("LayerNormalization", f"{enc}/encoder/layer.0/norm1/LayerNormalization", ["e1", "g", "b"], "n1"),
        # ORT renames fused nodes. This one inherits the backbone scope.
        ("MatMul", "MatMul_5", ["n1", "wq"], "q"),
        ("Mul", f"{enc}/encoder/layer.0/layer_scale1/Mul", ["q", "ls"], "s1"),
        ("Add", f"{enc}/encoder/layer.0/Add", ["e1", "s1"], "r1"),
        ("Reshape", f"{enc}/Reshape_1", ["r1", "shape"], "r2"),
        ("Sigmoid", f"{enc}/act/Sigmoid", ["r2"], "r3"),
        ("Relu", f"{enc}/act/Relu", ["r3"], "r4"),
        ("LayerNormalization", f"{enc}/layernorm/LayerNormalization", ["r1", "g", "b"], "f"),
        ("Concat", "/model/model/backbone/backbone.0/projector/Concat", ["f", "r4"], "pc"),
        ("Conv", "/model/model/backbone/backbone.0/projector/cv1/conv/Conv", ["pc", "pw"], "p"),
        ("Gemm", "/model/model/transformer/enc_output.0/Gemm", ["p", "we"], "eo"),
        ("Div", "/model/model/transformer/decoder/Div_5", ["eo", "dim_t"], "dd"),
        ("Gemm", "Gemm_9", ["dd", "wc"], "/model/model/class_embed/Gemm_output_0"),
        ("Sigmoid", "Sigmoid_10", ["/model/model/class_embed/Gemm_output_0"], "labels"),
    ]
    graph = helper.make_graph(
        [helper.make_node(op, ins, [out], name=name) for op, name, ins, out in spec],
        "rfdetr_like",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 8, 8, 3])],
        [helper.make_tensor_value_info("labels", TensorProto.FLOAT, None)],
    )
    path = tmp_path / "rfdetr_like.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))

    narrow = {
        "/model/Transpose",  # reads the uint8 graph input
        "MatMul_5",
        f"{enc}/act/Relu",  # past the first compute node after a layout chain
        "/model/model/backbone/backbone.0/projector/cv1/conv/Conv",
        "/model/model/transformer/enc_output.0/Gemm",
    }
    assert _rfdetr_w8a8_wide_nodes(str(path)) == {name for _, name, _, _ in spec} - narrow


def _mixed_width_model(path: Path) -> None:
    """x -> conv -> relu -> wide_add(k) -> narrow_mul(k) -> head_add(bias) -> y."""
    from onnx import numpy_helper

    rng = np.random.default_rng(0)
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["a"], name="conv"),
        helper.make_node("Relu", ["a"], ["b"], name="relu"),
        helper.make_node("Add", ["b", "k"], ["c"], name="wide_add"),
        helper.make_node("Mul", ["c", "k"], ["d"], name="narrow_mul"),
        helper.make_node("Add", ["d", "bias"], ["y"], name="head_add"),
    ]
    inits = [
        numpy_helper.from_array(rng.standard_normal((4, 3, 1, 1)).astype(np.float32), "w"),
        numpy_helper.from_array(np.full((1, 4, 1, 1), 0.01, np.float32), "k"),
        numpy_helper.from_array(np.full((1, 4, 1, 1), 300.0, np.float32), "bias"),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(model, str(path))


def test_mixed_activation_overrides_convert_at_width_changes(tmp_path):
    from onnxruntime.quantization import QuantType

    from libreyolo.export.qnn import _clone_shared_constants, _mixed_activation_overrides

    src, cloned = tmp_path / "mixed.onnx", tmp_path / "cloned.onnx"
    _mixed_width_model(src)
    assert _clone_shared_constants(str(src), str(cloned))
    # Elementwise constants are split per consumer; weights stay shared.
    nodes = {n.name: list(n.input) for n in onnx.load(str(cloned)).graph.node}
    assert nodes["wide_add"][1] == "k" and nodes["narrow_mul"][1] == "k__copy2"
    assert nodes["conv"][1] == "w"
    assert not _clone_shared_constants(str(cloned), str(tmp_path / "again.onnx"))

    u8, u16 = QuantType.QUInt8, QuantType.QUInt16
    overrides = _mixed_activation_overrides(str(cloned), {"wide_add", "head_add"})
    assert overrides == {
        "b": [{"quant_type": u8, "convert": {"quant_type": u16, "recv_nodes": {"wide_add"}}}],
        "c": [{"quant_type": u16, "convert": {"quant_type": u8, "recv_nodes": {"narrow_mul"}}}],
        "d": [{"quant_type": u8, "convert": {"quant_type": u16, "recv_nodes": {"head_add"}}}],
        "y": [{"quant_type": u16}],
        "k": [{"quant_type": u16}],
        "bias": [{"quant_type": u16}],
    }


def _qdq_widths(path) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Zero-point types around each compute node, and of each quantized initializer."""
    model = onnx.load(str(path))
    zp = {i.name: i.data_type for i in model.graph.initializer}
    dq = {n.output[0]: zp[n.input[2]] for n in model.graph.node if n.op_type == "DequantizeLinear"}
    q = {n.input[0]: zp[n.input[2]] for n in model.graph.node if n.op_type == "QuantizeLinear"}
    nodes = {
        n.name: (dq.get(n.input[0]), q.get(n.output[0]))
        for n in model.graph.node
        if n.op_type not in {"QuantizeLinear", "DequantizeLinear"}
    }
    consts = {
        n.input[0].removesuffix("_quantized"): zp[n.input[2]]
        for n in model.graph.node
        if n.op_type == "DequantizeLinear" and n.input[0] in zp
    }
    return nodes, consts


def test_w8a8_quantization_keeps_policy_nodes_at_16_bit(tmp_path):
    from libreyolo.export.qnn import _quantize_qnn_int8

    src = tmp_path / "mixed.onnx"
    _mixed_width_model(src)
    seen = []

    def policy(path):
        seen.append(Path(path).name)
        return {"wide_add", "head_add"}

    calib = [np.random.default_rng(i).standard_normal((1, 3, 8, 8)).astype(np.float32) for i in range(4)]
    out = _quantize_qnn_int8(
        str(src),
        str(tmp_path / "w8a8.onnx"),
        calibration_data=calib,
        nhwc=False,
        precision="w8a8",
        wide_activation_nodes=policy,
    )
    # The policy reads the graph with per-consumer constants.
    assert seen == ["mixed_w8a8_constants.onnx"]
    u8, u16, s8 = TensorProto.UINT8, TensorProto.UINT16, TensorProto.INT8
    nodes, consts = _qdq_widths(out)
    assert nodes == {
        "conv": (u8, u8),
        "relu": (u8, u8),
        "wide_add": (u16, u16),
        "narrow_mul": (u8, u8),
        "head_add": (u16, u16),
    }
    assert consts == {"w": s8, "k": u16, "k__copy2": u8, "bias": u16}

    # W8A16 ignores the policy.
    _quantize_qnn_int8(
        str(src),
        str(tmp_path / "w8a16.onnx"),
        calibration_data=calib,
        nhwc=False,
        precision="w8a16",
        wide_activation_nodes=policy,
    )
    assert len(seen) == 1


def test_w8a8_wide_node_widens_its_layout_concat_group(tmp_path):
    from libreyolo.export.qnn import _quantize_qnn_int8

    src = tmp_path / "concat.onnx"
    _layout_concat_model(src)
    calib = [np.random.default_rng(0).standard_normal((1, 4, 2, 2)).astype(np.float32)]

    def encodings(precision, policy=None):
        out = _quantize_qnn_int8(
            str(src),
            str(tmp_path / f"{precision}.onnx"),
            calibration_data=calib,
            nhwc=False,
            precision=precision,
            share_concat_layout_qparams=True,
            wide_activation_nodes=policy,
        )
        model = onnx.load(out)
        init = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
        return {
            n.input[0]: (init[n.input[2]].dtype, float(init[n.input[1]]), int(init[n.input[2]]))
            for n in model.graph.node
            if n.op_type == "QuantizeLinear" and n.input[0] in {"b", "r0", "r1", "t1", "y_QuantizeLinear_Input"}
        }

    # Only Relu is requested, but Sigmoid feeds the same Concat encoding, so
    # the whole group gets the W8A16 encoding.
    mixed = encodings("w8a8", lambda path: {"relu"})
    assert len(mixed) == 5
    assert all(dtype == np.uint16 for dtype, _, _ in mixed.values())
    assert mixed == encodings("w8a16")


def test_cap_onnx_ir_version_lowers_only_newer_models(tmp_path):
    """EPContext models must load on on-device ORT builds that cap IR at 13."""
    import onnx
    from onnx import TensorProto, helper

    from libreyolo.export.qnn import _QNN_MAX_IR_VERSION, _cap_onnx_ir_version

    def _model(ir_version):
        inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
        out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
        graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [inp], [out])
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=ir_version
        )

    newer = tmp_path / "newer.onnx"
    onnx.save(_model(14), str(newer))
    assert _cap_onnx_ir_version(str(newer)) is True
    assert onnx.load(str(newer)).ir_version == _QNN_MAX_IR_VERSION

    older = tmp_path / "older.onnx"
    onnx.save(_model(9), str(older))
    assert _cap_onnx_ir_version(str(older)) is False
    assert onnx.load(str(older)).ir_version == 9


def test_fold_neg_inf_pad_into_maxpool_exact_and_guarded(tmp_path):
    """A dtype-minimum Pad before MaxPool folds into MaxPool pads, bit-exactly.

    The Darknet tiny stride-1 max-pool pads with finfo(float32).min through an
    un-simplified Constant -> Reshape -> Cast chain; left in the graph, W8A16
    calibration gives that tensor the range [-3.4e38, max] and zeroes every
    downstream activation.
    """
    import onnxruntime as ort

    from libreyolo.export.qnn import _fold_neg_inf_pad_into_maxpool
    from libreyolo.models.darknet.blocks import DarknetMaxPool

    torch_path = tmp_path / "darknet_pool.onnx"
    torch.onnx.export(
        DarknetMaxPool(size=2, stride=1).eval(),
        torch.randn(1, 3, 13, 13),
        str(torch_path),
        opset_version=13,
        dynamo=False,
        input_names=["x"],
        output_names=["y"],
    )
    raw = torch_path.read_bytes()
    assert any(n.op_type == "Pad" for n in onnx.load(str(torch_path)).graph.node)
    assert _fold_neg_inf_pad_into_maxpool(str(torch_path)) == 1
    folded = onnx.load(str(torch_path))
    assert not any(n.op_type == "Pad" for n in folded.graph.node)
    pool = next(n for n in folded.graph.node if n.op_type == "MaxPool")
    assert list(helper.get_attribute_value(
        next(a for a in pool.attribute if a.name == "pads")
    )) == [0, 0, 1, 1]

    arr = np.random.default_rng(0).standard_normal((1, 3, 13, 13)).astype(np.float32)
    ref = ort.InferenceSession(raw, providers=["CPUExecutionProvider"]).run(None, {"x": arr})[0]
    got = ort.InferenceSession(str(torch_path), providers=["CPUExecutionProvider"]).run(
        None, {"x": arr}
    )[0]
    np.testing.assert_array_equal(got, ref)

    # Guards: a finite pad value, or a non-MaxPool consumer, leaves the graph alone.
    def _graph(pad_value, consumer):
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
        inits = [
            helper.make_tensor("pads", TensorProto.INT64, [8], [0, 0, 0, 0, 0, 0, 1, 1]),
            helper.make_tensor("val", TensorProto.FLOAT, [], [pad_value]),
        ]
        pad = helper.make_node("Pad", ["x", "pads", "val"], ["p"], mode="constant")
        if consumer == "MaxPool":
            nxt = helper.make_node("MaxPool", ["p"], ["y"], kernel_shape=[2, 2], strides=[1, 1])
        else:
            nxt = helper.make_node("AveragePool", ["p"], ["y"], kernel_shape=[2, 2], strides=[1, 1])
        g = helper.make_graph([pad, nxt], "g", [x], [y], initializer=inits)
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])

    for value, consumer, expected in (
        (0.0, "MaxPool", 0),
        (-float(np.finfo(np.float32).max), "AveragePool", 0),
        (-float("inf"), "MaxPool", 1),
    ):
        path = tmp_path / f"guard_{expected}_{consumer}.onnx"
        onnx.save(_graph(value, consumer), str(path))
        assert _fold_neg_inf_pad_into_maxpool(str(path)) == expected


def test_efficientdet_candidate_parser_rounds_quantized_class_ids():
    """A W8A16 runtime returns class 2.0 as 1.9999; truncation would give class 1."""
    from libreyolo.backends.base import BaseBackend

    candidates = np.array(
        [
            [10.0, 10.0, 50.0, 60.0, 0.9, 1.9999],
            [20.0, 20.0, 40.0, 40.0, 0.8, 16.0004],
            [5.0, 5.0, 9.0, 9.0, 0.7, -0.0002],
            [5.0, 5.0, 9.0, 9.0, 0.1, 3.0],
        ],
        dtype=np.float32,
    )[None]
    boxes, scores, cls = BaseBackend._parse_efficientdet(
        [candidates], (100, 100), 100, 100, 0.25
    )
    assert cls.tolist() == [2, 16, 0]
    assert scores.shape == (3,) and boxes.shape == (3, 4)


def test_strip_identity_resize_exact_and_keeps_real_resizes(tmp_path):
    """Same-size Resizes (sizes from a static Shape chain or unit scales) go, real ones stay."""
    import onnxruntime as ort

    from libreyolo.export.qnn import _strip_identity_resize

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 16, 16])
    nodes = [
        # sizes = Concat(Shape(x)[:2], [8, 8]) -> identity (MoGe encoder pattern)
        helper.make_node("Shape", ["x"], ["shp"]),
        helper.make_node("Slice", ["shp", "s0", "s2"], ["nc"]),
        helper.make_node("Concat", ["nc", "hw"], ["sizes"], axis=0),
        helper.make_node("Resize", ["x", "", "", "sizes"], ["r0"], mode="linear"),
        # unit scales -> identity
        helper.make_node("Resize", ["r0", "", "ones"], ["r1"], mode="cubic"),
        helper.make_node("Relu", ["r1"], ["a"]),
        # real 2x upsample -> kept
        helper.make_node("Resize", ["a", "", "twos"], ["y"], mode="linear"),
    ]
    inits = [
        helper.make_tensor("s0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("s2", TensorProto.INT64, [1], [2]),
        helper.make_tensor("hw", TensorProto.INT64, [2], [8, 8]),
        helper.make_tensor("ones", TensorProto.FLOAT, [4], [1, 1, 1, 1]),
        helper.make_tensor("twos", TensorProto.FLOAT, [4], [1, 1, 2, 2]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "g", [x], [y], initializer=inits),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=9,
    )
    path = tmp_path / "resize.onnx"
    onnx.save(model, str(path))
    raw = path.read_bytes()

    assert _strip_identity_resize(str(path)) == 2
    resizes = [n for n in onnx.load(str(path)).graph.node if n.op_type == "Resize"]
    assert [n.output[0] for n in resizes] == ["y"]

    arr = np.random.default_rng(0).standard_normal((1, 3, 8, 8)).astype(np.float32)
    ref = ort.InferenceSession(raw, providers=["CPUExecutionProvider"]).run(None, {"x": arr})[0]
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": arr})[0]
    np.testing.assert_array_equal(got, ref)
    assert _strip_identity_resize(str(path)) == 0


def test_split_reducesum_keepdims0_is_exact_and_leaves_others(tmp_path):
    """DFL integrals (Softmax -> Mul -> ReduceSum keepdims=0) become ReduceSum + Squeeze."""
    import onnxruntime as ort

    from libreyolo.export.qnn import _split_reducesum_keepdims0

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 40, 4, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 40, 4])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 40, 4, 1])
    inits = [
        helper.make_tensor("proj", TensorProto.FLOAT, [8], list(range(8))),
        helper.make_tensor("axes", TensorProto.INT64, [1], [-1]),
    ]
    nodes = [
        helper.make_node("Softmax", ["x"], ["s"], axis=-1),
        helper.make_node("Mul", ["s", "proj"], ["m"]),
        helper.make_node("ReduceSum", ["m", "axes"], ["y"], name="dfl", keepdims=0),
        helper.make_node("ReduceSum", ["m", "axes"], ["z"], name="kept", keepdims=1),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "dfl", [x], [y, z], initializer=inits),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    path = tmp_path / "dfl.onnx"
    onnx.save(model, path)
    feed = {"x": np.random.default_rng(0).standard_normal((1, 40, 4, 8)).astype(np.float32)}
    before = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)

    assert _split_reducesum_keepdims0(str(path)) == 1
    after_model = onnx.load(path)
    ops = [n.op_type for n in after_model.graph.node]
    assert ops.count("Squeeze") == 1
    reduces = [n for n in after_model.graph.node if n.op_type == "ReduceSum"]
    assert all(
        helper.get_attribute_value(a) == 1
        for n in reduces
        for a in n.attribute
        if a.name == "keepdims"
    )
    after = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feed)
    assert before[0].shape == after[0].shape == (1, 40, 4)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert _split_reducesum_keepdims0(str(path)) == 0


def test_qnn_balanced_rounding_preserves_spatial_sums():
    values = (
        np.random.default_rng(42).uniform(-127, 127, (8, 4, 3, 3)).astype(np.float32)
    )
    values[0, 0] = 0.49
    values[0, 1] = -0.49
    rounded = qnn_module._round_qnn_kernels(values)
    assert rounded.dtype == np.int8
    assert rounded[0, 0].sum() == 4
    assert rounded[0, 1].sum() == -4
    assert np.abs(rounded - values).max() < 1
    assert np.abs((rounded - values).sum(axis=(-2, -1))).max() <= 0.5001
    np.testing.assert_array_equal(qnn_module._round_qnn_kernels(values), rounded)


def test_qnn_balancing_keeps_scales_and_unrelated_initializers(tmp_path):
    source, quantized = tmp_path / "source.onnx", tmp_path / "qdq.onnx"
    fp = np.full((2, 1, 3, 3), 0.49, dtype=np.float32)
    fp[1] *= 2
    params = {"w": fp, "other": fp}
    nodes = []
    tensors = []
    for name in params:
        nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [name + "_quantized", "scale", "zero"],
                [name],
                axis=0,
            )
        )
        tensors.append(
            onnx.numpy_helper.from_array(
                np.zeros_like(fp, dtype=np.int8), name + "_quantized"
            )
        )
    nodes.append(helper.make_node("Conv", ["input", "w"], ["output"]))
    tensors.extend(
        [
            onnx.numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "scale"),
            onnx.numpy_helper.from_array(np.zeros(2, dtype=np.int8), "zero"),
        ]
    )
    original = [onnx.numpy_helper.from_array(v, k) for k, v in params.items()]
    onnx.save(helper.make_model(helper.make_graph([], "fp", [], [], original)), source)
    onnx.save(
        helper.make_model(helper.make_graph(nodes, "qdq", [], [], tensors)), quantized
    )
    assert qnn_module._balance_qnn_conv_weights(str(source), str(quantized)) == 1
    result = {
        t.name: onnx.numpy_helper.to_array(t)
        for t in onnx.load(quantized).graph.initializer
    }
    np.testing.assert_array_equal(result["w_quantized"].sum(axis=(1, 2, 3)), [4, 4])
    np.testing.assert_array_equal(result["scale"], [1, 2])
    assert not result["other_quantized"].any()
    assert qnn_module._balance_qnn_conv_weights(str(source), str(quantized)) == 0


def test_qnn_device_requests_never_silently_change_backends():
    from libreyolo.backends.qnn import _resolve_qnn_backend_path

    ep = types.SimpleNamespace(get_qnn_htp_path=lambda: "libQnnHtp.so")
    assert _resolve_qnn_backend_path(ep, "npu") == ("libQnnHtp.so", "qnn:htp")
    for device in ("cpu", "gpu", "bad-device"):
        with pytest.raises(ValueError, match="htp"):
            _resolve_qnn_backend_path(ep, device)


@pytest.mark.parametrize("family", ["realesrgan", "quicksrnet", "nafnet", "swinir"])
def test_qnn_mixed_size_restore_calibration_before_stacking(tmp_path, family):
    import importlib

    from PIL import Image

    model = _FakeModelWrapper(family=family, task="restore")
    preprocess = importlib.import_module(
        f"libreyolo.models.{family}.utils"
    ).preprocess_numpy
    model._get_preprocess_numpy = lambda: preprocess
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (37, 18), (255, 0, 0)).save(folder / "a.png")
    Image.new("RGB", (14, 52), (0, 0, 255)).save(folder / "b.png")
    data = tmp_path / "calib.yaml"
    data.write_text(
        f"path: {tmp_path}\ntrain: images\nval: images\nnames: [object]\n",
        encoding="utf-8",
    )
    loader = QnnExporter(model)._load_calibration(str(data), (16, 32), 2, 1.0)
    batch = next(iter(loader))
    assert batch.shape == (2, 3, 16, 32)
    np.testing.assert_allclose(batch.mean(axis=(2, 3)), [[1, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.uint8])
def test_prepare_aihub_preserves_context_and_matches_runtime_input(
    tmp_path, monkeypatch, dtype
):
    from PIL import Image

    model = _make_dummy_onnx(tmp_path / "compiled.onnx", ep_context=True)
    quantized = dtype != np.float32
    if quantized:
        proto = onnx.load(model)
        graph = proto.graph
        graph.node[0].input[0] = "images_quantized"
        graph.node.insert(
            0,
            helper.make_node(
                "QuantizeLinear", ["images", "scale", "zero"], ["images_quantized"]
            ),
        )
        graph.initializer.extend(
            [
                onnx.numpy_helper.from_array(np.float32(0.00001).reshape(()), "scale"),
                onnx.numpy_helper.from_array(dtype(12).reshape(()), "zero"),
            ]
        )
        del proto.opset_import[:]
        proto.opset_import.extend(
            [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        onnx.save(proto, model)
    original = model.read_bytes()
    recorded = {}
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[1, 32, 32, 3],
        metadata={"model_family": "yolo9", "task": "detect", "input_layout": "nhwc"},
        run_recorder=recorded,
    )
    backend = QnnBackend(str(model))
    image = Image.new("RGB", (32, 32), (0, 100, 255))
    bundle, feed = backend.prepare_aihub(image, output_dir=tmp_path)
    assert model.read_bytes() == original
    folder = Path(bundle)
    assert folder.name.endswith(".onnx")
    assert (folder / "model.bin").read_bytes() == b"fake_qnn_context"
    wrapper = onnx.load(folder / "model.onnx", load_external_data=False)
    onnx.checker.check_model(wrapper)
    (node,) = wrapper.graph.node
    attrs = {a.name: a for a in node.attribute}
    assert attrs["ep_cache_context"].s == b"model.bin" and attrs["embed_mode"].i == 0
    key = "images_quantized" if quantized else "images"
    assert wrapper.graph.input[0].name == key == node.input[0]
    (value,) = feed[key]
    assert value.shape == (1, 32, 32, 3)
    assert value.dtype == dtype
    if dtype == np.uint8:
        np.testing.assert_array_equal(value[0, 0, 0], [12, 255, 255])
    elif quantized:
        np.testing.assert_array_equal(value[0, 0, 0], [12, 39228, 65535])
    else:
        np.testing.assert_allclose(value[0, 0, 0], [0, 100 / 255, 1])

    other = Image.new("RGB", (32, 32), (255, 0, 0))
    batch_dir = tmp_path / "multiple"
    _, multiple = backend.prepare_aihub([image, other], output_dir=batch_dir)
    assert len(list(batch_dir.iterdir())) == 1
    assert len(multiple[key]) == 2
    np.testing.assert_array_equal(multiple[key][0], value)
    red = [np.iinfo(dtype).max, 12, 12] if quantized else [1, 0, 0]
    np.testing.assert_array_equal(multiple[key][1][0, 0, 0], red)
    with pytest.raises(ValueError, match="at least one"):
        backend.prepare_aihub([], output_dir=batch_dir)
    assert len(list(batch_dir.iterdir())) == 1

    # The helper only accepts an embedded, batch-one context.
    backend._static_batch = 2
    with pytest.raises(ValueError, match="batch=1"):
        backend.prepare_aihub(image, output_dir=tmp_path)
    backend._static_batch = 1
    backend.model_path = str(folder / "model.onnx")
    with pytest.raises(ValueError, match="self-contained"):
        backend.prepare_aihub(image, output_dir=tmp_path)


def test_prepare_aihub_keeps_host_ops_between_partitions(tmp_path, monkeypatch):
    from PIL import Image

    model = _make_dummy_onnx(tmp_path / "compiled.onnx", ep_context=True)
    proto = onnx.load(model)
    graph = proto.graph
    graph.node[0].output[0] = "features"
    graph.node.extend(
        [
            helper.make_node("Relu", ["features"], ["activated"]),
            helper.make_node(
                "EPContext",
                ["activated"],
                ["output"],
                domain="com.microsoft",
                source="QNNExecutionProvider",
                main_context=0,
                embed_mode=1,
            ),
        ]
    )
    onnx.save(proto, model)
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[1, 32, 32, 3],
        metadata={"model_family": "yolo9", "task": "detect", "input_layout": "nhwc"},
        run_recorder={},
    )
    backend = QnnBackend(str(model))
    image = Image.new("RGB", (32, 32))
    bundle, _ = backend.prepare_aihub(image, output_dir=tmp_path)
    wrapper = onnx.load(Path(bundle) / "model.onnx", load_external_data=False)
    assert [n.op_type for n in wrapper.graph.node] == ["EPContext", "Relu", "EPContext"]
    assert [
        a.i for n in wrapper.graph.node for a in n.attribute if a.name == "embed_mode"
    ] == [0, 0]
    assert (Path(bundle) / "model.bin").read_bytes() == b"fake_qnn_context"

    graph.node[-1].attribute.append(
        helper.make_attribute("ep_cache_context", b"second")
    )
    onnx.save(proto, model)
    with pytest.raises(ValueError, match="one QNN binary"):
        backend.prepare_aihub(image, output_dir=tmp_path)


def test_rb3_memory_limit_is_specific_to_rfdetr_n_detect(caplog):
    def resolve(size="n", task="detect", name="rb3-gen2", **kwargs):
        return qnn_module.resolve_qnn_precision_for_model(
            "rfdetr", task, target=qnn_module.resolve_qnn_target(name=name), size=size, **kwargs
        )

    with pytest.raises(ValueError, match="QNN_COMMON_ERROR_MEM_ALLOC"):
        resolve()
    assert resolve(quantize="w8a16") == "w8a16"
    assert "QNN_COMMON_ERROR_MEM_ALLOC" in caplog.text
    assert resolve(task="obb") == "w8a16"
    assert resolve(name="68") == "w8a16"
    assert resolve(size="s") == "w8a16"
    assert resolve(name="79") == "fp16"


@pytest.mark.parametrize("shape", [(48, 48), (9, 15), (90, 42), (88, 96)])
def test_restore_calibration_preserves_native_pixels(shape):
    from libreyolo.backends.base import BaseBackend
    from libreyolo.models.quicksrnet.utils import preprocess_numpy

    model = _FakeModelWrapper(family="quicksrnet", task="restore")
    model._get_preprocess_numpy = lambda: preprocess_numpy
    calibrate = QnnExporter(model)._calibration_preprocess_numpy()
    source = np.random.default_rng(42).integers(0, 256, (*shape, 3), dtype=np.uint8)
    y, x = [max(0, (side - 64) // 2) for side in shape]
    crop = source[y : y + 64, x : x + 64]
    reference, *_ = BaseBackend._preprocess_restore(crop, (64, 64), "rgb")
    actual, _ = calibrate(source, (64, 64))
    np.testing.assert_array_equal(actual, reference[0].numpy())
    np.testing.assert_array_equal(
        actual[:, : crop.shape[0], : crop.shape[1]],
        crop.transpose(2, 0, 1).astype(np.float32) / 255,
    )


@pytest.mark.parametrize(
    "family,size",
    [
        ("yolo9", "t"),
        ("yolo9", "c"),
        ("yolo9_e2e", "m"),
        ("picodet", "l"),
        ("ppyoloe", "s"),
        ("yolonas", "s"),
        ("rfdetr", "n"),
    ],
)
def test_qnn_w8a8_opt_in(family, size):
    target = qnn_module.resolve_qnn_target(name="79")
    assert (
        qnn_module.resolve_qnn_precision_for_model(
            family, "detect", target=target, size=size, quantize=8
        )
        == "w8a8"
    )
    assert (
        qnn_module.resolve_qnn_precision_for_model(
            family, "detect", target=target, size=size, calibration=True
        )
        == "w8a16"
    )
    for task, variant in [("segment", size), ("detect", "x")]:
        exporter = QnnExporter(
            _FakeModelWrapper(family=family, size=variant, task=task)
        )
        with pytest.raises((ValueError, NotImplementedError), match="W8A8|blocked"):
            exporter(name="79", quantize="w8a8")


@pytest.mark.parametrize("size", ["s", "m"])
def test_w8a8_suggests_only_supported_picodet_sizes(size):
    with pytest.raises(ValueError, match=r"Supported sizes: l\."):
        qnn_module.resolve_qnn_precision_for_model(
            "picodet",
            "detect",
            target=qnn_module.resolve_qnn_target(name="79"),
            size=size,
            quantize=8,
        )


def test_qnn_w8a8_auto_path_and_calibration(monkeypatch):
    def capture(self, **kw):
        assert kw["int8"] and not kw["half"]
        return self._auto_output_path(kw["half"], kw["int8"])

    monkeypatch.setattr(BaseExporter, "__call__", capture)
    exporter = QnnExporter(_FakeModelWrapper())
    assert Path(exporter(name="sm8750", quantize=8)) == Path(
        "weights/LibreYOLO9t_79_w8a8_qnn.onnx"
    )
    assert Path(exporter(name="sm8750", int8=True)) == Path(
        "weights/LibreYOLO9t_79_w8a16_qnn.onnx"
    )


def test_w8a8_quantization_sets_unsigned_activations_on_both_passes(
    monkeypatch, tmp_path
):
    captured = {}
    _install_fake_ort_qnn(monkeypatch, captured)
    src = _make_dummy_onnx(tmp_path / "source.onnx")
    calls = []
    package = sys.modules["onnxruntime.quantization.execution_providers.qnn"]
    original = package.get_qnn_qdq_config

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(package, "get_qnn_qdq_config", capture)
    monkeypatch.setattr(
        qnn_module, "_concat_layout_chain_groups", lambda path: [["a", "b"]]
    )
    monkeypatch.setattr(
        qnn_module,
        "_qdq_activation_qparams",
        lambda path: {"a": (1.0, 10), "b": (2.0, 0)},
    )
    qnn_module._quantize_qnn_int8(
        str(src),
        str(tmp_path / "int8.onnx"),
        precision="w8a8",
        share_concat_layout_qparams=True,
        calibration_data=[np.zeros((1, 3, 32, 32), dtype=np.float32)],
    )
    assert len(calls) == 2
    assert all(
        c["activation_type"] == "QUInt8" and c["weight_type"] == "QInt8" for c in calls
    )
    assert calls[1]["init_overrides"]["a"] == [{"rmin": -10, "rmax": 510}]


@pytest.mark.parametrize(
    "family,layout,bins,strides",
    [
        ("yolo9", "yolo9_raw_heads_v1", 16, (8, 16, 32)),
        ("yolo9_e2e", "yolo9_raw_heads_v1", 16, (8, 16, 32)),
        ("yolonas", "yolonas_raw_heads_v1", 17, (8, 16, 32)),
        ("ppyoloe", "ppyoloe_raw_heads_v1", 17, (32, 16, 8)),
        ("picodet", "picodet_raw_heads_v1", 8, (8, 16, 32, 64)),
    ],
)
def test_qnn_w8a8_recovers_raw_heads_by_name(family, layout, bins, strides):
    from libreyolo.postprocess.yolonas_raw import (
        decode_raw_heads,
        raw_head_output_names,
    )

    names = raw_head_output_names(layout, strides)
    reg_max = bins if family.startswith("yolo9") else bins - 1
    meta = {
        "output_layout": layout,
        "output_names": json.dumps(names),
        "strides": json.dumps(strides),
        "grid_cell_offset": "0.5",
        "reg_max": str(reg_max),
        "output_windows": '{"cls":[-8,8]}',
    }
    model = object.__new__(QnnBackend)
    model.qnn_precision = "w8a8"
    model.output_names = list(reversed(names))
    arrays = [
        np.full((1, channels, side, side), 2 + 1 / side, np.float32)
        for side in [(96 + stride - 1) // stride for stride in strides]
        for channels in [4 * bins, 2]
    ]
    expected = decode_raw_heads(
        layout,
        arrays,
        reg_max=reg_max,
        strides=strides,
        grid_cell_offset=0.5,
        output_windows={"cls": (-8, 8)},
    )
    decoder = model._raw_head_decoder(meta, family, "detect")
    actual = decoder(list(reversed(arrays)))
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    for bad in [
        {"output_layout": ""},
        {"output_layout": "unknown"},
        {"strides": "[0]"},
        {"strides": json.dumps(strides[::-1])},
        {"strides": "[9,16,32]"},
        {"output_names": "[]"},
        {"reg_max": "0"},
        {"output_windows": "not-json"},
    ]:
        with pytest.raises(ValueError):
            model._raw_head_decoder({**meta, **bad}, family, "detect")
    model.output_names.pop()
    with pytest.raises(ValueError, match="output names"):
        model._raw_head_decoder(meta, family, "detect")


def test_qnn_missing_linux_runtime_reports_libatomic(monkeypatch, tmp_path):
    import ctypes

    _install_fake_ort_qnn(monkeypatch, {})
    monkeypatch.setattr(
        sys.modules["onnxruntime"], "InferenceSession", lambda *a, **k: None
    )
    monkeypatch.setattr(ctypes, "CDLL", MagicMock(side_effect=OSError("missing")))
    with pytest.raises(RuntimeError, match="libatomic1"):
        qnn_module.compile_qnn_context(
            "source.onnx",
            str(tmp_path / "out.onnx"),
            target=qnn_module.resolve_qnn_target(),
            precision="fp16",
            metadata={},
        )


def test_qnn_w8a8_layernorm_uses_activation_precision(tmp_path):
    from onnxruntime.quantization import QuantType

    scale = onnx.numpy_helper.from_array(np.ones(4, np.float32), "gamma")
    bias = onnx.numpy_helper.from_array(np.zeros(4, np.float32), "beta")
    node = helper.make_node("LayerNormalization", ["x", "gamma", "beta"], ["out"])
    graph = helper.make_graph([node], "ln", [], [], [scale, bias])
    path = tmp_path / "ln.onnx"
    onnx.save(helper.make_model(graph), path)
    assert qnn_module._collect_layernorm_overrides(
        path, activation_type=QuantType.QUInt8
    ) == {
        "gamma": [{"quant_type": QuantType.QUInt8}],
        "beta": [{"quant_type": QuantType.QUInt8}],
    }


def test_decode_aihub_uses_device_outputs_without_rerunning(monkeypatch, tmp_path):
    from PIL import Image

    model = _make_dummy_onnx(tmp_path / "compiled.onnx", ep_context=True)
    metadata = {
        "model_family": "yolo9",
        "size": "t",
        "task": "detect",
        "nc": "2",
        "input_layout": "nhwc",
        "qnn_precision": "w8a8",
        "output_layout": "yolo9_raw_heads_v1",
        "strides": "[8]",
        "output_names": '["p3_reg","p3_cls"]',
        "output_windows": "{}",
        "reg_max": "2",
        "grid_cell_offset": "0.5",
    }
    recorded = {}
    _install_fake_qnn_runtime(
        monkeypatch,
        input_shape=[1, 32, 32, 3],
        metadata=metadata,
        run_recorder=recorded,
        output_specs=[("p3_cls", [1, 2, 4, 4]), ("p3_reg", [1, 8, 4, 4])],
    )
    backend = QnnBackend(str(model))
    image = Image.new("RGB", (64, 64))
    logits = np.full((1, 2, 4, 4), -12.0, np.float32)
    logits[0, 1, 1, 1] = 4
    outputs = {"p3_reg": [np.zeros((1, 8, 4, 4), np.float32)], "p3_cls": [logits]}
    result = backend.decode_aihub(image, outputs)
    assert len(result) == 1
    assert result.boxes.cls.tolist() == [1]
    np.testing.assert_allclose(result.boxes.xyxy, [[16, 16, 32, 32]], atol=1e-4)
    assert not len(backend.decode_aihub(image, outputs, conf=0.999))
    assert not len(backend.decode_aihub(image, outputs, classes=[0]))
    assert not len(backend.decode_aihub(image, outputs, classes=0))
    assert backend.decode_aihub(image, outputs, classes=1).boxes.cls.tolist() == [1]
    # Different source geometry and different logits for the second sample.
    images = [image, Image.new("RGB", (128, 128))]
    multiple = {
        "p3_reg": outputs["p3_reg"] * 2,
        "p3_cls": [logits, logits[:, ::-1].copy()],
    }
    first, second = backend.decode_aihub(images, multiple)
    np.testing.assert_allclose(first.boxes.xyxy, result.boxes.xyxy)
    assert first.boxes.cls.tolist() == [1]
    assert second.boxes.cls.tolist() == [0]
    np.testing.assert_allclose(second.boxes.xyxy, [[32, 32, 64, 64]], atol=1e-4)
    assert [len(r) for r in backend.decode_aihub(tuple(images), multiple, classes=0)] == [0, 1]
    assert len(backend.decode_aihub([image], outputs)) == 1
    with pytest.raises(ValueError, match="at least one"):
        backend.decode_aihub([], outputs)
    with pytest.raises(ValueError, match="2 AI Hub samples"):
        backend.decode_aihub(images, {**multiple, "p3_cls": [logits]})
    for invalid in [logits[0], logits.astype(np.uint8)]:
        with pytest.raises(ValueError, match="p3_cls.*sample 1"):
            backend.decode_aihub(images, {**multiple, "p3_cls": [logits, invalid]})
    assert logits[0, 1, 1, 1] == 4
    assert "inputs" not in recorded
    for invalid in [
        {},
        {"p3_cls": []},
        {"p3_cls": [logits, logits]},
        {"p3_cls": [logits[0]]},
        {"p3_cls": [logits.astype(np.uint8)]},
    ]:
        with pytest.raises(ValueError, match="AI Hub"):
            backend.decode_aihub(image, {**outputs, **invalid} if invalid else invalid)
    backend._static_batch = 2
    with pytest.raises(ValueError, match="batch=1"):
        backend.decode_aihub(image, outputs)
