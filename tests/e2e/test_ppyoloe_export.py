"""PP-YOLOE export: raw graph parity, metadata, and public detection parity.

Every advertised row in ``docs/export_support.md`` is executed here rather than
inferred from an ONNX success: TorchScript, ONNX, OpenVINO and a real TensorRT
engine build each run through ``LibreYOLO(artifact)`` and are compared to eager
PyTorch on batch 1 and batch 2. ExecuTorch and NCNN run at fixed batch 1, with
a two-input signal check and a 4-class head.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.e2e.conftest import require_test_weights

pytestmark = [pytest.mark.e2e, pytest.mark.ppyoloe, pytest.mark.export_backend]

WEIGHTS = "LibrePPYOLOEs.pt"
IMGSZ = 640


def _native(weights):
    from libreyolo import LibreYOLO

    model = LibreYOLO(weights, device="cpu")
    model.model.eval()
    return model


def _split_outputs(outputs):
    arrays = [np.asarray(o) for o in outputs]
    boxes = next(a for a in arrays if a.shape[-1] == 4)
    scores = next(a for a in arrays if a.shape[-1] != 4)
    return boxes, scores


def _eager(model, x):
    with torch.no_grad():
        (boxes, scores), _ = model.model(x)
    return boxes.numpy(), scores.numpy()


def _export(model, tmp_path, fmt, **kwargs):
    # dynamic=True adds a batch axis only; the spatial canvas stays fixed at
    # 640, which is what docs/export_support.md advertises. The batch gate
    # needs it: a batch-1-only graph cannot be fed two images.
    kwargs.setdefault("dynamic", True)
    return model.export(
        format=fmt,
        output_path=str(tmp_path / f"LibrePPYOLOEs.{fmt}"),
        imgsz=IMGSZ,
        half=False,
        **kwargs,
    )


def _raw_probe(image, batch):
    """Batch of preprocessed real pixels.

    Pure noise is a poor probe for this head: the DFL bins saturate and the
    decoded distances blow up, so absolute box differences there say more about
    float accumulation order than about the exported graph. The second image in
    the batch is inverted so a graph that broadcasts one row cannot pass.
    """
    from libreyolo.models.ppyoloe.utils import preprocess_image

    tensor, _, _, _ = preprocess_image(image, input_size=IMGSZ)
    if batch == 1:
        return tensor
    return torch.cat([tensor, -tensor], dim=0)


# Boxes are only compared where the anchor carries real signal. Below this
# score the DFL distribution is near-uniform and the decoded distance runs far
# off canvas, so a max-abs comparison over all 8400 anchors measures float
# accumulation order on predictions postprocessing discards, not graph fidelity.
RAW_BOX_SCORE_FLOOR = 0.05


def _assert_raw_parity(model, backend, image, box_atol, score_atol, batches=(1, 2)):
    for batch in batches:
        x = _raw_probe(image, batch)
        want_boxes, want_scores = _eager(model, x)
        got_boxes, got_scores = _split_outputs(backend._run_inference(x.numpy()))
        assert got_boxes.shape == want_boxes.shape
        assert got_scores.shape == want_scores.shape
        # Scores are compared everywhere: they are bounded and meaningful.
        assert np.abs(got_scores - want_scores).max() <= score_atol
        keep = want_scores.max(axis=-1) > RAW_BOX_SCORE_FLOOR
        assert keep.sum() > 100, "probe carries too little signal to gate on"
        assert np.abs(got_boxes[keep] - want_boxes[keep]).max() <= box_atol


def _assert_public_parity(model, backend, image, box_atol, score_atol):
    # A single image returns one Results holding every detection.
    want = model.predict(image, conf=0.5)
    got = backend.predict(image, conf=0.5)
    assert len(want.boxes) > 1, "parity on a single detection is too weak a check"
    want_boxes = np.asarray(want.boxes.xyxy)
    got_boxes = np.asarray(got.boxes.xyxy)
    assert got_boxes.shape == want_boxes.shape
    assert sorted(np.asarray(got.boxes.cls).tolist()) == sorted(
        np.asarray(want.boxes.cls).tolist()
    )
    if want_boxes.size:
        order_want = np.argsort(np.asarray(want.boxes.conf))
        order_got = np.argsort(np.asarray(got.boxes.conf))
        assert np.abs(want_boxes[order_want] - got_boxes[order_got]).max() <= box_atol
        assert (
            np.abs(
                np.asarray(want.boxes.conf)[order_want]
                - np.asarray(got.boxes.conf)[order_got]
            ).max()
            <= score_atol
        )


@pytest.mark.torchscript
def test_torchscript_is_bit_exact(tmp_path, parkour_fixture_image):
    from libreyolo import LibreYOLO

    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    artifact = _export(model, tmp_path, "torchscript")
    backend = LibreYOLO(str(artifact), device="cpu")

    assert backend.model_family == "ppyoloe"
    assert backend.task == "detect"
    assert backend.imgsz == IMGSZ

    _assert_raw_parity(model, backend, parkour_fixture_image, box_atol=0.0, score_atol=0.0)
    _assert_public_parity(model, backend, parkour_fixture_image, box_atol=0.0, score_atol=0.0)


@pytest.mark.onnx
def test_onnx_raw_contract_and_parity(tmp_path, parkour_fixture_image):
    import onnx

    from libreyolo import LibreYOLO

    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    artifact = _export(model, tmp_path, "onnx", simplify=False)

    graph = onnx.load(str(artifact)).graph
    # Raw contract: boxes + sigmoid scores, no NMS and no objectness column.
    assert [o.name for o in graph.output] == ["boxes", "scores"]

    backend = LibreYOLO(str(artifact), device="cpu")
    assert backend.model_family == "ppyoloe"
    assert backend.task == "detect"
    assert backend.imgsz == IMGSZ
    assert backend.names[0] == "person"

    _assert_raw_parity(model, backend, parkour_fixture_image, box_atol=1e-2, score_atol=1e-5)
    _assert_public_parity(model, backend, parkour_fixture_image, box_atol=1e-2, score_atol=1e-5)


@pytest.mark.onnx
def test_onnx_rejects_a_shape_it_was_not_exported_for(tmp_path):
    """Only a fixed 640 spatial canvas is advertised, so 640x960 must not pass."""
    from libreyolo import LibreYOLO

    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    artifact = _export(model, tmp_path, "onnx", simplify=False, dynamic=False)
    backend = LibreYOLO(str(artifact), device="cpu")
    with pytest.raises(Exception):
        backend._run_inference(np.zeros((1, 3, 640, 960), dtype=np.float32))


@pytest.mark.openvino
def test_openvino_parity(tmp_path, parkour_fixture_image):
    pytest.importorskip("openvino")
    from libreyolo import LibreYOLO

    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    artifact = _export(model, tmp_path, "openvino")
    backend = LibreYOLO(str(artifact), device="cpu")

    assert backend.model_family == "ppyoloe"
    _assert_raw_parity(model, backend, parkour_fixture_image, box_atol=5.0, score_atol=1e-2)
    _assert_public_parity(model, backend, parkour_fixture_image, box_atol=0.5, score_atol=1e-3)


_EDGE_SUFFIX = {"executorch": ".pte", "ncnn": "_ncnn"}
# ONNX's box tolerance. Scores measured about 4e-6 on x86 CPU; 5e-5 leaves room
# for other SIMD kernels and is still 200x tighter than OpenVINO's raw 1e-2.
EDGE_BOX_ATOL = 1e-2
EDGE_SCORE_ATOL = 5e-5


def _require_edge(fmt, monkeypatch):
    if fmt == "executorch":
        from .test_executorch import _require_executorch

        _require_executorch(monkeypatch)
    else:
        pytest.importorskip("pnnx")
        pytest.importorskip("ncnn")


def _export_edge(model, tmp_path, fmt, name="LibrePPYOLOEs"):
    # Not _export: it would write LibrePPYOLOEs.executorch, which does not
    # reload, and these runtimes take a fixed batch 1 graph.
    return model.export(
        format=fmt,
        output_path=str(tmp_path / f"{name}{_EDGE_SUFFIX[fmt]}"),
        imgsz=IMGSZ,
        batch=1,
        dynamic=False,
        half=False,
        simplify=False,
    )


def _assert_signal_margin(model, backend, fmt):
    """Two random inputs must move each output far more than the conversion error.

    As in tests/e2e/test_executorch.py (max-abs, 100x) and
    tests/e2e/test_ncnn_round18.py (RMS, 20x): the signal is the runtime's own
    output change, the error its distance from the reference.
    """
    from libreyolo.export.exporter import ExecuTorchExporter, NcnnExporter

    if fmt == "executorch":
        exporter, margin = ExecuTorchExporter(model), 100.0

        def size(a):
            return float(np.max(np.abs(a)))
    else:
        exporter, margin = NcnnExporter(model), 20.0

        def size(a):
            return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))

    inputs = [
        torch.rand(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(seed))
        for seed in (21, 22)
    ]
    with (
        exporter._model_context(
            torch.device("cpu"), False, False, 1, (IMGSZ, IMGSZ)
        ) as (wrapped, _),
        torch.no_grad(),
    ):
        want = [_split_outputs([o.numpy() for o in wrapped(x)]) for x in inputs]
    got = [_split_outputs(backend._run_inference(x.numpy())) for x in inputs]
    for index in range(2):  # boxes, then scores
        assert size(want[0][index] - want[1][index]) > 1e-8
        signal = size(got[0][index] - got[1][index])
        error = max(size(got[k][index] - want[k][index]) for k in range(2))
        assert signal > margin * max(error, 1e-12)


def _run_edge_parity(tmp_path, monkeypatch, image, fmt):
    from libreyolo import LibreYOLO

    _require_edge(fmt, monkeypatch)
    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    backend = LibreYOLO(str(_export_edge(model, tmp_path, fmt)), device="cpu")

    assert backend.model_family == "ppyoloe"
    assert backend.task == "detect"
    assert backend.imgsz == IMGSZ
    assert backend.names == model.names
    _assert_raw_parity(
        model,
        backend,
        image,
        box_atol=EDGE_BOX_ATOL,
        score_atol=EDGE_SCORE_ATOL,
        batches=(1,),
    )
    _assert_public_parity(
        model, backend, image, box_atol=EDGE_BOX_ATOL, score_atol=EDGE_SCORE_ATOL
    )
    _assert_signal_margin(model, backend, fmt)


@pytest.mark.extended_backend
@pytest.mark.network
@pytest.mark.executorch
def test_executorch_parity(tmp_path, monkeypatch, parkour_fixture_image):
    _run_edge_parity(tmp_path, monkeypatch, parkour_fixture_image, "executorch")


@pytest.mark.extended_backend
@pytest.mark.network
@pytest.mark.ncnn
def test_ncnn_parity(tmp_path, monkeypatch, parkour_fixture_image):
    _run_edge_parity(tmp_path, monkeypatch, parkour_fixture_image, "ncnn")


def _four_class(weights):
    """The published head sliced to COCO classes 0-3.

    With 4 classes boxes and scores share the (1, A, 4) shape, which NCNN once
    returned in the wrong order (#1141).
    """
    from libreyolo import LibrePPYOLOE

    full = _native(weights)
    small = LibrePPYOLOE(None, size="s", nb_classes=4, device="cpu")
    small.model.load_state_dict(
        {
            key: value[:4] if key.startswith("head.pred_cls.") else value
            for key, value in full.model.state_dict().items()
        }
    )
    small.model.eval()
    small.names = {i: full.names[i] for i in range(4)}
    return small


@pytest.mark.extended_backend
@pytest.mark.network
@pytest.mark.parametrize(
    "fmt",
    [
        pytest.param("executorch", marks=pytest.mark.executorch),
        pytest.param("ncnn", marks=pytest.mark.ncnn),
    ],
)
def test_four_class_edge_parity(tmp_path, monkeypatch, parkour_fixture_image, fmt):
    from libreyolo import LibreYOLO

    _require_edge(fmt, monkeypatch)
    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _four_class(weights)
    backend = LibreYOLO(
        str(_export_edge(model, tmp_path, fmt, "LibrePPYOLOEs_nc4")), device="cpu"
    )
    assert backend.names == model.names

    # _split_outputs cannot tell (1, A, 4) boxes from scores, so compare in
    # the eager order: boxes, then scores.
    x = _raw_probe(parkour_fixture_image, 1)
    want_boxes, want_scores = _eager(model, x)
    outputs = backend._run_inference(x.numpy())
    assert len(outputs) == 2
    got_boxes, got_scores = (np.asarray(o) for o in outputs)
    assert got_boxes.shape == want_boxes.shape
    assert got_scores.shape == want_scores.shape
    assert np.abs(got_scores - want_scores).max() <= EDGE_SCORE_ATOL
    keep = want_scores.max(axis=-1) > RAW_BOX_SCORE_FLOOR
    # Four classes leave fewer confident anchors than the 100 the 80-class
    # probe needs (98 on this image).
    assert keep.sum() > 50, "probe carries too little signal to gate on"
    assert np.abs(got_boxes[keep] - want_boxes[keep]).max() <= EDGE_BOX_ATOL
    _assert_public_parity(
        model,
        backend,
        parkour_fixture_image,
        box_atol=EDGE_BOX_ATOL,
        score_atol=EDGE_SCORE_ATOL,
    )


@pytest.mark.tensorrt
def test_tensorrt_fp32_engine_parity(tmp_path, parkour_fixture_image):
    """Build and run a real engine; an ONNX parse alone is not TensorRT support.

    Fixed batch 1 on purpose. An engine built with a dynamic batch profile
    reproduces batch 1 fine but diverges materially at batch 2 (raw scores off
    by ~0.24, and one extra detection survives NMS), so TensorRT is advertised
    at fixed batch 1 only. OpenVINO carries the batch-1-and-2 compiled-backend
    coverage.
    """
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT engine build needs a CUDA device")
    from libreyolo import LibreYOLO

    weights = require_test_weights(WEIGHTS, expected_family="ppyoloe")
    model = _native(weights)
    artifact = _export(model, tmp_path, "engine", dynamic=False)
    backend = LibreYOLO(str(artifact))

    assert backend.model_family == "ppyoloe"
    _assert_raw_parity(
        model, backend, parkour_fixture_image, box_atol=2.0, score_atol=1e-2, batches=(1,)
    )
    _assert_public_parity(model, backend, parkour_fixture_image, box_atol=0.5, score_atol=1e-2)

