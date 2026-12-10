"""Unit tests for the LibreRTMDet family.

Smoke tests only — they verify the architecture builds at every size, the
forward returns the expected shape contract, and the postprocess returns the
expected dict schema. Numerical parity vs upstream is gated by the COCO val
mAP rather than a per-tensor diff (mmdet/mmcv aren't a runtime dep).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from libreyolo import LibreRTMDet
from libreyolo.models.rtmdet.nn import LibreRTMDetModel
from libreyolo.models.rtmdet.utils import (
    _distance2bbox,
    _make_grid_priors,
    postprocess,
)


SIZES = ["t", "s", "m", "l", "x"]

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("size", SIZES)
def test_build_and_forward(size):
    """Architecture builds and produces the expected per-level shapes."""
    model = LibreRTMDetModel(size=size, nc=80).eval()
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        cls_scores, bbox_preds = model(x)

    expected_levels = [(80, 80), (40, 40), (20, 20)]
    assert len(cls_scores) == 3
    assert len(bbox_preds) == 3
    for cls, reg, (h, w) in zip(cls_scores, bbox_preds, expected_levels):
        assert cls.shape == (1, 80, h, w)
        assert reg.shape == (1, 4, h, w)


@pytest.mark.parametrize(
    "size,exp_on_reg",
    [("t", False), ("s", False), ("m", True), ("l", True), ("x", True)],
)
def test_exp_on_reg_per_size(size, exp_on_reg):
    """tiny / s use linear reg, m / l / x use exp(reg). Empirically pinned to
    match the published COCO weight checkpoints."""
    model = LibreRTMDetModel(size=size, nc=80)
    assert model.head.exp_on_reg is exp_on_reg


def test_share_conv_aliasing():
    """share_conv=True aliases cls_convs[n][i].conv across levels.

    The state_dict will only persist one conv per stacked-conv index, but
    PyTorch leaves the aliased Parameters in place. Verify by checking
    Python-id equality of the .conv submodules.
    """
    model = LibreRTMDetModel(size="t", nc=80)
    head = model.head
    for i in range(head.stacked_convs):
        assert id(head.cls_convs[0][i].conv) == id(head.cls_convs[1][i].conv)
        assert id(head.cls_convs[0][i].conv) == id(head.cls_convs[2][i].conv)
        assert id(head.reg_convs[0][i].conv) == id(head.reg_convs[1][i].conv)


def test_export_context_unshares_only_the_temporary_rtmdet_copy():
    from libreyolo.export.exporter import ExecuTorchExporter

    wrapper = LibreRTMDet(None, size="t", nb_classes=2, device="cpu")
    original_head = wrapper.model.head

    with ExecuTorchExporter(wrapper)._model_context(
        torch.device("cpu"), False, False, 1, (64, 64)
    ) as (prepared, _):
        for index in range(original_head.stacked_convs):
            assert (
                id(prepared.head.cls_convs[0][index].conv)
                != id(prepared.head.cls_convs[1][index].conv)
            )
            assert (
                id(prepared.head.reg_convs[0][index].conv)
                != id(prepared.head.reg_convs[1][index].conv)
            )
            assert (
                id(original_head.cls_convs[0][index].conv)
                == id(original_head.cls_convs[1][index].conv)
            )

    for index in range(original_head.stacked_convs):
        assert (
            id(original_head.cls_convs[0][index].conv)
            == id(original_head.cls_convs[1][index].conv)
        )


def test_grid_priors_corner_offset():
    """``_make_grid_priors`` uses MlvlPointGenerator(offset=0) — corners, not centers.

    For 640x640 input at stride 8, the very first prior is at (0, 0). Using
    offset=0.5 would put it at (4, 4). This is the trap the reviewer flagged.
    """
    fake = [
        torch.zeros(1, 1, 80, 80),
        torch.zeros(1, 1, 40, 40),
        torch.zeros(1, 1, 20, 20),
    ]
    pts = _make_grid_priors(fake, [8, 16, 32])
    assert pts.shape == (8400, 2)
    assert pts[0].tolist() == [0.0, 0.0]
    # Second prior on level 0 is at (8, 0).
    assert pts[1].tolist() == [8.0, 0.0]
    # First prior on level 1 (stride 16) lands at index 6400.
    assert pts[6400].tolist() == [0.0, 0.0]


def test_distance2bbox():
    points = torch.tensor([[10.0, 20.0], [50.0, 60.0]])
    distance = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    boxes = _distance2bbox(points, distance)
    assert boxes.tolist() == [[9.0, 18.0, 13.0, 24.0], [45.0, 54.0, 57.0, 68.0]]


def test_postprocess_shape_contract():
    """Postprocess returns the canonical {boxes, scores, classes, num_detections} dict."""
    cls = (
        torch.zeros(1, 80, 80, 80) - 10.0,  # all near-zero post-sigmoid
        torch.zeros(1, 80, 40, 40) - 10.0,
        torch.zeros(1, 80, 20, 20) - 10.0,
    )
    reg = (
        torch.full((1, 4, 80, 80), 32.0),
        torch.full((1, 4, 40, 40), 32.0),
        torch.full((1, 4, 20, 20), 32.0),
    )
    out = postprocess((cls, reg), conf_thres=0.25, iou_thres=0.65, input_size=640)
    # All scores below 0.25, no detections.
    assert out["num_detections"] == 0
    assert out["boxes"] == []


def test_postprocess_clips_to_original_size_after_letterbox_inverse():
    cls = (
        torch.zeros(1, 80, 80, 80) - 10.0,
        torch.zeros(1, 80, 40, 40) - 10.0,
        torch.zeros(1, 80, 20, 20) - 10.0,
    )
    reg = (
        torch.full((1, 4, 80, 80), 1.0),
        torch.full((1, 4, 40, 40), 1.0),
        torch.full((1, 4, 20, 20), 1.0),
    )
    cls[0][0, 0, 0, 0] = 10.0
    reg[0][0, :, 0, 0] = torch.tensor([10.0, 10.0, 700.0, 640.0])

    out = postprocess(
        (cls, reg),
        conf_thres=0.25,
        iou_thres=0.65,
        input_size=640,
        original_size=(640, 320),
        ratio=1.0,
    )

    assert out["num_detections"] == 1
    assert out["boxes"][0] == [0.0, 0.0, 640.0, 320.0]


def test_factory_registration():
    """LibreYOLO factory recognises a converted LibreRTMDet checkpoint."""
    # We test the discriminator classmethods directly, no I/O.
    fake_sd = {
        "head.rtm_cls.0.weight": torch.zeros(80, 96, 1, 1),
        "head.rtm_reg.0.weight": torch.zeros(4, 96, 1, 1),
        "backbone.stem.0.conv.weight": torch.zeros(12, 3, 3, 3),
    }
    assert LibreRTMDet.can_load(fake_sd)
    assert LibreRTMDet.detect_size(fake_sd) == "t"
    assert LibreRTMDet.detect_nb_classes(fake_sd) == 80


def test_export_mode_returns_flat_tensor():
    """In export mode the head returns a single (B, N, 4 + nc) tensor."""
    model = LibreRTMDetModel(size="t", nc=80).eval()
    model.head.export = True
    x = torch.zeros(1, 3, 640, 640)
    with torch.no_grad():
        out = model(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 8400, 84)  # 80*80 + 40*40 + 20*20 = 8400; 4 box + 80 cls


def test_trainer_filters_targets_by_width_and_height():
    """Zero-height boxes are padding/invalid; cy=0 is still a valid coordinate."""
    from libreyolo.models.rtmdet.trainer import RTMDetTrainer

    class DummyModel:
        def __call__(self, imgs):
            return (), ()

    captured = {}

    def loss_fn(cls_scores, bbox_preds, gt_boxes_list, gt_labels_list):
        captured["boxes"] = gt_boxes_list
        captured["labels"] = gt_labels_list
        return {"total_loss": torch.tensor(0.0)}

    trainer = RTMDetTrainer.__new__(RTMDetTrainer)
    trainer.model = DummyModel()
    trainer._loss_fn = loss_fn

    targets = torch.tensor(
        [
            [
                [0.0, 10.0, 20.0, 5.0, 0.0],
                [1.0, 10.0, 0.0, 6.0, 8.0],
            ]
        ]
    )

    trainer.on_forward(torch.zeros(1, 3, 32, 32), targets)

    assert captured["labels"][0].tolist() == [1]
    assert captured["boxes"][0].tolist() == [[7.0, -4.0, 13.0, 4.0]]


def test_loss_forward_backward_smoke():
    """RTMDetLoss runs forward + backward and produces non-zero gradients."""
    from libreyolo.models.rtmdet.loss import RTMDetLoss

    model = LibreRTMDetModel(size="t", nc=80).train()
    x = torch.randn(2, 3, 640, 640, requires_grad=False)
    cls_scores, bbox_preds = model(x)

    gt_boxes = [
        torch.tensor([[100.0, 100.0, 300.0, 300.0], [200.0, 50.0, 400.0, 250.0]]),
        torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
    ]
    gt_labels = [torch.tensor([0, 1]), torch.tensor([5])]

    loss_fn = RTMDetLoss(num_classes=80)
    out = loss_fn(cls_scores, bbox_preds, gt_boxes, gt_labels)
    assert "total_loss" in out
    assert torch.is_tensor(out["total_loss"]) and out["total_loss"].requires_grad
    out["total_loss"].backward()
    n_with_grad = sum(
        1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0
    )
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    # Random init means some BN weights may produce zero outputs and zero grads
    # for the corresponding column on a small synthetic batch. With EMA-loaded
    # weights all 240 see grads; with random init we see ~95%. Either is fine
    # for a smoke test — the contract is "non-trivial coverage", not "100%".
    assert n_with_grad / n_total >= 0.9, (
        f"only {n_with_grad}/{n_total} params got grads"
    )


def test_assigner_handles_empty_gt():
    """DynamicSoftLabelAssigner returns sensible output when an image has no GT."""
    from libreyolo.models.rtmdet.loss import (
        DynamicSoftLabelAssigner,
        MlvlPointGenerator,
    )

    priors = MlvlPointGenerator((8, 16, 32)).grid_priors(
        [(80, 80), (40, 40), (20, 20)], device="cpu"
    )
    pred_bboxes = torch.zeros(2, priors.shape[0], 4)
    pred_scores = torch.zeros(2, priors.shape[0], 80)
    gt_bboxes = torch.zeros(2, 1, 4)
    gt_labels = torch.zeros(2, 1, 1)
    pad_flag = torch.zeros(2, 1, 1)  # all padding, no real GTs

    assigner = DynamicSoftLabelAssigner(num_classes=80)
    out = assigner(pred_bboxes, pred_scores, priors, gt_labels, gt_bboxes, pad_flag)
    # All priors should be background (label = num_classes)
    assert (out["assigned_labels"] == 80).all()


@pytest.mark.parametrize("format", ["onnx", "torchscript", "openvino"])
def test_exported_raw_parity(tmp_path, format):
    if format == "onnx":
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
    if format == "openvino":
        pytest.importorskip("openvino")
    from libreyolo import LibreYOLO

    torch.manual_seed(0)
    model = LibreRTMDet(size="t", nb_classes=3, device="cpu")
    model.model.eval()
    tensor = torch.rand(1, 3, 96, 96)
    model.model.head.export = True
    with torch.no_grad():
        native = model.model(tensor).numpy()
    model.model.head.export = False

    artifact = model.export(
        format=format,
        imgsz=96,
        dynamic=False,
        output_path=str(tmp_path / f"rtmdet.{format}"),
    )
    backend = LibreYOLO(artifact, device="cpu")
    actual = backend._run_inference(tensor.numpy())[0]
    np.testing.assert_allclose(actual, native, rtol=1e-4, atol=1e-4)
    if format == "openvino":
        image = np.random.default_rng(46).integers(
            0, 256, size=(72, 96, 3), dtype=np.uint8
        )
        result = backend.predict(image, conf=0.99)
        assert result.boxes is not None
        assert result.orig_shape == (72, 96)


def test_head_init_uses_focal_prior_bias():
    """A fresh (or rebuilt) head must start with the mmdet focal prior on
    rtm_cls so all priors score ~0.01, not ~0.5. Without it, the first QFL
    batch after an nc rebuild produces a ~1e5x loss/gradient shock that
    destroys the pretrained backbone (issue #566)."""
    import math

    from libreyolo.models.rtmdet.nn import LibreRTMDetModel

    model = LibreRTMDetModel(size="t", nc=3)
    expected = -math.log((1 - 0.01) / 0.01)
    for conv in model.head.rtm_cls:
        assert torch.allclose(conv.bias, torch.full_like(conv.bias, expected))
        assert float(conv.weight.std()) < 0.05  # Normal(std=0.01), not kaiming


def test_loss_finite_with_fp16_predictions_and_large_boxes():
    """Loss math must run in fp32: pixel-space box areas overflow fp16
    (640^2 >> 65504) and turned the GIoU term into NaN under AMP (issue #566)."""
    from libreyolo.models.rtmdet.loss import RTMDetLoss

    torch.manual_seed(0)
    loss_fn = RTMDetLoss(num_classes=3, strides=(8, 16, 32))
    sizes = [(80, 80), (40, 40), (20, 20)]
    cls_scores = [torch.randn(2, 3, h, w).half() for h, w in sizes]
    # Large positive distances so decoded boxes span most of a 640 canvas.
    bbox_preds = [(torch.rand(2, 4, h, w) * 400 + 200).half() for h, w in sizes]
    gt_boxes = [torch.tensor([[10.0, 10.0, 620.0, 620.0]]) for _ in range(2)]
    gt_labels = [torch.tensor([1]) for _ in range(2)]

    out = loss_fn(cls_scores, bbox_preds, gt_boxes, gt_labels)
    assert torch.isfinite(out["total_loss"])
    assert torch.isfinite(out["loss_bbox"])
