"""YOLO9 pose postprocess and export-forward contract."""

from __future__ import annotations

import pytest
import torch

from libreyolo.models.yolo9.nn import LibreYOLO9Model
from libreyolo.postprocess.yolo9 import postprocess

pytestmark = pytest.mark.unit


def _synthetic_output(num_keypoints: int = 17, nc: int = 1, n_anchors: int = 100):
    torch.manual_seed(0)
    boxes = torch.rand(n_anchors, 4) * 300 + 100  # xyxy in input pixels
    boxes[:, 2:] += boxes[:, :2]
    scores = torch.rand(n_anchors, nc)
    scores[:5] = 0.9
    keypoints = torch.rand(1, n_anchors, num_keypoints, 3) * 400
    keypoints[..., 2] = torch.rand(1, n_anchors, num_keypoints)
    # Model contract: (B, 4 + nc, N) — anchors on dim 1.
    return {
        "predictions": torch.cat((boxes, scores), dim=1).T.unsqueeze(0),
        "keypoints": keypoints,
    }


def test_postprocess_carries_keypoints_through_nms():
    out = _synthetic_output()
    result = postprocess(
        out,
        conf_thres=0.5,
        iou_thres=0.7,
        input_size=640,
        original_size=(640, 640),
        max_det=50,
    )
    assert result["num_detections"] > 0
    assert "keypoints" in result
    kpts = result["keypoints"]
    assert kpts.shape[0] == result["num_detections"]
    assert kpts.shape[1:] == (17, 3)


def test_postprocess_keypoints_track_kept_boxes():
    """The i-th returned detection's keypoints are the i-th kept anchor's."""
    out = _synthetic_output()
    # One clearly-best anchor: class scores live in feature row 4, anchors on
    # dim 2. Zero every anchor's score, then lift anchor 4 only.
    out["predictions"][0, 4, :] = 0.0
    out["predictions"][0, 4, 4] = 0.99
    result = postprocess(
        out,
        conf_thres=0.5,
        iou_thres=0.5,
        input_size=640,
        original_size=(640, 640),
        max_det=50,
    )
    assert result["num_detections"] == 1
    kept_box = torch.tensor(result["boxes"][0])
    src_box = out["predictions"][0, :4, 4]
    assert torch.allclose(kept_box, src_box, atol=1e-4)
    kpts = result["keypoints"]
    assert torch.allclose(
        torch.tensor(kpts[0][..., :2]), out["keypoints"][0, 4, :, :2], atol=1e-4
    )


def test_postprocess_unletterboxes_keypoints():
    """Center-padded letterbox: keypoint coords are unshifted and unscaled."""
    out = _synthetic_output()
    out["predictions"][0, 4, :] = 0.0
    out["predictions"][0, 4, 4] = 0.99
    # Anchor 4's keypoints sit at input-pixel (400, 300).
    out["keypoints"][0, 4, :, 0] = 400.0
    out["keypoints"][0, 4, :, 1] = 300.0
    result = postprocess(
        out,
        conf_thres=0.5,
        iou_thres=0.5,
        input_size=640,
        original_size=(1280, 640),  # 2:1 image, letterboxed to the top/bottom
        max_det=50,
        letterbox_pad="center",
    )
    assert result["num_detections"] == 1
    kpts = torch.tensor(result["keypoints"][0])
    # ratio = 0.5 (1280-wide source into 640), pad_left = 0, pad_top = 160.
    assert torch.allclose(kpts[:, 0], torch.full((17,), 800.0), atol=1e-3)
    assert torch.allclose(kpts[:, 1], torch.full((17,), 280.0), atol=1e-3)


def test_export_forward_returns_keypoint_tensor():
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.eval()
    model.head.export = True
    try:
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 640, 640))
        assert isinstance(out, tuple) and len(out) == 2
        y, kpts = out
        assert y.shape == (1, 5, 8400)
        assert kpts.shape == (1, 8400, 17, 3)
    finally:
        model.head.export = False


def test_detect_export_forward_unchanged():
    model = LibreYOLO9Model(config="t", nb_classes=80)
    model.eval()
    model.head.export = True
    try:
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 640, 640))
        assert torch.is_tensor(out)
        assert out.shape == (1, 84, 8400)
    finally:
        model.head.export = False
