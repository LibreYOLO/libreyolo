"""YOLO9 pose head: keypoint towers, decode and pose loss wiring."""

from __future__ import annotations

import pytest
import torch

from libreyolo.models.yolo9.loss import YOLO9Loss
from libreyolo.models.yolo9.nn import LibreYOLO9Model
from libreyolo.models.yolo9.pose_loss import YOLO9PoseLoss

pytestmark = pytest.mark.unit

SIZES = ("t", "s", "m", "c")


def _make_targets(batch: int, max_labels: int, k: int) -> torch.Tensor:
    """Pixel-space pose slab (the layout the pose collate delivers)."""
    targets = torch.zeros(batch, max_labels, 5 + 3 * k)
    targets[:, 0, 0] = 0.0
    targets[:, 0, 1:5] = torch.tensor([320.0, 320.0, 160.0, 240.0])
    kp = torch.zeros(k, 3)
    kp[:, 0] = torch.linspace(280, 360, k)
    kp[:, 1] = 320.0
    kp[:, 2] = 2.0
    targets[:, 0, 5:] = kp.reshape(-1)
    return targets


@pytest.mark.parametrize("size", SIZES)
def test_pose_model_forward_shapes(size):
    model = LibreYOLO9Model(config=size, nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 640, 640))
    assert out["predictions"].shape == (1, 4 + 1, 8400)
    assert out["keypoints"].shape == (1, 8400, 17, 3)
    # Fresh head: offsets are zero, so every keypoint sits on its anchor
    # centre and the visibility prior is 0.5.
    assert torch.isfinite(out["keypoints"]).all()
    assert torch.allclose(
        out["keypoints"][0, :, :, 2], torch.full((8400, 17), 0.5), atol=1e-6
    )


def test_detect_model_has_no_kpt_towers():
    model = LibreYOLO9Model(config="t", nb_classes=80)
    assert model.head.kpt_convs is None
    assert model.head.num_keypoints == 0
    assert not any("kpt_convs" in k for k in model.state_dict())
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 640, 640))
    assert "keypoints" not in out


def test_pose_head_state_dict_keys():
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17, keypoint_dim=3)
    keys = set(model.state_dict())
    assert any(k.startswith("head.kpt_convs.0.2.") for k in keys)
    # Box and class towers keep the detect layout.
    assert any(k.startswith("head.anchor_convs.0.2.") for k in keys)
    assert any(k.startswith("head.class_convs.0.2.") for k in keys)


def test_pose_loss_assigns_positives_on_pixel_slab():
    """Regression: the pose collate delivers pixel-space targets; rescaling
    them again blew the boxes up and left the matcher with zero positives, so
    only the background class learned."""
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.train()
    targets = _make_targets(batch=2, max_labels=5, k=17)
    losses = model(torch.zeros(2, 3, 640, 640), targets=targets)
    assert losses["num_fg"] > 0
    # Box and keypoint losses get gradients (non-zero on matched anchors).
    assert float(losses["box_loss"]) > 0.0
    assert float(losses["pose_reg_loss"]) > 0.0


def test_pose_loss_terms_and_backward():
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.train()
    targets = _make_targets(batch=2, max_labels=5, k=17)
    losses = model(torch.zeros(2, 3, 640, 640), targets=targets)
    for key in (
        "total_loss",
        "box_loss",
        "dfl_loss",
        "cls_loss",
        "pose_reg_loss",
        "pose_vis_loss",
        "box",
        "dfl",
        "cls",
        "pose_reg",
        "pose_vis",
        "num_fg",
    ):
        assert key in losses, key
    assert losses["num_fg"] > 0
    # The visibility prior starts at 0.5: the BCE against all-visible targets
    # is ln(2) before weighting.
    assert torch.allclose(losses["pose_vis"], torch.tensor(0.6931), atol=1e-3)
    losses["total_loss"].backward()


def test_pose_loss_matches_detect_terms():
    """The detect components of the pose loss equal the detect loss on the
    same boxes (the pose terms are strictly additive)."""
    from libreyolo.models.yolo9.nn import YOLO9Head

    torch.manual_seed(0)
    head = YOLO9Head((64, 96, 128), 1, reg_max=16, num_keypoints=17, keypoint_dim=3)
    detect_head = YOLO9Head((64, 96, 128), 1, reg_max=16)
    # Same weights for the shared towers.
    detect_head.load_state_dict(
        {
            k: v
            for k, v in head.state_dict().items()
            if not k.startswith("kpt_convs")
        },
        strict=True,
    )
    device = torch.device("cpu")
    pose_loss = head._get_loss_fn(device)
    detect_loss = detect_head._get_loss_fn(device)
    assert isinstance(pose_loss, YOLO9PoseLoss)
    assert isinstance(detect_loss, YOLO9Loss)

    feats = [torch.randn(1, c, 640 // s, 640 // s) for c, s in zip((64, 96, 128), (8, 16, 32))]
    raw = head.branch_outputs(feats)
    img_size = [640, 640]
    pose_loss.update_anchors(img_size)
    detect_loss.update_anchors(img_size)

    # A detection-style target [cls, x1, y1, x2, y2] normalized, packed into
    # the pixel-space pose slab layout the pose loss unpacks (cxcywh px).
    targets = torch.zeros(1, 5, 5 + 3 * 17)
    targets[0, 0, 0] = 0
    targets[0, 0, 1:5] = torch.tensor([320.0, 320.0, 160.0, 240.0])
    detect_targets = torch.zeros(1, 5, 5)
    detect_targets[0, 0, 0] = 0
    detect_targets[0, 0, 1:5] = torch.tensor([0.375, 0.3125, 0.625, 0.6875])
    # The detection slab marks padding rows with cls = -1; unmarked zero rows
    # would enter the matcher as degenerate targets.
    detect_targets[0, 1:, 0] = -1

    kpt_maps = head.branch_kpt_outputs(feats)
    pose_out = pose_loss(raw, kpt_maps, targets)
    detect_out = detect_loss(detect_head.branch_outputs(feats), detect_targets)
    assert torch.allclose(
        pose_out["box"], detect_out["box"], atol=1e-5
    ), (pose_out["box"], detect_out["box"])
    assert torch.allclose(pose_out["dfl"], detect_out["dfl"], atol=1e-5)
    assert torch.allclose(pose_out["cls"], detect_out["cls"], atol=1e-5)


def test_set_num_keypoints_rebuilds_towers():
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.eval()
    # Freeze a class-tower weight to check it survives the rebuild.
    weight_before = model.head.class_convs[0][2].weight.detach().clone()
    model.head.set_num_keypoints(5, keypoint_dim=2)
    assert model.head.num_keypoints == 5
    assert model.head.keypoint_dim == 2
    assert model.head.kpt_channels_per_kpt == 2
    final_conv = model.head.kpt_convs[0][2]
    assert final_conv.out_channels == 10
    assert torch.equal(
        model.head.class_convs[0][2].weight.detach(), weight_before
    )
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 640, 640))
    assert out["keypoints"].shape == (1, 8400, 5, 3)
    # xy-only head: the visibility column is ones.
    assert torch.allclose(out["keypoints"][0, :, :, 2], torch.ones(8400, 5))


def test_aux_refuses_pose_head():
    model = LibreYOLO9Model(config="t", nb_classes=1, num_keypoints=17)
    with pytest.raises(ValueError, match="pose"):
        model.enable_aux()


@pytest.mark.parametrize("size", SIZES)
def test_pose_loss_runs_all_sizes(size):
    model = LibreYOLO9Model(config=size, nb_classes=1, num_keypoints=17, keypoint_dim=3)
    model.train()
    targets = _make_targets(batch=1, max_labels=4, k=17)
    losses = model(torch.zeros(1, 3, 640, 640), targets=targets)
    assert torch.isfinite(losses["total_loss"])
    assert losses["num_fg"] > 0
