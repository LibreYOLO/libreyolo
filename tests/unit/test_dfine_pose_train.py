"""Unit tests for D-FINE-seg keypoint (pose) training in LibreDFINE.

Covers the keypoint matching cost and losses (ported from D-FINE-seg), the
pose transforms and keypoint mosaic, the trainer's target building, criterion
wiring, metadata and sigmas, the ``kpt_shape`` step of ``LibreDFINE.train``,
and one tiny end-to-end run. Upstream parity on identical inputs is checked
outside the unit suite (it needs the upstream checkout).
"""

from __future__ import annotations

import dataclasses
import random

import cv2
import numpy as np
import pytest
import torch

from libreyolo.data import default_oks_sigmas
from libreyolo.data.pose_metadata import COCO17_OKS_SIGMAS
from libreyolo.models.dfine import pose_transforms as T
from libreyolo.models.dfine.loss import DFINECriterion
from libreyolo.models.dfine.matcher import (
    BOX_AREA_FACTOR,
    DEFAULT_KPT_SIGMA,
    HungarianMatcher,
    kpt_oks,
    resolve_kpt_sigmas,
)
from libreyolo.models.dfine.model import LibreDFINE
from libreyolo.models.dfine.pose_trainer import (
    KPT_LOSS_WEIGHTS,
    DFINEPoseConfig,
    DFINEPoseTrainer,
    prepare_pose_training,
)

pytestmark = pytest.mark.unit

DETECT_COSTS = {"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0}
KPT_COSTS = {"cost_kpt_l1": 5.0, "cost_kpt_oks": 2.0}


def _criterion(
    k, visibility=True, losses=("vfl", "boxes", "local", "kpts"), sigmas=True
):
    kpt_sigmas = resolve_kpt_sigmas(k) if sigmas else None
    matcher = HungarianMatcher(
        weight_dict={**DETECT_COSTS, **KPT_COSTS}, kpt_sigmas=kpt_sigmas
    )
    weights = {
        "loss_vfl": 1.0,
        "loss_bbox": 5.0,
        "loss_giou": 2.0,
        "loss_fgl": 0.15,
        "loss_ddf": 1.5,
        **KPT_LOSS_WEIGHTS,
    }
    return DFINECriterion(
        matcher=matcher,
        weight_dict=weights,
        losses=list(losses),
        num_classes=1,
        reg_max=32,
        kpt_sigmas=kpt_sigmas or resolve_kpt_sigmas(k),
        kpt_visibility=visibility,
    )


def _kpts(k, labeled, rng):
    xy = rng.uniform(0.3, 0.7, (k, 2)).astype(np.float32)
    v = np.where(np.arange(k) < labeled, 2.0, 0.0).astype(np.float32)[:, None]
    out = np.concatenate([xy, v], 1)
    out[out[:, 2] == 0, :2] = 0
    return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# OKS, sigmas, matcher
# ---------------------------------------------------------------------------


def test_kpt_oks_is_the_coco_formula_in_pixel_space():
    gt = torch.tensor([[0.5, 0.5], [0.6, 0.4], [0.0, 0.0]])
    pred = gt + torch.tensor([[0.01, -0.02], [0.03, 0.0], [0.5, 0.5]])
    visible = torch.tensor([True, True, False])
    sigmas = torch.tensor([0.05, 0.08, 0.1])
    area = torch.tensor(0.2 * 0.3 * BOX_AREA_FACTOR)
    w, h = 384.0, 320.0
    got = kpt_oks(pred, gt, visible, area, sigmas, aspect=w / h)
    # Same OKS in pixels: d2 / (2 s)^2 / (area_px * 2), area in px^2.
    d2 = ((pred - gt) * torch.tensor([w, h])).pow(2).sum(-1)
    e = d2 / ((2 * sigmas) ** 2 * (area * w * h + 1e-9) * 2)
    want = (torch.exp(-e) * visible).sum() / visible.sum()
    assert torch.allclose(got, want, atol=1e-6)
    assert kpt_oks(gt, gt, visible, area, sigmas).item() == pytest.approx(1.0)
    assert kpt_oks(gt, gt, torch.zeros(3, dtype=torch.bool), area, sigmas).item() == 0.0


def test_resolve_kpt_sigmas_follows_upstream():
    assert resolve_kpt_sigmas(17) == list(COCO17_OKS_SIGMAS)
    assert resolve_kpt_sigmas(5) == [DEFAULT_KPT_SIGMA] * 5
    assert resolve_kpt_sigmas(2, [0.1, 0.2]) == [0.1, 0.2]
    with pytest.raises(ValueError):
        resolve_kpt_sigmas(3, [0.1])


def test_matcher_keypoint_cost_picks_the_query_with_the_right_points():
    rng = np.random.default_rng(0)
    k = 4
    gt = _kpts(k, labeled=4, rng=rng)
    box = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    targets = [
        {"labels": torch.zeros(1, dtype=torch.long), "boxes": box, "kpts": gt[None]}
    ]
    far = torch.cat([gt[:, :2] + 0.15, torch.zeros(k, 2)], -1)
    near = torch.cat([gt[:, :2], torch.zeros(k, 2)], -1)
    outputs = {
        "pred_logits": torch.zeros(1, 2, 1),
        "pred_boxes": box.repeat(1, 2, 1).view(1, 2, 4),
        "pred_kpts": torch.stack([far, near])[None],
    }
    with_kpts = HungarianMatcher(
        {**DETECT_COSTS, **KPT_COSTS}, kpt_sigmas=resolve_kpt_sigmas(k)
    )
    [(src, tgt)] = with_kpts(outputs, targets)["indices"]
    assert src.tolist() == [1] and tgt.tolist() == [0]

    # No sigmas (detect / segment): the keypoint cost is off, costs are box-only.
    box_only = HungarianMatcher({**DETECT_COSTS, **KPT_COSTS})
    no_kpt_outputs = {key: v for key, v in outputs.items() if key != "pred_kpts"}
    assert torch.equal(
        box_only.compute_cost_matrix(outputs, targets),
        with_kpts.compute_cost_matrix(no_kpt_outputs, targets),
    )


def test_matcher_keypoint_cost_skips_gts_without_labeled_points():
    k = 3
    box = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    targets = [
        {
            "labels": torch.zeros(1, dtype=torch.long),
            "boxes": box,
            "kpts": torch.zeros(1, k, 3),
        }
    ]
    outputs = {
        "pred_logits": torch.randn(1, 3, 1),
        "pred_boxes": torch.rand(1, 3, 4) * 0.5 + 0.25,
        "pred_kpts": torch.rand(1, 3, k, 4),
    }
    matcher = HungarianMatcher(
        {**DETECT_COSTS, **KPT_COSTS}, kpt_sigmas=resolve_kpt_sigmas(k)
    )
    with_kpts = matcher.compute_cost_matrix(outputs, targets)
    no_kpts = matcher.compute_cost_matrix(
        {k_: v for k_, v in outputs.items() if k_ != "pred_kpts"}, targets
    )
    assert torch.equal(with_kpts, no_kpts)


# ---------------------------------------------------------------------------
# Criterion
# ---------------------------------------------------------------------------


def _single_match(k, src_kpts, quality=None):
    box = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
    gt = torch.tensor([[0.45, 0.4, 2.0], [0.55, 0.6, 1.0], [0.0, 0.0, 0.0]])[:k]
    targets = [
        {"labels": torch.zeros(1, dtype=torch.long), "boxes": box, "kpts": gt[None]}
    ]
    outputs = {"pred_kpts": src_kpts[None, None]}
    if quality is not None:
        outputs["pred_kpt_quality"] = quality[None, None]
    indices = [(torch.tensor([0]), torch.tensor([0]))]
    return outputs, targets, indices, gt


def test_kpt_losses_values():
    k = 3
    crit = _criterion(k)
    gt_xy = torch.tensor([[0.45, 0.4], [0.55, 0.6], [0.0, 0.0]])
    big = 20.0
    presence = torch.tensor([big, big, -big])
    visible = torch.tensor([big, -big, 0.0])
    exact = torch.cat([gt_xy, presence[:, None], visible[:, None]], -1)
    outputs, targets, indices, _ = _single_match(k, exact)
    losses = crit.loss_kpts(outputs, targets, indices, num_boxes=1.0)
    assert losses["loss_kpt_l1"].item() == pytest.approx(0.0, abs=1e-6)
    assert losses["loss_kpt_oks"].item() == pytest.approx(0.0, abs=1e-6)
    assert losses["loss_kpt_presence"].item() == pytest.approx(0.0, abs=1e-6)
    assert losses["loss_kpt_visible"].item() == pytest.approx(0.0, abs=1e-6)

    # Offset (0.01, 0.02) on a 0.2 x 0.4 box: 0.05 + 0.05 per labeled point.
    shifted = exact.clone()
    shifted[:, :2] += torch.tensor([0.01, 0.02])
    outputs, targets, indices, _ = _single_match(k, shifted)
    losses = crit.loss_kpts(outputs, targets, indices, num_boxes=1.0)
    assert losses["loss_kpt_l1"].item() == pytest.approx(0.1, rel=1e-5)
    assert 0 < losses["loss_kpt_oks"].item() < 1

    # xy-only labels carry no visibility, so there is no visible loss.
    no_vis = _criterion(k, visibility=False).loss_kpts(
        outputs, targets, indices, num_boxes=1.0
    )
    assert "loss_kpt_visible" not in no_vis


def test_kpt_quality_loss_trains_refined_queries_towards_oks():
    k = 3
    crit = _criterion(k)
    src = torch.tensor(
        [[0.46, 0.41, 5.0, 5.0], [0.56, 0.62, 5.0, -5.0], [0.0, 0.0, -5.0, 0.0]]
    )
    oks = kpt_oks(
        src[:2, :2],
        torch.tensor([[0.45, 0.4], [0.55, 0.6]]),
        torch.ones(2, dtype=torch.bool),
        torch.tensor(0.2 * 0.4 * BOX_AREA_FACTOR),
        torch.tensor(resolve_kpt_sigmas(k)[:2]),
    )
    logit = torch.logit(oks).item()
    refined = torch.tensor([logit, 1.0])
    outputs, targets, indices, _ = _single_match(k, src, quality=refined)
    at_target = crit.loss_kpts(outputs, targets, indices, 1.0)["loss_kpt_quality"]
    outputs, targets, indices, _ = _single_match(
        k, src, quality=torch.tensor([logit + 3, 1.0])
    )
    off_target = crit.loss_kpts(outputs, targets, indices, 1.0)["loss_kpt_quality"]
    assert off_target > at_target
    # Queries the keypoint decoder did not refine are not supervised.
    outputs, targets, indices, _ = _single_match(
        k, src, quality=torch.tensor([logit + 3, 0.0])
    )
    assert (
        crit.loss_kpts(outputs, targets, indices, 1.0)["loss_kpt_quality"].item() == 0.0
    )


def test_kpt_dn_indices_map_group_slots_to_gts():
    crit = _criterion(2)
    targets = [
        {"labels": torch.zeros(2, dtype=torch.long)},
        {"labels": torch.zeros(0, dtype=torch.long)},
    ]
    dn = [{"pred_kpts": torch.zeros(2, 2 * 2, 2, 6)}]
    (src0, tgt0), (src1, tgt1) = crit._kpt_dn_indices(dn, targets)
    assert src0.tolist() == [0, 1, 2, 3] and tgt0.tolist() == [0, 1, 0, 1]
    assert src1.numel() == 0 and tgt1.numel() == 0


def test_pose_net_criterion_emits_all_keypoint_terms_and_keeps_detection_terms():
    from libreyolo.models.dfine.nn import LibreDFINEModel

    torch.manual_seed(0)
    k = 5
    # D-FINE n has strides 16 and 32 only: 300 queries need at least 256 px.
    net = LibreDFINEModel(
        "n", nb_classes=1, eval_spatial_size=(256, 256), num_kpts=k
    ).train()
    rng = np.random.default_rng(1)
    targets = [
        {
            "labels": torch.zeros(2, dtype=torch.long),
            "boxes": torch.tensor([[0.4, 0.5, 0.3, 0.5], [0.7, 0.4, 0.2, 0.3]]),
            "kpts": torch.stack([_kpts(k, 3, rng), _kpts(k, 0, rng)]),
        },
        {
            "labels": torch.zeros(0, dtype=torch.long),
            "boxes": torch.zeros(0, 4),
            "kpts": torch.zeros(0, k, 3),
        },
    ]
    outputs = net(torch.rand(2, 3, 256, 256), targets=targets)
    losses = _criterion(k)(outputs, targets)
    for suffix in ("", "_aux_0", "_dn_0", "_kpt_0", "_kpt_1", "_kpt_dn_0", "_kpt_dn_1"):
        assert f"loss_kpt_l1{suffix}" in losses, suffix
    # Pre-decoder and encoder outputs carry no keypoints; quality is the
    # keypoint decoder's, so only on the main output.
    kpt_keys = [key for key in losses if key.startswith("loss_kpt_")]
    assert not any(key.endswith("_pre") or "_enc_" in key for key in kpt_keys)
    assert [key for key in losses if key.startswith("loss_kpt_quality")] == [
        "loss_kpt_quality"
    ]
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    assert net.decoder.kpt_head[0].layers[-1].weight.grad.abs().sum() > 0

    # The detection terms do not see the keypoint outputs.
    det = _criterion(k, losses=("vfl", "boxes", "local"), sigmas=False)
    stripped = {key: v for key, v in outputs.items() if "kpt" not in key}
    for key in ("aux_outputs", "dn_outputs", "pre_outputs", "enc_aux_outputs"):
        if key in stripped:
            value = stripped[key]
            if isinstance(value, list):
                stripped[key] = [
                    {a: b for a, b in d.items() if "kpt" not in a} for d in value
                ]
            else:
                stripped[key] = {a: b for a, b in value.items() if "kpt" not in a}
    a = det(outputs, targets)
    b = det(stripped, targets)
    assert list(a) == list(b) and all(torch.equal(a[x], b[x]) for x in a)
    assert not any("kpt" in key for key in a)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


@pytest.fixture
def no_random_ops(monkeypatch):
    for name in (
        "BRIGHTNESS_CONTRAST_P",
        "GAMMA_P",
        "BLUR_P",
        "NOISE_P",
        "TO_GRAY_P",
        "ROTATION_P",
    ):
        monkeypatch.setattr(T, name, 0.0)


def test_flip_mirrors_x_and_swaps_slots(no_random_ops):
    img = np.zeros((200, 400, 3), np.uint8)
    boxes = np.array([[0.25, 0.5, 0.2, 0.4]], np.float32)
    kpts = np.array([[[0.2, 0.4, 2], [0.3, 0.45, 1], [0.0, 0.0, 0]]], np.float32)
    tf = T.DFINEPoseTrainTransform(3, flip_idx=[1, 0, 2], flip_prob=1.0)
    out, target = tf(img, boxes, np.zeros(1, np.float32), kpts, (100, 200))
    assert out.shape == (3, 100, 200) and out.dtype == np.float32
    assert target[0, 1:5].tolist() == [150.0, 50.0, 40.0, 40.0]
    assert target[0, 5:14].reshape(3, 3).tolist() == [
        [140.0, 45.0, 1.0],
        [160.0, 40.0, 2.0],
        [0.0, 0.0, 0.0],
    ]


def test_transform_is_rgb_div_255_and_keeps_unlabeled_instances(no_random_ops):
    img = np.zeros((64, 64, 3), np.uint8)
    img[..., 0] = 255  # blue in BGR
    tf = T.DFINEPoseTrainTransform(2, flip_idx=[1, 0], flip_prob=0.0)
    boxes = np.array([[0.5, 0.5, 0.5, 0.5]], np.float32)
    out, target = tf(
        img, boxes, np.zeros(1, np.float32), np.zeros((1, 2, 3), np.float32), 32
    )
    assert out[2].max() == 1.0 and out[0].max() == 0.0
    assert (target[:, 3] > 0).sum() == 1 and (target[0, 5:] == 0).all()


def test_missing_flip_idx_disables_flips_for_multi_point_skeletons():
    assert T.DFINEPoseTrainTransform(3, flip_idx=None, flip_prob=1.0).flip_prob == 0.0
    assert T.DFINEPoseTrainTransform(1, flip_idx=None, flip_prob=1.0).flip_prob == 1.0
    with pytest.raises(ValueError):
        T.DFINEPoseTrainTransform(3, flip_idx=[0, 0, 1])


def test_points_leaving_the_canvas_lose_their_label():
    kpts = np.array([[[10, 10, 2], [-1, 5, 2], [5, 70, 1], [64, 64, 2]]], np.float32)
    out = T.kpts_to_canvas(kpts, 64, 64)
    assert out[0, :, 2].tolist() == [2, 0, 0, 2]
    assert out[0, 1, :2].tolist() == [0, 0] and out[0, 2, :2].tolist() == [0, 0]


class _RawPose:
    input_dim = (96, 96)

    def __init__(self, k):
        self.k = k

    def __len__(self):
        return 4

    def __getitem__(self, index):
        img = np.full((90, 120, 3), 30 * index, np.uint8)
        boxes = np.array([[0.5, 0.5, 0.5, 0.6]], np.float32)
        kpts = np.array([[[0.4 + 0.05 * j, 0.5, 2] for j in range(self.k)]], np.float32)
        return img, (boxes, np.zeros(1, np.float32), kpts), (90, 120), index


def test_mosaic_dataset_outputs_canvas_samples_and_closes(no_random_ops):
    random.seed(0)
    k = 3
    tf = T.DFINEPoseTrainTransform(k, flip_idx=[2, 1, 0], flip_prob=0.0)
    ds = T.DFINEPoseMosaicDataset(_RawPose(k), tf, mosaic_prob=1.0)
    for i in range(4):
        img, target, info, index = ds[i]
        assert img.shape == (3, 96, 96) and info == (96, 96) and index == i
        rows = target[target[:, 3] > 0]
        pts = rows[:, 5:].reshape(-1, k, 3)
        labeled = pts[..., 2] > 0
        assert ((pts[..., :2] >= 0) & (pts[..., :2] <= 96)).all()
        assert (pts[~labeled][:, :2] == 0).all()
    ds.close_mosaic()
    assert ds.mosaic_prob == 0.0
    img, target, info, _ = ds[1]
    expected = tf(*_RawPose(k)[1][:1], *_RawPose(k)[1][1], (96, 96))
    assert info == (90, 120)
    assert np.array_equal(img, expected[0]) and np.array_equal(target, expected[1])


def test_mosaic_view_is_the_canvas_center_and_drops_hidden_boxes():
    k = 1
    tf = T.DFINEPoseTrainTransform(k, flip_idx=[0], flip_prob=0.0)
    ds = T.DFINEPoseMosaicDataset(
        _RawPose(k), tf, mosaic_scale=(1.0, 1.0), translate=0.0, degrees=0.0
    )
    th, tw = T._as_hw(ds.input_dim)
    canvas = np.random.default_rng(0).integers(0, 255, (2 * th, 2 * tw, 3), np.uint8)
    # xyxy on the 2x canvas: one box inside the central window, one with a
    # 2x2 px corner left in it.
    boxes = np.array([[60, 60, 100, 100], [0, 0, tw // 2 + 2, th // 2 + 2]], np.float32)
    kpts = np.array([[[80, 70, 2]], [[10, 10, 2]]], np.float32)
    img, cls, bboxes, pts = ds._mosaic_view(
        canvas, np.zeros(2, np.float32), boxes, kpts
    )

    x0, y0 = tw // 2, th // 2
    assert np.array_equal(img, canvas[y0 : y0 + th, x0 : x0 + tw])
    assert len(cls) == 1
    assert bboxes.tolist() == [[80.0 - x0, 80.0 - y0, 40.0, 40.0]]
    assert pts.tolist() == [[[80.0 - x0, 70.0 - y0, 2.0]]]


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def _pose_trainer(k=5, imgsz=256, **kwargs):
    wrapper = LibreDFINE(None, size="n", device="cpu", task="pose")
    if k != wrapper.num_keypoints:
        wrapper._rebuild_for_num_keypoints(k)
    trainer = DFINEPoseTrainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size="n",
        num_classes=1,
        data=None,
        epochs=1,
        batch=2,
        imgsz=imgsz,
        device="cpu",
        amp=False,
        ema=False,
        no_aug_epochs=0,
        warmup_epochs=0,
        eval_interval=-1,
        num_keypoints=k,
        **kwargs,
    )
    return wrapper, trainer


def test_pose_config_defaults_are_upstream_kpts_recipe():
    cfg = DFINEPoseConfig()
    assert (cfg.flip_prob, cfg.mosaic_prob, cfg.mosaic_scale) == (0.3, 0.5, (0.5, 1.5))
    # Upstream's 2 degree mosaic shear is not reproduced: shear stays unused.
    assert (cfg.translate, cfg.shear, cfg.degrees, cfg.multi_scale) == (
        0.2,
        0.0,
        0.0,
        False,
    )
    assert (cfg.num_classes, cfg.num_keypoints, cfg.keypoint_dim) == (1, 17, 3)


def test_pose_config_reaches_the_cli_defaults_and_resume():
    from libreyolo.cli.config import apply_family_defaults, get_train_config_class
    from libreyolo.training.config import DEIMConfig, DFINEConfig, TrainConfig

    assert get_train_config_class("dfine", "pose") is DFINEPoseConfig
    assert get_train_config_class("dfine", "detect") is DFINEConfig
    assert get_train_config_class("dfine") is DFINEConfig
    # Subclass families keep their own config for every task.
    assert get_train_config_class("deim", "pose") is DEIMConfig

    # The CLI's own defaults are the base TrainConfig values.
    knobs = {"mosaic": "mosaic_prob", "translate": "translate", "shear": "shear"}
    knobs.update(flip_prob="flip_prob", degrees="degrees")
    typer_defaults = {cli: getattr(TrainConfig(), f) for cli, f in knobs.items()}
    pose = apply_family_defaults(dict(typer_defaults), "dfine", "train", task="pose")
    detect = apply_family_defaults(dict(typer_defaults), "dfine", "train")
    for cli, field in knobs.items():
        assert pose[cli] == getattr(DFINEPoseConfig(), field), cli
        assert detect[cli] == getattr(DFINEConfig(), field), cli
    assert (pose["mosaic"], detect["mosaic"]) == (0.5, 0.0)
    explicit = apply_family_defaults(
        dict(typer_defaults), "dfine", "train", task="pose", user_provided={"mosaic"}
    )
    assert explicit["mosaic"] == 1.0

    # Resume filters the saved arguments by the instance's TRAIN_CONFIG, so a
    # pose model must keep the keypoint fields.
    assert LibreDFINE(None, size="n", task="pose").TRAIN_CONFIG is DFINEPoseConfig
    assert {"oks_sigmas", "flip_idx"} <= {
        f.name for f in dataclasses.fields(DFINEPoseConfig)
    }
    assert LibreDFINE(None, size="n").TRAIN_CONFIG is DFINEConfig


def test_trainer_targets_forward_and_backward():
    k = 5
    wrapper, trainer = _pose_trainer(k)
    wrapper.model.train()
    trainer.on_setup()
    imgs = torch.rand(2, 3, 256, 256)
    targets = torch.zeros(2, 120, 5 + 3 * k)
    targets[0, 0, :5] = torch.tensor(
        [3.0, 80.0, 60.0, 40.0, 80.0]
    )  # class id ignored (nc=1)
    targets[0, 0, 5:] = torch.tensor(
        [[70.0, 40.0, 2], [90.0, 50.0, 1], [80, 80, 2], [0, 0, 0], [75, 90, 2]]
    ).flatten()
    targets[0, 1, :5] = torch.tensor(
        [0.0, 120.0, 100.0, 30.0, 40.0]
    )  # no labeled points
    dicts = trainer._build_pose_targets(targets, imgs)
    assert [len(d["labels"]) for d in dicts] == [2, 0]
    assert dicts[0]["labels"].tolist() == [0, 0]
    assert dicts[0]["boxes"][0].tolist() == pytest.approx(
        [80 / 256, 60 / 256, 40 / 256, 80 / 256]
    )
    assert dicts[0]["kpts"][0, 1].tolist() == pytest.approx([90 / 256, 50 / 256, 1.0])
    assert dicts[0]["kpts"][0, 3].tolist() == [0.0, 0.0, 0.0]
    assert dicts[1]["kpts"].shape == (0, k, 3)

    out = trainer.on_forward(imgs, targets)
    assert torch.isfinite(out["total_loss"])
    assert {
        "loss_kpt_l1",
        "loss_kpt_oks",
        "loss_kpt_presence",
        "loss_kpt_visible",
    } <= set(out)
    assert any(key.startswith("loss_kpt_l1_kpt_dn_") for key in out)
    components = trainer.get_loss_components(out)
    assert {"kpt_l1", "kpt_oks", "kpt_presence", "kpt_quality", "kpt_visible"} <= set(
        components
    )
    assert "mask_bce" not in components
    out["total_loss"].backward()
    assert wrapper.model.decoder.kpt_head[0].layers[-1].weight.grad.abs().sum() > 0


def test_trainer_sigmas_and_checkpoint_metadata():
    _, trainer = _pose_trainer(5, keypoint_dim=2)
    trainer.on_setup()
    assert trainer.criterion.kpt_sigmas == [DEFAULT_KPT_SIGMA] * 5
    assert trainer.criterion.kpt_visibility is False
    assert trainer.criterion.matcher.kpt_sigmas == [DEFAULT_KPT_SIGMA] * 5
    meta = trainer._checkpoint_extra_metadata()
    assert meta["num_keypoints"] == 5 and meta["keypoint_dim"] == 2
    assert meta["oks_sigmas"] == default_oks_sigmas(5)

    sigmas = [0.1, 0.2, 0.3, 0.4, 0.5]
    _, trainer = _pose_trainer(5, oks_sigmas=sigmas)
    trainer.on_setup()
    assert trainer.criterion.kpt_sigmas == sigmas
    assert trainer._checkpoint_extra_metadata()["oks_sigmas"] == sigmas
    assert trainer.best_metric_key == "metrics/keypoints_mAP50-95"


def test_trainer_rejects_lora_and_mismatched_heads():
    _, trainer = _pose_trainer(5, lora=True)
    with pytest.raises(ValueError, match="lora"):
        trainer.on_setup()
    wrapper = LibreDFINE(None, size="n", device="cpu", task="pose")
    trainer = DFINEPoseTrainer(
        model=wrapper.model,
        wrapper_model=wrapper,
        size="n",
        num_classes=1,
        data=None,
        epochs=1,
        batch=2,
        imgsz=256,
        device="cpu",
        amp=False,
        ema=False,
        num_keypoints=5,
    )
    with pytest.raises(ValueError, match="keypoint head has 17"):
        trainer.on_setup()


def test_prepare_pose_training_sizes_the_head_from_kpt_shape():
    wrapper = LibreDFINE(None, size="n", device="cpu", task="pose")
    data_cfg = {
        "kpt_shape": [5, 2],
        "flip_idx": [4, 3, 2, 1, 0],
        "oks_sigmas": [0.1] * 5,
    }
    kwargs = prepare_pose_training(wrapper, data_cfg, {"mosaic_prob": 0.0})
    assert wrapper.num_keypoints == 5
    assert wrapper.model.decoder.kpt_head[0].layers[-1].out_features == 5 * 4
    assert kwargs == {
        "mosaic_prob": 0.0,
        "num_keypoints": 5,
        "keypoint_dim": 2,
        "flip_idx": [4, 3, 2, 1, 0],
        "oks_sigmas": [0.1] * 5,
    }
    explicit = prepare_pose_training(wrapper, data_cfg, {"flip_idx": [0, 1, 2, 3, 4]})
    assert explicit["flip_idx"] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="contradicts"):
        prepare_pose_training(wrapper, data_cfg, {"num_keypoints": 17})
    for bad in ({}, {"kpt_shape": [5, 4]}, {"kpt_shape": [0, 3]}, {"kpt_shape": [5]}):
        with pytest.raises(ValueError, match="kpt_shape"):
            prepare_pose_training(wrapper, bad, {})
    with pytest.raises(ValueError, match="oks_sigmas"):
        prepare_pose_training(wrapper, {"kpt_shape": [5, 3], "oks_sigmas": [0.1]}, {})


def test_keypoint_rebuild_keeps_a_grayscale_input():
    from libreyolo.utils.input_channels import (
        configure_channels,
        find_input_convs,
        model_channels,
    )

    wrapper = LibreDFINE(None, size="n", device="cpu", task="pose")
    ((name, _),) = find_input_convs(wrapper)
    configure_channels(wrapper, 1, pretrained=False)
    gray = wrapper.model.get_submodule(name)
    before = gray.weight.detach().clone()

    # The keypoint count change rebuilds the network from scratch.
    prepare_pose_training(wrapper, {"kpt_shape": [5, 2]}, {})
    assert wrapper.num_keypoints == 5
    assert model_channels(wrapper) == 1
    rebuilt = wrapper.model.get_submodule(name)
    assert type(rebuilt) is type(gray)
    assert torch.equal(rebuilt.weight, before)


def test_model_save_keeps_the_keypoint_layout(tmp_path):
    from libreyolo import LibreYOLO

    sigmas = [0.1, 0.2, 0.3, 0.4, 0.5]
    wrapper = LibreDFINE(None, size="n", device="cpu", task="pose")
    prepare_pose_training(wrapper, {"kpt_shape": [5, 2]}, {})
    wrapper.keypoint_dim = 2
    wrapper.oks_sigmas = sigmas
    path = wrapper.save(str(tmp_path / "pose.pt"))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert (ckpt["num_keypoints"], ckpt["keypoint_dim"]) == (5, 2)
    assert ckpt["oks_sigmas"] == pytest.approx(sigmas)

    reloaded = LibreYOLO(path, device="cpu")
    assert (reloaded.num_keypoints, reloaded.keypoint_dim) == (5, 2)
    assert reloaded.oks_sigmas == pytest.approx(sigmas)

    detect = LibreDFINE(None, size="n", device="cpu")
    detect_ckpt = torch.load(
        detect.save(str(tmp_path / "detect.pt")), map_location="cpu", weights_only=False
    )
    assert not {"num_keypoints", "keypoint_dim", "oks_sigmas"} & set(detect_ckpt)


def _write_pose_dataset(root, k, dim, n=2):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            img = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), img)
            pts = []
            for j in range(k):
                pts += [0.4 + 0.05 * j, 0.5] + ([2] if dim == 3 else [])
            row = [0, 0.5, 0.5, 0.4, 0.6, *pts]
            (root / "labels" / split / f"{i}.txt").write_text(
                " ".join(map(str, row)) + "\n"
            )
    flip = list(range(k))[::-1]
    yaml = root / "data.yaml"
    yaml.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
        f"kpt_shape: [{k}, {dim}]\nflip_idx: {flip}\n"
    )
    return str(yaml)


def test_classes_filter_is_rejected(tmp_path):
    data = _write_pose_dataset(tmp_path, 3, 3)
    _, trainer = _pose_trainer(3, classes=[0])
    trainer.config.data = data
    with pytest.raises(ValueError, match="classes"):
        trainer._setup_data()


def test_tiny_pose_training_run_reloads_and_predicts(tmp_path):
    from libreyolo import LibreYOLO

    data = _write_pose_dataset(tmp_path / "data", k=3, dim=2)
    model = LibreDFINE(None, size="n", device="cpu", task="pose")
    results = model.train(
        data=data,
        epochs=1,
        imgsz=256,
        batch=2,
        workers=0,
        device="cpu",
        project=str(tmp_path / "runs"),
        name="pose",
        mosaic_prob=1.0,
    )
    assert model.num_keypoints == 3
    best = results["best_checkpoint"]
    assert best is not None
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    assert ckpt["task"] == "pose"
    assert (ckpt["num_keypoints"], ckpt["keypoint_dim"]) == (3, 2)
    assert ckpt["oks_sigmas"] == pytest.approx(default_oks_sigmas(3))
    assert any("keypoints_mAP50-95" in key for key in results["val_metrics"][-1])
    # The wrapper reloads best.pt, layout included, so model.save() keeps it.
    assert model.keypoint_dim == 2
    assert model.oks_sigmas == pytest.approx(default_oks_sigmas(3))
    reloaded = LibreYOLO(best, device="cpu")
    assert reloaded.task == "pose" and reloaded.num_keypoints == 3
    assert reloaded.keypoint_dim == 2
    result = reloaded(
        str(tmp_path / "data" / "images" / "val" / "0.jpg"), conf=0.0, imgsz=256
    )
    assert result.keypoints is not None and result.keypoints.data.shape[1:] == (3, 3)
