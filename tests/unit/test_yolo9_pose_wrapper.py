"""YOLO9 pose wrapper wiring: task discrimination, layout rebuild, registry."""

from __future__ import annotations

import pytest
import torch

from libreyolo.models.yolo9.model import LibreYOLO9
from libreyolo.models.yolo9.nn import LibreYOLO9Model

pytestmark = pytest.mark.unit


def _state_dict(num_keypoints: int | None, keypoint_dim: int = 3) -> dict:
    """A minimal state-dict stand-in with (or without) the pose marker."""
    model = LibreYOLO9Model(
        config="t",
        nb_classes=1,
        num_keypoints=num_keypoints or 0,
        keypoint_dim=keypoint_dim,
    )
    return model.state_dict()


def test_supported_tasks():
    assert LibreYOLO9.SUPPORTED_TASKS == ("detect", "pose")
    assert LibreYOLO9.TASK_INPUT_SIZES["pose"] == LibreYOLO9.INPUT_SIZES


def test_detect_checkpoint_task_discrimination():
    detect_sd = _state_dict(None)
    pose_sd = _state_dict(17)
    assert LibreYOLO9.detect_checkpoint_task(detect_sd) is None
    assert LibreYOLO9.detect_checkpoint_task(pose_sd) == "pose"
    assert not LibreYOLO9.is_pose_state_dict(detect_sd)
    assert LibreYOLO9.is_pose_state_dict(pose_sd)


def test_detect_nb_classes_on_pose_state_dict():
    pose_sd = _state_dict(17)
    # The class tower is unchanged by the pose branch: nc is read from it.
    assert LibreYOLO9.detect_nb_classes(pose_sd) == 1
    # Size detection still works on pose checkpoints (shared backbone).
    assert LibreYOLO9.detect_size(pose_sd) == "t"


@pytest.mark.parametrize(
    ("k", "dim", "expected"),
    [(17, 3, (17, 3)), (17, 2, (17, 2)), (5, 2, (5, 2))],
)
def test_detect_pose_layout(k, dim, expected):
    sd = _state_dict(k, keypoint_dim=dim)
    assert LibreYOLO9.detect_pose_layout(sd) == expected
    assert LibreYOLO9.detect_num_keypoints(sd) == expected[0]


def test_detect_pose_layout_rejects_detect_dict():
    assert LibreYOLO9.detect_pose_layout(_state_dict(None)) is None
    assert LibreYOLO9.detect_num_keypoints(_state_dict(None)) is None


def test_fresh_pose_wrapper_builds_pose_head():
    wrapper = LibreYOLO9(None, size="t", task="pose", nb_classes=1)
    assert wrapper.task == "pose"
    assert wrapper.model.head.num_keypoints == 17
    assert wrapper.model.head.keypoint_dim == 3
    assert wrapper.num_keypoints == 17


def test_fresh_detect_wrapper_has_no_pose_head():
    wrapper = LibreYOLO9(None, size="t", nb_classes=80)
    assert wrapper.task == "detect"
    assert wrapper.model.head.num_keypoints == 0
    assert wrapper.model.head.kpt_convs is None


def test_rebuild_for_new_keypoints_keeps_shared_towers():
    wrapper = LibreYOLO9(None, size="t", task="pose", nb_classes=1)
    box_weight = wrapper.model.head.anchor_convs[0][0].conv.weight.detach().clone()
    class_weight = wrapper.model.head.class_convs[0][2].weight.detach().clone()
    wrapper._rebuild_for_new_keypoints(5, 2)
    assert wrapper.model.head.num_keypoints == 5
    assert wrapper.model.head.keypoint_dim == 2
    assert wrapper.num_keypoints == 5
    assert torch.equal(
        wrapper.model.head.anchor_convs[0][0].conv.weight.detach(), box_weight
    )
    assert torch.equal(
        wrapper.model.head.class_convs[0][2].weight.detach(), class_weight
    )


def test_match_pose_head_from_state_dict():
    wrapper = LibreYOLO9(None, size="t", task="pose", nb_classes=1, num_keypoints=5)
    pose_sd = _state_dict(17)
    wrapper._prepare_model_for_state_dict(pose_sd)
    assert wrapper.model.head.num_keypoints == 17
    assert wrapper.model.head.keypoint_dim == 3
    assert wrapper.num_keypoints == 17


def test_match_pose_head_ignores_detect_state_dict():
    wrapper = LibreYOLO9(None, size="t", task="pose", nb_classes=1)
    detect_sd = _state_dict(None)
    wrapper._prepare_model_for_state_dict(detect_sd)
    # Transfer init: the pose towers stay as built.
    assert wrapper.model.head.num_keypoints == 17


def test_pose_and_detect_state_dicts_are_disjoint_markers():
    pose_sd = _state_dict(17)
    detect_sd = _state_dict(None)
    pose_keys = {k for k in pose_sd if k.startswith("head.kpt_convs")}
    assert pose_keys
    assert not any(k.startswith("head.kpt_convs") for k in detect_sd)
