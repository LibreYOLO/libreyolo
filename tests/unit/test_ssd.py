"""SSD family shell, naming, and capability tests."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_family_metadata_and_filename_detection():
    from libreyolo import LibreSSD

    assert LibreSSD.FAMILY == "ssd"
    assert LibreSSD.FILENAME_PREFIX == "LibreSSD"
    assert LibreSSD.INPUT_SIZES == {"300": 300}
    assert LibreSSD.SUPPORTED_TASKS == ("detect",)
    assert LibreSSD.DEFAULT_TASK == "detect"
    assert LibreSSD.TRAIN_CONFIG is None
    assert LibreSSD.detect_size_from_filename("LibreSSD300.pt") == "300"
    assert LibreSSD.detect_size_from_filename("LibreSSD30.pt") is None


def test_family_constructs_and_training_is_explicitly_unavailable():
    from libreyolo import LibreSSD

    model = LibreSSD(None, size="300", device="cpu")
    assert model.family == "ssd"
    assert model.model.num_classes == 91
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="coco128.yaml")


def test_raw_head_forward_shapes():
    import torch

    from libreyolo.models.ssd.nn import LibreSSDModel

    model = LibreSSDModel(num_classes=91).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 300, 300))

    assert output["bbox_regression"].shape == (1, 8732, 4)
    assert output["cls_logits"].shape == (1, 8732, 91)


def test_state_dict_layout_matches_reference_architecture():
    from torchvision.models.detection import ssd300_vgg16

    from libreyolo.models.ssd.nn import LibreSSDModel

    reference = ssd300_vgg16(weights=None, weights_backbone=None)
    ours = LibreSSDModel(num_classes=91)
    reference_shapes = {
        key: tuple(value.shape) for key, value in reference.state_dict().items()
    }
    our_shapes = {key: tuple(value.shape) for key, value in ours.state_dict().items()}
    assert our_shapes == reference_shapes


def test_preprocess_matches_reference_fixed_resize_exactly():
    import numpy as np
    import torch
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    from libreyolo.models.ssd.utils import preprocess_numpy

    image = np.arange(73 * 119 * 3, dtype=np.uint8).reshape(73, 119, 3)
    source = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    transform = GeneralizedRCNNTransform(
        300,
        300,
        [0.48235, 0.45882, 0.40784],
        [1.0 / 255.0] * 3,
        size_divisible=1,
        fixed_size=(300, 300),
    )
    reference = transform([source])[0].tensors[0]
    actual, ratio = preprocess_numpy(image)

    assert ratio == 1.0
    assert torch.equal(torch.from_numpy(actual), reference)


def test_validation_preprocessor_matches_native_input_and_geometry():
    import numpy as np

    from libreyolo.models.ssd.utils import preprocess_numpy
    from libreyolo.validation.preprocessors import SSDValPreprocessor

    bgr = np.arange(73 * 119 * 3, dtype=np.uint8).reshape(73, 119, 3)
    targets = np.array([[10.0, 11.0, 60.0, 50.0, 4.0]], dtype=np.float32)
    preprocessor = SSDValPreprocessor(img_size=(300, 300), max_labels=4)

    image, padded_targets = preprocessor(bgr, targets, (300, 300))
    reference, _ = preprocess_numpy(bgr[:, :, ::-1].copy(), 300)

    assert np.array_equal(image, reference)
    assert preprocessor.custom_normalization is True
    assert preprocessor.uses_letterbox is False
    assert preprocessor.wants_unresized_image is True
    assert np.allclose(
        padded_targets[0],
        [10.0 * 300 / 119, 11.0 * 300 / 73, 60.0 * 300 / 119, 50.0 * 300 / 73, 4.0],
    )
    assert not padded_targets[1:].any()


# --- Consolidated from test_ssd_can_load.py ---

import pytest
import torch



def _ssd_state(num_classes: int = 91) -> dict[str, torch.Tensor]:
    return {
        "backbone.extra.4.2.weight": torch.zeros(256, 128, 3, 3),
        "head.classification_head.module_list.0.weight": torch.zeros(
            4 * num_classes, 512, 3, 3
        ),
        "head.regression_head.module_list.5.weight": torch.zeros(16, 256, 3, 3),
    }


def test_ssd_recognizes_its_structural_signature():
    from libreyolo import LibreSSD

    state = _ssd_state()
    assert LibreSSD.can_load(state) is True
    assert LibreSSD.detect_size(state) == "300"
    assert LibreSSD.detect_nb_classes(state) == 80


@pytest.mark.parametrize(
    "state",
    [
        {"head.stems.0.conv.weight": torch.zeros(1)},
        {"head.cls_convs.0.0.conv.weight": torch.zeros(1)},
        {"head.cls_conv_dw.0.weight": torch.zeros(1)},
        {"head.heads.0.weight": torch.zeros(1)},
    ],
)
def test_ssd_rejects_other_nms_detector_layouts(state):
    from libreyolo import LibreSSD

    assert LibreSSD.can_load(state) is False


# --- Consolidated from test_ssd_postprocess.py ---

import inspect

import numpy as np
import pytest
import torch

from libreyolo.postprocess.ssd import _default_boxes, postprocess
from libreyolo.utils.coco import COCO91_TO_COCO80



def _raw_outputs() -> dict[str, torch.Tensor]:
    logits = torch.full((1, 8732, 91), -20.0)
    logits[..., 0] = 0.0
    return {
        "bbox_regression": torch.zeros(1, 8732, 4),
        "cls_logits": logits,
    }


def test_postprocess_uses_upstream_detection_defaults():
    parameters = inspect.signature(postprocess).parameters
    assert parameters["conf_thres"].default == 0.01
    assert parameters["iou_thres"].default == 0.45
    assert parameters["topk_candidates"].default == 400
    assert parameters["max_det"].default == 200


def test_default_box_inventory_and_first_pair():
    boxes = _default_boxes(device=torch.device("cpu"), dtype=torch.float32)
    assert boxes.shape == (8732, 4)
    np.testing.assert_allclose(
        boxes[0].numpy(),
        np.array([-6.5, -6.5, 14.5, 14.5], dtype=np.float32),
        atol=1e-6,
    )


def test_postprocess_maps_sparse_coco_ids_and_scales_direct_resize():
    outputs = _raw_outputs()
    outputs["cls_logits"][0, 100, 13] = 20.0
    result = postprocess(
        outputs,
        conf_thres=0.5,
        original_size=(600, 150),
        class_map=COCO91_TO_COCO80,
    )

    assert result["num_detections"] == 1
    assert result["classes"].tolist() == [11]
    expected = _default_boxes(device=torch.device("cpu"), dtype=torch.float32)[100]
    expected[[0, 2]] *= 2.0
    expected[[1, 3]] *= 0.5
    expected[0::2].clamp_(0, 600)
    expected[1::2].clamp_(0, 150)
    np.testing.assert_allclose(result["boxes"][0], expected.numpy(), atol=1e-5)


def test_postprocess_drops_unassigned_coco_head_slots():
    outputs = _raw_outputs()
    outputs["cls_logits"][0, 200, 12] = 20.0
    result = postprocess(
        outputs,
        conf_thres=0.5,
        class_map=COCO91_TO_COCO80,
    )

    assert result["num_detections"] == 0
    assert result["boxes"].shape == (0, 4)


def test_postprocess_applies_per_class_nms_and_max_det():
    outputs = _raw_outputs()
    outputs["cls_logits"][0, 0, 1] = 20.0
    outputs["cls_logits"][0, 1, 1] = 19.0
    outputs["bbox_regression"][0, 1, 0] = -0.35
    outputs["bbox_regression"][0, 1, 1] = -0.35
    result = postprocess(
        outputs,
        conf_thres=0.5,
        iou_thres=0.45,
        max_det=1,
        class_map=COCO91_TO_COCO80,
    )

    assert result["num_detections"] == 1
    assert result["scores"][0] > 0.99


def test_postprocess_preserves_upstream_detection_ceiling(monkeypatch):
    outputs = _raw_outputs()
    outputs["cls_logits"][0, :250, 1] = 20.0
    decoded = torch.zeros(8732, 4)
    index = torch.arange(250, dtype=torch.float32)
    decoded[:250, 0] = (index % 25) * 2
    decoded[:250, 1] = torch.floor(index / 25) * 2
    decoded[:250, 2] = decoded[:250, 0] + 1
    decoded[:250, 3] = decoded[:250, 1] + 1
    monkeypatch.setattr(
        "libreyolo.postprocess.ssd._decode_boxes",
        lambda regression, anchors: decoded.clone(),
    )

    result = postprocess(
        outputs,
        conf_thres=0.5,
        max_det=300,
        class_map={1: 0},
    )

    assert result["num_detections"] == 200


def test_postprocess_rejects_non_ssd_raw_shapes():
    with pytest.raises(ValueError, match="8,732 anchors"):
        postprocess(
            {
                "bbox_regression": torch.zeros(1, 10, 4),
                "cls_logits": torch.zeros(1, 10, 91),
            }
        )
