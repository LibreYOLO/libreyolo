"""Faster R-CNN family and validation-pipeline smoke tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.unit


def test_family_metadata_and_filename_detection():
    from libreyolo import LibreFasterRCNN

    assert LibreFasterRCNN.FAMILY == "faster_rcnn"
    assert LibreFasterRCNN.FILENAME_PREFIX == "LibreFasterRCNN"
    assert LibreFasterRCNN.SUPPORTED_TASKS == ("detect",)
    assert LibreFasterRCNN.DEFAULT_TASK == "detect"
    assert LibreFasterRCNN.TRAIN_CONFIG is None
    assert LibreFasterRCNN.INPUT_SIZES == {"n": 320, "s": 800, "m": 800, "l": 800}
    for size in "nsml":
        assert (
            LibreFasterRCNN.detect_size_from_filename(
                f"LibreFasterRCNN{size}.pt"
            )
            == size
        )
    assert (
        LibreFasterRCNN.detect_size_from_filename(
            "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
        )
        == "l"
    )


def test_training_is_explicitly_unavailable():
    from libreyolo import LibreFasterRCNN

    model = LibreFasterRCNN(None, size="n", device="cpu")
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="coco128.yaml")


def test_validation_preprocessor_matches_inference_pixels_and_scales_targets():
    from libreyolo.models.faster_rcnn.utils import preprocess_numpy
    from libreyolo.validation.preprocessors import FasterRCNNValPreprocessor

    rng = np.random.default_rng(0)
    image_bgr = rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)
    targets = np.array([[1, 2, 3, 6, 4]], dtype=np.float32)
    preprocessor = FasterRCNNValPreprocessor(img_size=(320, 320))
    actual, scaled_targets = preprocessor(
        image_bgr, targets, input_size=(320, 320)
    )
    expected, _ = preprocess_numpy(image_bgr[:, :, ::-1])

    np.testing.assert_allclose(actual / 255.0, expected, rtol=0, atol=0)
    np.testing.assert_allclose(
        scaled_targets[0],
        np.array([64, 320 / 7 * 2, 192, 320 / 7 * 6, 4]),
        rtol=1e-6,
    )
    assert preprocessor.normalize is True
    assert preprocessor.custom_normalization is False
    assert preprocessor.uses_letterbox is False
    assert preprocessor.wants_unresized_image is True


def test_validator_slices_native_detection_list():
    from libreyolo.models.faster_rcnn.validator import FasterRCNNValidator

    validator = FasterRCNNValidator.__new__(FasterRCNNValidator)
    predictions = [
        {"boxes": torch.ones(2, 4), "scores": torch.ones(2), "labels": torch.ones(2)}
    ]
    assert validator._slice_batch_predictions(predictions, 0) is predictions[0]


# --- Consolidated from test_faster_rcnn_can_load.py ---

import pytest
import torch



def _faster_rcnn_state() -> dict[str, torch.Tensor]:
    return {
        "backbone.body.0.0.weight": torch.zeros(1),
        "rpn.head.conv.0.0.weight": torch.zeros(1),
        "roi_heads.box_predictor.cls_score.weight": torch.zeros(91, 1),
        "roi_heads.box_predictor.bbox_pred.weight": torch.zeros(364, 1),
    }


def _resnet18_state() -> dict[str, torch.Tensor]:
    state = {
        "conv1.weight": torch.zeros(1),
        "fc.weight": torch.zeros(1000, 1),
    }
    for stage in range(1, 5):
        for block in range(2):
            state[f"layer{stage}.{block}.conv1.weight"] = torch.zeros(1)
    return state


def _rtdetr_state() -> dict[str, torch.Tensor]:
    return {
        "backbone.res_layers.0.blocks.0.conv1.weight": torch.zeros(1),
        "encoder.input_proj.0.conv.weight": torch.zeros(1),
        "decoder.input_proj.0.conv.weight": torch.zeros(1),
        "decoder.dec_score_head.0.weight": torch.zeros(80, 1),
    }


def _l2cs_state() -> dict[str, torch.Tensor]:
    return {
        "fc_yaw_gaze.weight": torch.zeros(90, 1),
        "fc_pitch_gaze.weight": torch.zeros(90, 1),
    }


@pytest.mark.parametrize(
    ("class_name", "state_factory"),
    [
        ("LibreResNet", _resnet18_state),
        ("LibreRTDETR", _rtdetr_state),
        ("LibreRTDETRv2", _rtdetr_state),
        ("LibreL2CS", _l2cs_state),
    ],
)
def test_faster_rcnn_and_sibling_reject_each_other(class_name, state_factory):
    import libreyolo
    from libreyolo import LibreFasterRCNN

    sibling = getattr(libreyolo, class_name)
    sibling_state = state_factory()
    faster_state = _faster_rcnn_state()
    assert sibling.can_load(sibling_state) is True
    assert LibreFasterRCNN.can_load(sibling_state) is False
    assert LibreFasterRCNN.can_load(faster_state) is True
    assert sibling.can_load(faster_state) is False


@pytest.mark.parametrize(
    "extra_key",
    [
        "roi_heads.mask_predictor.mask_fcn_logits.weight",
        "roi_heads.keypoint_predictor.kps_score_lowres.weight",
    ],
)
def test_faster_rcnn_rejects_mask_and_keypoint_heads(extra_key):
    from libreyolo import LibreFasterRCNN

    state = _faster_rcnn_state()
    state[extra_key] = torch.zeros(1)
    assert LibreFasterRCNN.can_load(state) is False


# --- Consolidated from test_faster_rcnn_postprocess.py ---

import numpy as np
import pytest
import torch

from libreyolo.postprocess.faster_rcnn import postprocess
from libreyolo.utils.coco import COCO91_TO_COCO80



def test_coco_sparse_labels_are_contiguous_and_do_not_consume_budget():
    outputs = [
        {
            "boxes": torch.tensor(
                [[-1.0, -2.0, 20.0, 22.0], [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
            ),
            "scores": torch.tensor([0.99, 0.90, 0.80]),
            # 12 is an unused COCO category id; 1 and 90 map to 0 and 79.
            "labels": torch.tensor([12, 1, 90]),
        }
    ]
    result = postprocess(
        outputs,
        conf_thres=0.1,
        original_size=(10, 10),
        max_det=2,
        class_map=COCO91_TO_COCO80,
    )
    assert result["num_detections"] == 2
    np.testing.assert_array_equal(result["classes"], np.array([0, 79]))
    np.testing.assert_allclose(result["scores"], np.array([0.9, 0.8]))
    np.testing.assert_allclose(
        result["boxes"], np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    )


def test_custom_head_labels_are_shifted_past_background():
    outputs = {
        "boxes": torch.tensor([[0.0, 0.0, 8.0, 9.0], [1.0, 1.0, 4.0, 4.0]]),
        "scores": torch.tensor([0.75, 0.2]),
        "labels": torch.tensor([3, 1]),
    }
    result = postprocess(outputs, conf_thres=0.5, max_det=10)
    assert result["num_detections"] == 1
    assert result["classes"].dtype == np.int64
    np.testing.assert_array_equal(result["classes"], np.array([2]))


def test_empty_output_uses_canonical_shapes_and_dtypes():
    result = postprocess(
        (
            torch.zeros((1, 0, 4)),
            torch.zeros((1, 0)),
            torch.zeros((1, 0), dtype=torch.int64),
        )
    )
    assert result["num_detections"] == 0
    assert result["boxes"].shape == (0, 4)
    assert result["scores"].shape == (0,)
    assert result["classes"].shape == (0,)
    assert result["boxes"].dtype == np.float32
    assert result["classes"].dtype == np.int64
