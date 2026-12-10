"""Mask R-CNN family and validation-pipeline smoke tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

pytestmark = pytest.mark.unit


class _TinyMaskModel(nn.Module):
    def __init__(self, size, num_classes, *, return_masks):
        super().__init__()
        self.size = size
        self.num_classes = num_classes
        self.roi_heads = nn.Identity()
        self.roi_heads.return_masks = return_masks


def _patch_tiny_model(monkeypatch):
    import libreyolo.models.mask_rcnn.model as model_module

    monkeypatch.setattr(model_module, "LibreMaskRCNNModel", _TinyMaskModel)


def test_training_is_explicitly_unavailable(monkeypatch):
    from libreyolo import LibreMaskRCNN

    _patch_tiny_model(monkeypatch)
    model = LibreMaskRCNN(None, size="r50", device="cpu")
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="coco128.yaml")


def test_task_dispatch_controls_mask_branch(monkeypatch):
    from libreyolo import LibreMaskRCNN
    from libreyolo.models.faster_rcnn.validator import FasterRCNNValidator
    from libreyolo.models.mask_rcnn.validator import MaskRCNNValidator

    _patch_tiny_model(monkeypatch)
    segment = LibreMaskRCNN(None, size="r50", task="segment", device="cpu")
    assert segment.model.roi_heads.return_masks is True
    assert segment.validator_class is MaskRCNNValidator
    del segment

    detect = LibreMaskRCNN(None, size="r50", task="detect", device="cpu")
    assert detect.model.roi_heads.return_masks is False
    assert detect.validator_class is FasterRCNNValidator
    assert detect._allow_checkpoint_task_mismatch("segment") is True
    assert detect._allow_checkpoint_task_mismatch("detect") is False


def test_validation_preprocessor_matches_inference_pixels_and_scales_targets():
    from libreyolo.models.mask_rcnn.utils import preprocess_numpy
    from libreyolo.validation.preprocessors import FasterRCNNValPreprocessor

    rng = np.random.default_rng(0)
    image_bgr = rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)
    targets = np.array([[1, 2, 3, 6, 4]], dtype=np.float32)
    preprocessor = FasterRCNNValPreprocessor(img_size=(800, 800))
    actual, scaled_targets = preprocessor(
        image_bgr,
        targets,
        input_size=(800, 800),
    )
    expected, _ = preprocess_numpy(image_bgr[:, :, ::-1])

    np.testing.assert_allclose(actual / 255.0, expected, rtol=0, atol=0)
    np.testing.assert_allclose(
        scaled_targets[0],
        np.array([160, 800 / 7 * 2, 480, 800 / 7 * 6, 4]),
        rtol=1e-6,
    )
    assert preprocessor.normalize is True
    assert preprocessor.custom_normalization is False
    assert preprocessor.uses_letterbox is False
    assert preprocessor.wants_unresized_image is True


def test_validator_slices_native_mask_detection_list():
    from libreyolo.models.mask_rcnn.validator import MaskRCNNValidator

    validator = MaskRCNNValidator.__new__(MaskRCNNValidator)
    predictions = [
        {
            "boxes": torch.ones(2, 4),
            "scores": torch.ones(2),
            "labels": torch.ones(2),
            "masks": torch.ones(2, 1, 5, 7),
        }
    ]
    assert validator._slice_batch_predictions(predictions, 0) is predictions[0]


def test_hosted_spelling_resolves_to_the_suffixless_repo():
    """The hosted repo is ``LibreYOLO/LibreMaskRCNNr50``, no ``-seg`` suffix."""
    from libreyolo import LibreMaskRCNN

    assert LibreMaskRCNN.get_download_url("LibreMaskRCNNr50.pt") == (
        "https://huggingface.co/LibreYOLO/LibreMaskRCNNr50"
        "/resolve/main/LibreMaskRCNNr50.pt"
    )


def test_torchvision_spelling_still_resolves_suffixless():
    """Upstream filenames carry no task suffix and keep the base mapping."""
    from libreyolo import LibreMaskRCNN

    assert LibreMaskRCNN.get_download_url("maskrcnn_resnet50_fpn_v2_coco.pt") == (
        "https://huggingface.co/LibreYOLO/LibreMaskRCNNr50"
        "/resolve/main/LibreMaskRCNNr50.pt"
    )


def test_seg_spelling_is_rejected_with_the_canonical_name():
    """``LibreMaskRCNNr50-seg.pt`` names a repo that does not exist.

    The filename regex accepts the ``-seg`` spelling (DEFAULT_TASK is
    segment), so left to the base implementation it builds a dead URL. The
    resolver must reject it before any URL is built and name the hosted
    spelling instead.
    """
    from libreyolo import LibreMaskRCNN

    with pytest.raises(FileNotFoundError) as excinfo:
        LibreMaskRCNN.get_download_url("LibreMaskRCNNr50-seg.pt")
    message = str(excinfo.value)
    assert "LibreMaskRCNNr50.pt" in message
    assert "huggingface" not in message.lower()


def test_download_guard_ignores_foreign_filenames():
    """``download_weights`` polls every family; never hijack another's name."""
    from libreyolo import LibreMaskRCNN

    assert LibreMaskRCNN.get_download_url("LibreYOLOXs.pt") is None
    assert LibreMaskRCNN.get_download_url("LibreRFDETRn-seg.pt") is None


def test_cli_names_agree_with_the_resolver():
    """The CLI and the resolver must reject the same spelling.

    ``mask_rcnn-r50`` and its advertised ``mask_rcnn-r50-seg`` alias both map
    to the hosted suffixless checkpoint; the raw ``LibreMaskRCNNr50-seg.pt``
    file spelling stays rejected on both surfaces (the CLI exits with
    model_not_found, the resolver raises before building a URL).
    """
    from libreyolo.cli.config import is_known_weight_filename, resolve_model_name

    assert resolve_model_name("mask_rcnn-r50") == "LibreMaskRCNNr50.pt"
    assert resolve_model_name("mask_rcnn-r50-seg") == "LibreMaskRCNNr50.pt"
    assert is_known_weight_filename("LibreMaskRCNNr50.pt") is True
    assert is_known_weight_filename("LibreMaskRCNNr50-seg.pt") is False


# --- Consolidated from test_mask_rcnn_can_load.py ---

import pytest
import torch



def _faster_rcnn_state() -> dict[str, torch.Tensor]:
    return {
        "rpn.head.conv.0.0.weight": torch.zeros(1),
        "roi_heads.box_predictor.cls_score.weight": torch.zeros(91, 1),
        "roi_heads.box_predictor.bbox_pred.weight": torch.zeros(364, 1),
    }


def _mask_rcnn_state() -> dict[str, torch.Tensor]:
    state = _faster_rcnn_state()
    state["roi_heads.mask_predictor.mask_fcn_logits.weight"] = torch.zeros(
        91, 1, 1, 1
    )
    return state


def test_family_metadata_filename_and_download_contract():
    from libreyolo import LibreMaskRCNN

    state = _mask_rcnn_state()
    assert LibreMaskRCNN.FAMILY == "mask_rcnn"
    assert LibreMaskRCNN.FILENAME_PREFIX == "LibreMaskRCNN"
    assert LibreMaskRCNN.INPUT_SIZES == {"r50": 800}
    assert LibreMaskRCNN.SUPPORTED_TASKS == ("detect", "segment")
    assert LibreMaskRCNN.DEFAULT_TASK == "segment"
    assert LibreMaskRCNN.detect_size(state) == "r50"
    assert LibreMaskRCNN.detect_checkpoint_task(state) == "segment"
    assert LibreMaskRCNN.detect_nb_classes(state) == 80
    assert (
        LibreMaskRCNN.detect_size_from_filename("LibreMaskRCNNr50.pt")
        == "r50"
    )
    assert (
        LibreMaskRCNN.detect_size_from_filename(
            "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"
        )
        == "r50"
    )
    assert LibreMaskRCNN.get_download_url("LibreMaskRCNNr50.pt") == (
        "https://huggingface.co/LibreYOLO/LibreMaskRCNNr50/resolve/main/"
        "LibreMaskRCNNr50.pt"
    )


def test_mask_and_faster_rcnn_reject_each_other():
    from libreyolo import LibreFasterRCNN, LibreMaskRCNN

    faster_state = _faster_rcnn_state()
    mask_state = _mask_rcnn_state()
    assert LibreMaskRCNN.can_load(mask_state) is True
    assert LibreFasterRCNN.can_load(mask_state) is False
    assert LibreFasterRCNN.can_load(faster_state) is True
    assert LibreMaskRCNN.can_load(faster_state) is False


@pytest.mark.parametrize(
    "state",
    [
        {
            "backbone.backbone.register_token": torch.zeros(1),
            "decoder.decoder.segmentation_head.mask_embed.layers.0.weight": (
                torch.zeros(1)
            ),
        },
        {
            "class_embed.weight": torch.zeros(91, 256),
            "segmentation_head.layers.0.weight": torch.zeros(1),
            "backbone.0.encoder.encoder.embeddings.position_embeddings": (
                torch.zeros(1, 677, 384)
            ),
        },
    ],
    ids=["ec-segment", "rfdetr-segment"],
)
def test_mask_rcnn_rejects_other_segment_families(state):
    from libreyolo import LibreMaskRCNN

    assert LibreMaskRCNN.can_load(state) is False


# --- Consolidated from test_mask_rcnn_postprocess.py ---

import numpy as np
import pytest
import torch

from libreyolo.postprocess.mask_rcnn import postprocess
from libreyolo.utils.coco import COCO91_TO_COCO80



def test_masks_stay_aligned_after_sparse_label_filtering_and_sorting():
    masks = torch.zeros(3, 1, 4, 5)
    masks[0] = 0.9
    masks[1, :, 1:3, 1:4] = 0.6
    masks[2, :, 0:2, 0:2] = 0.7
    outputs = [
        {
            "boxes": torch.tensor(
                [
                    [-1.0, -2.0, 20.0, 22.0],
                    [1.0, 1.0, 4.0, 3.0],
                    [0.0, 0.0, 2.0, 2.0],
                ]
            ),
            "scores": torch.tensor([0.99, 0.90, 0.80]),
            "labels": torch.tensor([12, 1, 90]),
            "masks": masks,
        }
    ]
    result = postprocess(
        outputs,
        conf_thres=0.1,
        original_size=(5, 4),
        max_det=2,
        class_map=COCO91_TO_COCO80,
    )

    assert result["num_detections"] == 2
    np.testing.assert_array_equal(result["classes"], np.array([0, 79]))
    assert result["masks"].shape == (2, 4, 5)
    assert result["masks"].dtype == np.bool_
    np.testing.assert_array_equal(result["masks"][0], masks[1, 0] >= 0.5)
    np.testing.assert_array_equal(result["masks"][1], masks[2, 0] >= 0.5)


def test_detect_task_can_omit_masks():
    result = postprocess(
        {
            "boxes": torch.tensor([[0.0, 0.0, 2.0, 2.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([1]),
        },
        include_masks=False,
    )
    assert result["num_detections"] == 1
    assert "masks" not in result


def test_empty_segment_output_has_original_canvas_shape():
    result = postprocess(
        (
            torch.zeros((0, 4)),
            torch.zeros((0,)),
            torch.zeros((0,), dtype=torch.int64),
            torch.zeros((0, 7, 9)),
        ),
        original_size=(9, 7),
    )
    assert result["masks"].shape == (0, 7, 9)
    assert result["masks"].dtype == np.bool_
