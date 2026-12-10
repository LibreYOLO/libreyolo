"""RetinaNet family skeleton and registry tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torchvision.models.detection.transform import GeneralizedRCNNTransform

pytestmark = [pytest.mark.unit, pytest.mark.retinanet]


def test_family_metadata_and_filename_detection():
    from libreyolo import LibreRetinaNet

    assert LibreRetinaNet.FAMILY == "retinanet"
    assert LibreRetinaNet.FILENAME_PREFIX == "LibreRetinaNet"
    assert LibreRetinaNet.INPUT_SIZES == {"r50": 800, "r50v2": 800}
    assert LibreRetinaNet.SUPPORTED_TASKS == ("detect",)
    assert LibreRetinaNet.DEFAULT_TASK == "detect"
    assert LibreRetinaNet.TRAIN_CONFIG is None
    assert LibreRetinaNet.detect_size_from_filename("LibreRetinaNetr50.pt") == "r50"
    assert LibreRetinaNet.detect_size_from_filename("LibreRetinaNetr50v2.pt") == "r50v2"
    assert (
        LibreRetinaNet.detect_size_from_filename(
            "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth"
        )
        == "r50v2"
    )


def test_skeleton_constructs_and_training_is_explicitly_unavailable():
    from libreyolo import LibreRetinaNet

    model = LibreRetinaNet(None, size="r50", device="cpu")
    assert model.family == "retinanet"
    assert model.task == "detect"
    with pytest.raises(NotImplementedError, match="inference-only"):
        model.train(data="coco128.yaml")


@pytest.mark.parametrize("shape", [(73, 121), (121, 73)])
def test_preprocess_tensor_exactly_matches_upstream_transform(shape):
    from libreyolo.models.retinanet.utils import (
        IMAGE_MEAN,
        IMAGE_STD,
        preprocess_tensor,
    )

    generator = torch.Generator().manual_seed(sum(shape))
    image = torch.rand((3, *shape), generator=generator)
    transform = GeneralizedRCNNTransform(
        min_size=64,
        max_size=107,
        image_mean=list(IMAGE_MEAN),
        image_std=list(IMAGE_STD),
    )
    expected, _ = transform([image], None)
    actual = preprocess_tensor(image, input_size=64)
    assert torch.equal(actual, expected.tensors[0])


def test_validation_preprocessor_matches_inference_and_scales_targets():
    from libreyolo.models.retinanet.utils import preprocess_numpy, resize_scale
    from libreyolo.validation.preprocessors import RetinaNetValPreprocessor

    rng = np.random.default_rng(0)
    image_bgr = rng.integers(0, 256, (41, 67, 3), dtype=np.uint8)
    targets = np.array([[1, 2, 30, 35, 4]], dtype=np.float32)
    preprocessor = RetinaNetValPreprocessor(img_size=(64, 64))
    actual, scaled_targets = preprocessor(image_bgr, targets, input_size=(64, 64))
    expected, ratio = preprocess_numpy(image_bgr[:, :, ::-1], 64)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(scaled_targets[0, :4], targets[0, :4] * ratio)
    assert ratio == resize_scale((67, 41), 64)
    assert preprocessor.normalize is False
    assert preprocessor.custom_normalization is True
    assert preprocessor.uses_letterbox is True
    assert preprocessor.wants_unresized_image is True


def test_validator_forces_single_image_batches(monkeypatch):
    from libreyolo.models.retinanet.validator import RetinaNetValidator
    from libreyolo.validation.detection_validator import DetectionValidator

    monkeypatch.setattr(DetectionValidator, "_setup_dataloader", lambda _self: "loader")
    validator = RetinaNetValidator.__new__(RetinaNetValidator)
    validator.config = SimpleNamespace(batch_size=4)
    assert validator._setup_dataloader() == "loader"
    assert validator.config.batch_size == 1


# --- Consolidated from test_retinanet_nn.py ---

from functools import partial

import pytest
import torch
from torchvision.models import resnet50
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.retinanet import RetinaNet, RetinaNetHead
from torchvision.ops.feature_pyramid_network import LastLevelP6P7
from torchvision.ops.misc import FrozenBatchNorm2d

from libreyolo.models.retinanet.nn import LibreRetinaNetModel
from libreyolo.utils.coco import COCO91_TO_COCO80



EXPECTED_PARAMETERS = {"r50": 34_014_999, "r50v2": 38_198_935}


def _build_reference(size: str) -> RetinaNet:
    v2 = size == "r50v2"
    backbone = resnet50(
        weights=None,
        norm_layer=torch.nn.BatchNorm2d if v2 else FrozenBatchNorm2d,
    )
    backbone = _resnet_fpn_extractor(
        backbone,
        trainable_layers=5,
        returned_layers=[2, 3, 4],
        extra_blocks=LastLevelP6P7(2048 if v2 else 256, 256),
    )
    if v2:
        head = RetinaNetHead(
            256,
            9,
            91,
            norm_layer=partial(torch.nn.GroupNorm, 32),
        )
        model = RetinaNet(backbone, 91, head=head)
    else:
        model = RetinaNet(backbone, 91)
        overwrite_eps(model, 0.0)
    return model.eval()


@pytest.mark.parametrize("size", ["r50", "r50v2"])
def test_topology_head_and_decoded_output_match_pinned_reference(size):
    torch.manual_seed(0)
    reference = _build_reference(size)
    ours = LibreRetinaNetModel(size, num_classes=91).eval()

    assert (
        sum(parameter.numel() for parameter in ours.parameters())
        == (EXPECTED_PARAMETERS[size])
    )
    assert set(ours.state_dict()) == set(reference.state_dict())
    for key, tensor in reference.state_dict().items():
        assert ours.state_dict()[key].shape == tensor.shape
    ours.load_state_dict(reference.state_dict(), strict=True)

    image = torch.randn(1, 3, 64, 96)
    with torch.inference_mode():
        reference_features = list(reference.backbone(image).values())
        reference_heads = reference.head(reference_features)
        actual_heads, actual_features = ours.forward_head(image)

        reference_anchors = reference.anchor_generator(
            ImageList(image, [image.shape[-2:]]), reference_features
        )[0]
        actual_anchors, _ = ours.anchor_generator(image.shape[-2:], actual_features)
        reference_boxes = reference.box_coder.decode_single(
            reference_heads["bbox_regression"][0], reference_anchors
        ).unsqueeze(0)
        source_indices = torch.tensor(
            [
                source
                for source, _target in sorted(
                    COCO91_TO_COCO80.items(), key=lambda item: item[1]
                )
            ],
            dtype=torch.int64,
        )
        reference_scores = torch.sigmoid(reference_heads["cls_logits"]).index_select(
            2, source_indices
        )
        expected_output = torch.cat((reference_boxes, reference_scores), dim=2)
        actual_output = ours(image)

    for expected, actual in zip(reference_features, actual_features):
        assert torch.equal(expected, actual)
    for key in reference_heads:
        assert torch.equal(reference_heads[key], actual_heads[key])
    assert torch.equal(reference_anchors, actual_anchors)
    assert torch.equal(expected_output, actual_output)
    assert actual_output.shape[-1] == 84


def test_custom_class_head_keeps_all_scores():
    model = LibreRetinaNetModel("r50", num_classes=3).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 774, 7)
