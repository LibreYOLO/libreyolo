"""Registry and checkpoint-identification contracts for DINO-DETR."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.unit, pytest.mark.dinodetr]


def _signature(size: str = "r50", classes: int = 91) -> dict:
    levels = 4 if size == "r50" else 5
    state = {
        "label_enc.weight": torch.zeros(classes + 1, 256),
        "transformer.tgt_embed.weight": torch.zeros(900, 256),
        "transformer.level_embed": torch.zeros(levels, 256),
        "transformer.enc_out_class_embed.weight": torch.zeros(classes, 256),
        "transformer.enc_out_bbox_embed.layers.2.weight": torch.zeros(4, 256),
        "transformer.decoder.ref_point_head.layers.0.weight": torch.zeros(256, 512),
        "class_embed.0.weight": torch.zeros(classes, 256),
    }
    if size == "swinl":
        state["backbone.0.patch_embed.proj.weight"] = torch.zeros(192, 3, 4, 4)
    else:
        state["backbone.0.body.conv1.weight"] = torch.zeros(64, 3, 7, 7)
    return state


def test_family_identity_and_group_registration():
    from libreyolo import LibreDINODETR
    from libreyolo.models.base import BaseModel
    from libreyolo.models.registry import MODEL_GROUPS

    assert LibreDINODETR.FAMILY == "dinodetr"
    assert LibreDINODETR.FILENAME_PREFIX == "LibreDINODETR"
    assert LibreDINODETR.INPUT_SIZES == {"r50": 800, "r50s5": 800, "swinl": 800}
    assert LibreDINODETR.SUPPORTED_TASKS == ("detect",)
    assert LibreDINODETR.TRAIN_CONFIG is None
    assert LibreDINODETR in BaseModel._registry
    assert MODEL_GROUPS["dinodetr"] == "g3"


@pytest.mark.parametrize("size", ["r50", "r50s5", "swinl"])
def test_filename_cli_and_download_contract(size):
    from libreyolo import LibreDINODETR
    from libreyolo.cli.config import get_all_cli_names, resolve_model_name
    from libreyolo.ui.server import _resolve_download_url

    filename = f"LibreDINODETR{size}.pt"
    cli_name = f"dinodetr-{size}"
    assert LibreDINODETR.detect_size_from_filename(filename) == size
    assert cli_name in set(get_all_cli_names())
    assert Path(resolve_model_name(cli_name)).name == filename
    expected = (
        f"https://huggingface.co/LibreYOLO/LibreDINODETR{size}/resolve/main/{filename}"
    )
    assert LibreDINODETR.get_download_url(filename) == expected
    assert _resolve_download_url(cli_name) == expected


@pytest.mark.parametrize("size", ["r50", "r50s5", "swinl"])
def test_native_checkpoint_signature_detects_size_and_public_classes(size):
    from libreyolo import LibreDINODETR

    state = _signature(size)
    assert LibreDINODETR.can_load(state) is True
    assert LibreDINODETR.detect_size(state) == size
    assert LibreDINODETR.detect_nb_classes(state) == 80


def test_signature_does_not_claim_neighboring_dino_or_detr_families():
    from libreyolo import LibreDINODETR

    for state in (
        {"backbone.embeddings.cls_token": torch.zeros(1, 1, 768)},
        {"transformer.level_embed": torch.zeros(4, 256)},
        {
            "label_enc.weight": torch.zeros(92, 256),
            "transformer.tgt_embed.weight": torch.zeros(300, 256),
        },
    ):
        assert LibreDINODETR.can_load(state) is False


def test_training_is_explicitly_out_of_scope():
    from libreyolo import LibreDINODETR

    with pytest.raises(NotImplementedError, match="inference-only"):
        LibreDINODETR.train(None)


# --- Consolidated from test_dinodetr_postprocess.py ---

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libreyolo.postprocess.dinodetr import postprocess
from libreyolo.utils.coco import COCO91_TO_COCO80



def test_sparse_coco_columns_are_removed_before_topk_and_nms_is_skipped():
    logits = torch.full((1, 8, 91), -10.0)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.4]] * 8])
    unused = sorted(set(range(91)) - set(COCO91_TO_COCO80))
    for query, column in enumerate(unused[:8]):
        logits[0, query, column] = 20.0
        logits[0, query, query + 1] = 5.0

    result = postprocess(
        {"pred_logits": logits, "pred_boxes": boxes},
        conf_thres=0.01,
        iou_thres=0.0,
        original_size=(100, 200),
        max_det=5,
        class_map=COCO91_TO_COCO80,
    )

    assert result["num_detections"] == 5
    assert set(result["classes"].tolist()) <= set(range(80))
    np.testing.assert_allclose(
        result["scores"], torch.sigmoid(torch.tensor(5.0)).item()
    )
    np.testing.assert_allclose(result["boxes"][0], [40, 60, 60, 140], atol=1e-5)


def test_wrapper_maps_coco91_but_leaves_custom_heads_contiguous():
    from libreyolo import LibreDINODETR

    wrapper = object.__new__(LibreDINODETR)
    wrapper.model = SimpleNamespace(num_select=300)
    wrapper._arch_num_classes = 91
    wrapper.nb_classes = 80
    logits = torch.full((1, 1, 91), -10.0)
    logits[0, 0, 1] = 10.0
    coco = wrapper._postprocess(
        (logits, torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])),
        conf_thres=0.5,
        iou_thres=0.5,
        original_size=(100, 100),
    )
    assert coco["classes"].tolist() == [0]

    wrapper._arch_num_classes = wrapper.nb_classes = 3
    custom = wrapper._postprocess(
        {
            "pred_logits": torch.tensor([[[-10.0, -10.0, 10.0]]]),
            "pred_boxes": torch.ones(1, 1, 4) * 0.5,
        },
        conf_thres=0.5,
        iou_thres=0.5,
        original_size=(10, 10),
    )
    assert custom["classes"].tolist() == [2]


def test_empty_result_shapes_and_dtypes_are_stable():
    result = postprocess(
        {
            "pred_logits": torch.full((1, 2, 3), -100.0),
            "pred_boxes": torch.zeros(1, 2, 4),
        },
        conf_thres=0.5,
        original_size=(20, 10),
    )
    assert result["num_detections"] == 0
    assert result["boxes"].shape == (0, 4)
    assert result["scores"].shape == (0,)
    assert result["classes"].shape == (0,)
    assert result["classes"].dtype == np.int64


# --- Consolidated from test_dinodetr_inference.py ---

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image



@pytest.fixture(scope="module")
def native_model():
    from libreyolo import LibreDINODETR

    return LibreDINODETR(None, size="r50", device="cpu")


def test_validation_preprocessor_matches_inference_transform_exactly():
    from libreyolo.models.deformable_detr.utils import preprocess_numpy
    from libreyolo.validation.preprocessors import DeformableDETRValPreprocessor

    rng = np.random.default_rng(637)
    image_bgr = rng.integers(0, 256, (11, 7, 3), dtype=np.uint8)
    preprocessor = DeformableDETRValPreprocessor(img_size=(64, 64))
    actual, targets = preprocessor(
        image_bgr, np.zeros((0, 5), dtype=np.float32), (64, 64)
    )
    expected, ratio = preprocess_numpy(image_bgr[:, :, ::-1], input_size=64)
    np.testing.assert_array_equal(actual, expected)
    assert targets.shape[1] == 5
    assert ratio == 1.0


def test_public_predict_returns_results_for_rectangular_input(native_model):
    from libreyolo.utils.results import Results

    image = np.zeros((37, 53, 3), dtype=np.uint8)
    result = native_model.predict(image, imgsz=240, conf=0.999, max_det=5)
    assert isinstance(result, Results)
    assert result.orig_shape == (37, 53)
    assert result.boxes is not None
    assert len(result.boxes) <= 5


def test_ui_inference_with_cached_native_model(native_model, tmp_path):
    from libreyolo.ui.server import _UIState

    model_name = "dinodetr-r50"
    native_model.input_size = 240
    state = _UIState(device="cpu")
    state._input_dir = tmp_path / "inputs"
    state._input_dir.mkdir()
    state.run_dir = tmp_path / "run"
    state.run_dir.mkdir()
    state._models[model_name] = native_model

    image = Image.new("RGB", (53, 37), color=(32, 64, 96))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    response = state.infer(
        model_name,
        conf=0.999,
        filename="rectangular.png",
        data=encoded.getvalue(),
    )
    assert response["task"] == "detect"
    assert response["count"] >= 0
    assert response["rendered"].startswith("data:image/")
    assert Path(response["saved"]).exists()
