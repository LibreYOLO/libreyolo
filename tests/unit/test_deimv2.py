"""Unit tests for the native DEIMv2 family."""

from __future__ import annotations

import numpy as np
import torch
import pytest

from libreyolo.utils.serialization import wrap_libreyolo_checkpoint


pytestmark = pytest.mark.unit

DEIMV2_SIZE_CASES = [
    ("atto", 320, 100),
    ("femto", 416, 150),
    ("pico", 640, 200),
    ("n", 640, 300),
    ("s", 640, 300),
    ("m", 640, 300),
    ("l", 640, 300),
    ("x", 640, 300),
]


def test_deimv2_is_registered_and_detects_filenames():
    from libreyolo import LibreDEIMv2
    from libreyolo.models.base.model import BaseModel
    from libreyolo.training.config import DEIMv2Config

    assert any(cls.__name__ == "LibreDEIMv2" for cls in BaseModel._registry)
    assert LibreDEIMv2.FAMILY == "deimv2"
    assert LibreDEIMv2.TRAIN_CONFIG is DEIMv2Config
    assert LibreDEIMv2.detect_size_from_filename("LibreDEIMv2atto.pt") == "atto"
    assert (
        LibreDEIMv2.detect_size_from_filename("deimv2_hgnetv2_pico_coco.pth") == "pico"
    )
    assert LibreDEIMv2.detect_size_from_filename("deimv2_dinov3_s_coco.pth") == "s"
    assert LibreDEIMv2.detect_size_from_filename("deimv2_hgnetv2_s_coco.pth") is None


@pytest.mark.parametrize(("size", "input_size", "queries"), DEIMV2_SIZE_CASES)
def test_deimv2_forward_shapes(size, input_size, queries):
    from libreyolo import LibreDEIMv2

    model = LibreDEIMv2(None, size=size, device="cpu")
    model.model.eval()
    with torch.no_grad():
        out = model.model(torch.zeros(1, 3, input_size, input_size))

    assert out["pred_logits"].shape == (1, queries, 80)
    assert out["pred_boxes"].shape == (1, queries, 4)


def test_deimv2_factory_loads_v1_metadata_checkpoint(tmp_path):
    from libreyolo import LibreDEIMv2, LibreYOLO

    src = LibreDEIMv2(None, size="atto", device="cpu")
    ckpt = tmp_path / "LibreDEIMv2atto.pt"
    torch.save(
        wrap_libreyolo_checkpoint(
            src.model.state_dict(),
            model_family="deimv2",
            size="atto",
            task="detect",
            nc=80,
            names={i: f"class_{i}" for i in range(80)},
            imgsz=320,
        ),
        ckpt,
    )

    loaded = LibreYOLO(str(ckpt), device="cpu")
    assert loaded.FAMILY == "deimv2"
    assert loaded.size == "atto"
    assert loaded.input_size == 320


def test_deimv2_factory_detects_upstream_style_checkpoint(tmp_path):
    from libreyolo import LibreDEIMv2, LibreYOLO

    src = LibreDEIMv2(None, size="atto", device="cpu")
    ckpt = tmp_path / "deimv2_hgnetv2_atto_coco.pth"
    torch.save({"model": src.model.state_dict()}, ckpt)

    loaded = LibreYOLO(str(ckpt), device="cpu")
    assert loaded.FAMILY == "deimv2"
    assert loaded.size == "atto"
    assert loaded.input_size == 320


def test_deimv2_factory_loads_metadata_less_safetensors_checkpoint(tmp_path):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_model

    from libreyolo import LibreDEIMv2, LibreYOLO

    src = LibreDEIMv2(None, size="atto", device="cpu")
    ckpt = tmp_path / "model.safetensors"
    save_model(src.model, ckpt)

    loaded = LibreYOLO(str(ckpt), device="cpu")
    assert loaded.FAMILY == "deimv2"
    assert loaded.size == "atto"
    assert loaded.input_size == 320


def test_deimv2_dino_sizes_use_imagenet_preprocessing():
    from libreyolo import LibreDEIMv2

    atto = LibreDEIMv2(None, size="atto", device="cpu")
    dino = LibreDEIMv2(None, size="s", device="cpu")

    assert atto.size not in {"s", "m", "l", "x"}
    assert dino.size in {"s", "m", "l", "x"}
    assert atto.model.uses_imagenet_norm is False
    assert dino.model.uses_imagenet_norm is True

    img = np.zeros((2, 2, 3), dtype=np.uint8)
    atto_chw, _ = atto._get_preprocess_numpy()(img, input_size=2)
    dino_chw, _ = dino._get_preprocess_numpy()(img, input_size=2)
    np.testing.assert_allclose(atto_chw, 0.0)
    assert dino_chw.mean() < -1.0


def test_deimv2_val_preprocessor_matches_upstream_pil_resize():
    """DEIMv2 validation should match upstream PIL RGB resize semantics."""
    from PIL import Image

    from libreyolo.validation.preprocessors import (
        DEIMValPreprocessor,
        DEIMv2ValPreprocessor,
        DFINEValPreprocessor,
    )

    img_bgr = np.arange(4 * 7 * 3, dtype=np.uint8).reshape(4, 7, 3)
    preproc = DEIMv2ValPreprocessor(img_size=(3, 5))

    out, targets = preproc(img_bgr, np.zeros((0, 5), dtype=np.float32), (3, 5))

    expected_rgb = img_bgr[:, :, ::-1]
    expected = np.array(
        Image.fromarray(expected_rgb).resize((5, 3), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ).transpose(2, 0, 1)

    np.testing.assert_array_equal(out, expected)
    assert targets.shape == (preproc.max_labels, 5)
    assert not issubclass(DFINEValPreprocessor, DEIMv2ValPreprocessor)
    assert not issubclass(DEIMValPreprocessor, DEIMv2ValPreprocessor)


def test_deimv2_public_preprocessors_reject_unaligned_imgsz():
    from libreyolo import LibreDEIMv2

    model = LibreDEIMv2(None, size="atto", device="cpu")
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="positive multiple of 32"):
        model._preprocess(image, input_size=513)
    with pytest.raises(ValueError, match="positive multiple of 32"):
        model._get_val_preprocessor(img_size=513)


def test_eval_forward_accepts_runtime_size_different_from_eval_spatial_size():
    """Eval must rebuild fixed-size encoder/decoder constants for runtime imgsz."""
    from libreyolo.models.deimv2.nn import LibreDEIMv2Model

    fixed = LibreDEIMv2Model(config="atto", nb_classes=2).eval()
    for hw in ((160, 160), (320, 320)):
        with torch.no_grad():
            out = fixed(torch.randn(1, 3, *hw))
        assert out["pred_boxes"].shape[-1] == 4

    # A rect grid can share the native buffer's token count (5x20 == 10x10 at 320px).
    dynamic = LibreDEIMv2Model(config="atto", nb_classes=2).eval()
    dynamic.load_state_dict(fixed.state_dict(), strict=False)
    dynamic.encoder.eval_spatial_size = None
    dynamic.decoder.eval_spatial_size = None

    for hw in ((160, 640), (192, 256)):
        x = torch.randn(1, 3, *hw)
        with torch.no_grad():
            out_fixed = fixed(x)
            out_dynamic = dynamic(x)
        for key in ("pred_logits", "pred_boxes"):
            torch.testing.assert_close(
                out_fixed[key], out_dynamic[key], rtol=1e-4, atol=1e-5
            )
