"""Unit tests for RTDETR model.

Tests for RTDETR model registry, weight loading, class detection, and configuration.
"""

import numpy as np
import pytest
import torch

from libreyolo.models.dfine.model import LibreDFINE
from libreyolo.models.rtdetr.config import RTDETRConfig
from libreyolo.models.rtdetr.model import LibreRTDETR
from libreyolo.models.rtdetr.trainer import RTDETRTrainer
from libreyolo.training.scheduler import ConstantLRScheduler
from libreyolo.validation.preprocessors import RTDETRValPreprocessor

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("size", ["r18", "r34", "r50", "r50m", "r101", "l", "x"])
def test_download_route_requires_own_canonical_filename(size):
    filename = f"LibreRTDETR{size}.pt"
    assert LibreRTDETR.get_download_url(filename).endswith("/" + filename)
    assert LibreRTDETR.get_download_url(filename.lower()).endswith("/" + filename)
    assert LibreRTDETR.get_download_url(f"OtherModel-{size}.pt") is None
    assert LibreRTDETR.get_download_url("LibreMarigoldV2b-depth-log-stage1.pt") is None
    assert LibreRTDETR.detect_size_from_filename(f"checkpoint-{size}-finetuned.pth") == size


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("rtdetr-l.pt", "LibreRTDETRl.pt"),
        ("rtdetr-x.pt", "LibreRTDETRx.pt"),
        ("LibreRTDETR-l.pt", "LibreRTDETRl.pt"),
        ("LibreRTDETR-x.pt", "LibreRTDETRx.pt"),
        ("rtdetr-r50.pt", "LibreRTDETRr50.pt"),
        ("LibreRTDETR-r50.pt", "LibreRTDETRr50.pt"),
        ("detr-r50-e632da11.pth", "LibreDETRr50.pt"),
        ("LibreDETR-r50.pt", "LibreDETRr50.pt"),
        ("LibreDETR-r101-dc5.pt", "LibreDETRr101dc5.pt"),
        ("my_detr-r50.pt", "LibreDETRr50.pt"),
        ("LibreDETRr50.pt", "LibreDETRr50.pt"),
    ],
)
def test_rtdetr_and_detr_names_download_their_own_weights(filename, expected):
    """1.5.0 downloaded LibreRTDETRl.pt for rtdetr-l.pt; the #850 narrowing
    dropped that, and rtdetr-r50.pt fetched the DETR checkpoint instead."""
    from libreyolo.models import _ensure_rfdetr
    from libreyolo.models.base.model import BaseModel

    _ensure_rfdetr()
    url = next(
        (url for cls in BaseModel._registry if (url := cls.get_download_url(filename))),
        None,
    )
    assert url is not None and url.endswith("/" + expected)


@pytest.mark.parametrize(
    "filename",
    [
        "rtdetr-r50.pt",
        "LibreRTDETR-r50.pt",
        "librertdetr-r101.pt",
        "dinodetr-r50.pt",
        "LibreDINODETR-r50.pt",
        "dino-detr-r50.pt",
        "deformable_detr-r50.pt",
        "rt-detr-r50.pt",
    ],
)
def test_detr_does_not_claim_other_detr_family_names(filename):
    from libreyolo.models.detr.model import LibreDETR

    assert LibreDETR.get_download_url(filename) is None


@pytest.mark.parametrize(
    "filename",
    [
        "last.pt",  # the canonical regression case
        "last_yolonas.pt",
        "learn.pt",
        "learn_rate_2.pt",
        "xlnet.pt",
        "xtra.pt",
    ],
)
def test_single_char_prefix_does_not_match(filename):
    """Filenames starting with a single-char size code must not be misrouted
    to LibreRTDETR by the basename.startswith() fallback (issue: last.pt was
    being matched as size "l").
    """
    assert LibreRTDETR.detect_size_from_filename(filename) is None


@pytest.mark.parametrize(
    "filename",
    [
        "model_xlnet.pt",  # "_xl" substring of "model_xlnet"
        "model_train_xl.pt",  # "_x" inside word "xl"
        "model_lstm-finetuned.pt",  # "_l" inside word "lstm"
        "model_last_epoch.pt",  # "_l" inside word "last"
        "run-l-finetuned.pt",  # legitimate single-char suffix
    ],
)
def test_delimiter_bounded_match(filename):
    """The delimiter fallback must require a non-alphanumeric character after
    the size code; otherwise substrings inside longer English words match.
    """
    if filename == "run-l-finetuned.pt":
        # Legitimate use: -l- with '-' on the right side.
        assert LibreRTDETR.detect_size_from_filename(filename) == "l"
    else:
        assert LibreRTDETR.detect_size_from_filename(filename) is None


@pytest.mark.parametrize(
    "filename,expected_size",
    [
        ("LibreRTDETRr18.pt", "r18"),
        ("LibreRTDETRr50.pt", "r50"),
        ("LibreRTDETRr50m.pt", "r50m"),
        ("LibreRTDETRr101.pt", "r101"),
        ("LibreRTDETRx.pt", "x"),
        ("LibreRTDETRl.pt", "l"),
        ("path/to/LibreRTDETRr50.pt", "r50"),
        ("runs/train/exp/weights/r50-finetuned.pt", "r50"),
    ],
)
def test_canonical_filenames_still_resolve(filename, expected_size):
    """Canonical RT-DETR filenames and multi-char size suffixes keep working."""
    assert LibreRTDETR.detect_size_from_filename(filename) == expected_size


class TestRTDETRRegistry:
    """Test RTDETR model registration."""

    def test_rtdetr_is_registered(self):
        """LibreRTDETR should be in the BaseModel registry."""
        from libreyolo.models.base.model import BaseModel

        assert LibreRTDETR in BaseModel._registry or any(
            cls.__name__ == "LibreRTDETR" for cls in BaseModel._registry
        )


class TestRTDETRCanLoad:
    """Test RTDETR weight key detection."""

    def test_rtdetr_can_load_with_rtdetr_keys(self):
        """can_load() should return True for RTDETR-specific weight keys."""
        fake_weights = {
            "backbone.res_layers.0.blocks.0.conv1.weight": torch.zeros(64, 3, 3, 3),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
            "decoder.input_proj.0.conv.weight": torch.zeros(256, 256, 1, 1),
            "decoder.dec_score_head.0.weight": torch.zeros(80, 256),
            "decoder.dec_score_head.0.bias": torch.zeros(80),
        }
        assert LibreRTDETR.can_load(fake_weights) is True

    def test_rtdetr_can_load_with_hgnetv2_keys(self):
        """can_load() should return True for HGNetv2-backbone (L/X) weight keys."""
        fake_weights = {
            "backbone.stages.0.blocks.0.layers.0.conv1.conv.weight": torch.zeros(
                48, 48, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
            "decoder.input_proj.0.conv.weight": torch.zeros(256, 256, 1, 1),
            "decoder.dec_score_head.0.weight": torch.zeros(80, 256),
        }
        assert LibreRTDETR.can_load(fake_weights) is True

    def test_rtdetr_does_not_claim_dfine_keys(self):
        """can_load() should not claim D-FINE checkpoints with overlapping keys."""
        fake_dfine_weights = {
            "backbone.stages.0.blocks.0.layers.0.conv1.conv.weight": torch.zeros(
                48, 48, 1, 1
            ),
            "encoder.input_proj.0.conv.weight": torch.zeros(128, 256, 1, 1),
            "decoder.pre_bbox_head.layers.0.weight": torch.zeros(256, 256),
            "decoder.dec_score_head.0.bias": torch.zeros(80),
            "decoder.dec_bbox_head.0.layers.0.weight": torch.zeros(256, 256),
        }
        assert LibreDFINE.can_load(fake_dfine_weights) is True
        assert LibreRTDETR.can_load(fake_dfine_weights) is False

    def test_dfine_does_not_claim_rtdetr_overlap_keys(self):
        """D-FINE should not match RT-DETR decoder heads that share names."""
        fake_rtdetr_weights = {
            "backbone.res_layers.0.blocks.0.conv1.weight": torch.zeros(64, 3, 3, 3),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
            "decoder.input_proj.0.conv.weight": torch.zeros(256, 256, 1, 1),
            "decoder.denoising_class_embed.weight": torch.zeros(81, 256),
            "decoder.enc_bbox_head.layers.0.weight": torch.zeros(256, 256),
            "decoder.dec_bbox_head.0.layers.0.weight": torch.zeros(256, 256),
            "decoder.dec_score_head.0.bias": torch.zeros(80),
        }
        assert LibreRTDETR.can_load(fake_rtdetr_weights) is True
        assert LibreDFINE.can_load(fake_rtdetr_weights) is False

    def test_rtdetr_cannot_load_rfdetr_keys(self):
        """can_load() should return False for RF-DETR weight keys."""
        fake_rfdetr_weights = {
            "model.backbone.0.body.layer1.0.conv1.weight": torch.zeros(64, 64, 1, 1),
            "model.encoder_projection.weight": torch.zeros(256, 512),
        }
        assert LibreRTDETR.can_load(fake_rfdetr_weights) is False


class TestRTDETRDetectSize:
    """Test RTDETR size detection from weights."""

    def test_detect_size_resnet18(self):
        """BasicBlock + two stage-0 blocks -> 'r18'."""
        weights = {
            "backbone.res_layers.0.blocks.0.branch2a.conv.weight": torch.zeros(
                64, 64, 3, 3
            ),
            "backbone.res_layers.0.blocks.1.branch2a.conv.weight": torch.zeros(
                64, 64, 3, 3
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 128, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "r18"

    def test_detect_size_resnet50(self):
        """Bottleneck + full-width encoder expansion -> 'r50'."""
        weights = {
            "backbone.res_layers.0.blocks.0.branch2c.conv.weight": torch.zeros(
                256, 64, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
            "encoder.fpn_blocks.0.conv1.conv.weight": torch.zeros(256, 512, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "r50"

    def test_detect_size_resnet50m(self):
        """Bottleneck + half-width encoder expansion -> 'r50m'."""
        weights = {
            "backbone.res_layers.0.blocks.0.branch2c.conv.weight": torch.zeros(
                256, 64, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
            "encoder.fpn_blocks.0.conv1.conv.weight": torch.zeros(128, 512, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "r50m"

    def test_detect_size_resnet101(self):
        """Hidden dim 384 identifies the R101 variant."""
        weights = {
            "backbone.res_layers.0.blocks.0.branch2c.conv.weight": torch.zeros(
                256, 64, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(384, 512, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "r101"

    def test_detect_size_hgnetv2_l(self):
        """HGNetv2 + encoder hidden_dim 256 → 'l'."""
        weights = {
            "backbone.stages.0.blocks.0.layers.0.conv1.conv.weight": torch.zeros(
                48, 48, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(256, 512, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "l"

    def test_detect_size_hgnetv2_x(self):
        """HGNetv2 + encoder hidden_dim 384 → 'x'."""
        weights = {
            "backbone.stages.0.blocks.0.layers.0.conv1.conv.weight": torch.zeros(
                64, 64, 1, 1
            ),
            "encoder.input_proj.0.0.weight": torch.zeros(384, 512, 1, 1),
        }
        assert LibreRTDETR.detect_size(weights) == "x"


class TestRTDETRDetectNbClasses:
    """Test RTDETR class count detection."""

    def test_rtdetr_detect_nb_classes(self):
        """detect_nb_classes() should read from dec_score_head bias."""
        fake_weights = {
            "decoder.dec_score_head.0.bias": torch.zeros(80),
            "decoder.dec_score_head.1.bias": torch.zeros(80),
            "decoder.dec_score_head.2.bias": torch.zeros(80),
        }
        assert LibreRTDETR.detect_nb_classes(fake_weights) == 80

    def test_rtdetr_detect_nb_classes_custom(self):
        """detect_nb_classes() should work with non-COCO class counts."""
        fake_weights = {
            "decoder.dec_score_head.0.bias": torch.zeros(10),
        }
        assert LibreRTDETR.detect_nb_classes(fake_weights) == 10


class TestRTDETRModelInstantiation:
    """Test RTDETR model creation."""

    def test_rtdetr_model_instantiation(self):
        """LibreRTDETR should be instantiatable from scratch."""
        model = LibreRTDETR(nb_classes=80, size="r18")
        assert model is not None
        assert model.nb_classes == 80
        assert model.size == "r18"


class TestRTDETRValPreprocessor:
    """Test RTDETR validation preprocessor."""

    def test_rtdetr_val_preprocessor(self):
        """RTDETRValPreprocessor should resize and normalize correctly."""
        preprocessor = RTDETRValPreprocessor(img_size=(640, 640))
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Empty targets for testing
        targets = np.zeros((0, 5), dtype=np.float32)
        result, padded_targets = preprocessor(img, targets, (640, 640))
        assert result.shape == (3, 640, 640)
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0
        assert padded_targets.shape == (120, 5)  # max_labels, 5


class TestRTDETRExportMetadata:
    """Test RTDETR export metadata."""

    def test_rtdetr_export_metadata(self):
        """RTDETR model family should be 'rtdetr'."""
        model = LibreRTDETR(nc=80, size="r18")
        assert model.FAMILY == "rtdetr"

    def test_ncnn_export_is_blocked_for_rtdetr(self, tmp_path):
        """NCNN cannot run RT-DETR's DETR-style query selection."""
        model = LibreRTDETR(nc=80, size="r18", device="cpu")
        with pytest.raises(
            NotImplementedError, match="NCNN export is not supported for RT-DETR"
        ):
            model.export("ncnn", output_path=str(tmp_path / "rtdetr_ncnn"))


class TestRTDETRConfig:
    """Test RTDETR training configuration."""

    def test_rtdetr_config_defaults(self):
        """RTDETRConfig should have RTDETR-specific defaults."""
        config = RTDETRConfig(data="dummy.yaml")
        assert config.scheduler == "constant"
        assert config.lr_backbone == 0.000005
        assert config.betas == (0.9, 0.999)
        assert config.clip_max_norm == 0.1
        assert config.ema_decay == 0.9999
        assert config.mosaic_prob == 0.0
        assert config.hsv_prob == 0.5


def test_rtdetr_constant_scheduler_factory():
    trainer = RTDETRTrainer.__new__(RTDETRTrainer)
    trainer.config = RTDETRConfig(
        data="dummy.yaml",
        batch=16,
        lr0=0.001,
        warmup_epochs=2,
        warmup_lr_start=1e-6,
    )

    scheduler = RTDETRTrainer.create_scheduler(trainer, iters_per_epoch=10)

    assert isinstance(scheduler, ConstantLRScheduler)
    assert scheduler.update_lr(0) == pytest.approx(1e-6)
    assert scheduler.update_lr(20) == pytest.approx(0.001)
    assert scheduler.update_lr(100) == pytest.approx(0.001)


def test_rtdetr_effective_lr_is_absolute_under_accumulation():
    trainer = RTDETRTrainer.__new__(RTDETRTrainer)
    trainer.config = RTDETRConfig(
        data="dummy.yaml",
        batch=4,
        lr0=0.001,
        nbs=64,
    )
    trainer.world_size = 4

    assert trainer._accum_steps == 16
    assert trainer.effective_lr == pytest.approx(0.001)


# --- Consolidated from test_rtdetr_backbone.py ---

import pytest

from libreyolo.models.rtdetr.backbone import PResNet



def test_presnet_pretrained_uses_logger_not_print(monkeypatch):
    calls = {}

    monkeypatch.setattr("torch.hub.load_state_dict_from_url", lambda url, **kwargs: {})
    monkeypatch.setattr(PResNet, "load_state_dict", lambda self, state: None)
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("print should not be called")
        ),
    )
    monkeypatch.setattr(
        "libreyolo.models.rtdetr.backbone.logger.info",
        lambda message, depth: calls.update({"message": message, "depth": depth}),
    )

    PResNet(depth=18, pretrained=True)

    assert calls == {"message": "Loaded PResNet%d state_dict", "depth": 18}


# --- Consolidated from test_rtdetr_train_eval_geometry.py ---

import numpy as np
import pytest

from libreyolo.models.rtdetr.transforms import RTDETRTrainTransform
from libreyolo.validation.preprocessors import (
    RTDETRv2ValPreprocessor,
    RTDETRValPreprocessor,
)

# Non-square image: H=480, W=800 (4:2.4). BGR uint8, cv2 convention.
ORIG_H, ORIG_W = 480, 800
TARGET = 640
# Known box in original pixel coords: [x1, y1, x2, y2, class].
BOX = [100.0, 50.0, 300.0, 200.0, 0.0]


def _image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(ORIG_H, ORIG_W, 3), dtype=np.uint8)


def _train_norm_box():
    """Normalized [x1, y1, x2, y2] from the training transform (aug disabled)."""
    transform = RTDETRTrainTransform(
        max_labels=10, flip_prob=0.0, vertical_flip_prob=0.0, hsv_prob=0.0
    )
    targets = np.array([BOX], dtype=np.float32)
    img_out, padded = transform(_image(), targets, (TARGET, TARGET))

    # Output image is the square model canvas with no padding rows.
    assert img_out.shape == (3, TARGET, TARGET)
    assert 0.0 <= float(img_out.min()) and float(img_out.max()) <= 1.0

    # Output row is [class, x1, y1, x2, y2] normalized.
    assert padded[0, 0] == BOX[4]
    return padded[0, 1:5].astype(np.float64)


def _val_norm_box(preproc_cls):
    """Normalized [x1, y1, x2, y2] from a val preprocessor's stretch geometry."""
    preproc = preproc_cls(img_size=(TARGET, TARGET), max_labels=10)
    targets = np.array([BOX], dtype=np.float32)
    _img_out, padded = preproc(_image(), targets, (TARGET, TARGET))
    # Val preprocessors emit pixel [x1, y1, x2, y2, class] on the resized canvas.
    return padded[0, :4].astype(np.float64) / TARGET


@pytest.mark.unit
def test_train_matches_val_stretch_geometry():
    train_box = _train_norm_box()

    # Analytic pure-stretch mapping: normalized coord == pixel / original dim.
    expected = np.array(
        [
            BOX[0] / ORIG_W,
            BOX[1] / ORIG_H,
            BOX[2] / ORIG_W,
            BOX[3] / ORIG_H,
        ],
        dtype=np.float64,
    )

    # Train transform is a genuine stretch (matches the analytic mapping),
    # which by construction differs from letterbox on a non-square image.
    np.testing.assert_allclose(train_box, expected, atol=1e-4)

    # Train geometry == v1 and v2 val preprocessor geometry.
    np.testing.assert_allclose(
        train_box, _val_norm_box(RTDETRValPreprocessor), atol=1e-4
    )
    np.testing.assert_allclose(
        train_box, _val_norm_box(RTDETRv2ValPreprocessor), atol=1e-4
    )


@pytest.mark.unit
def test_train_transform_declares_unresized_optin():
    # The stretch geometry relies on receiving the original (un-letterboxed)
    # image from the dataset; guard that opt-in so a refactor can't silently
    # reintroduce a letterbox-then-stretch double resize.
    assert RTDETRTrainTransform.wants_unresized_image is True
