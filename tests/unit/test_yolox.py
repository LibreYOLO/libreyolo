"""Regression: SimOTA must survive a GT with no candidate anchors.

A degenerate/off-grid box (mosaic clipping, bad label) makes
``get_geometry_constraint`` return an all-False anchor filter; without the
empty-assignment guard, ``simota_matching``'s ``torch.topk`` then crashes on an
empty cost row mid-epoch. The guard was first added to the YOLOv7 adaptation of
this code (``models/yolo7/loss.py``) and back-ported here to the source.
"""

import pytest
import torch

from libreyolo.models.yolox.nn import LibreYOLOXModel

pytestmark = pytest.mark.unit


def test_simota_survives_offgrid_gt():
    torch.manual_seed(0)
    m = LibreYOLOXModel(config="n", nb_classes=3)
    m.train()
    imgs = torch.rand(1, 3, 256, 256)
    # (cls, cx, cy, w, h) pixels — centre far outside the image/grid.
    targets = torch.zeros(1, 10, 5)
    targets[0, 0] = torch.tensor([0.0, 5000.0, 5000.0, 20.0, 20.0])

    out = m(imgs, targets)
    assert torch.isfinite(out["total_loss"]).all()
    assert out["total_loss"].item() > 0  # objectness BCE over all-negatives


# --- Consolidated from test_yolox_bn_hyperparams.py ---

import pytest
import torch.nn as nn

from libreyolo.models.yolox.model import LibreYOLOX
from libreyolo.models.yolox.nn import LibreYOLOXModel


OFFICIAL_EPS = 1e-3
OFFICIAL_MOMENTUM = 0.03


def _bn_modules(module: nn.Module):
    bns = [m for m in module.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns, "expected BatchNorm2d modules in a YOLOX model"
    return bns


def _assert_official_bn(module: nn.Module):
    for bn in _bn_modules(module):
        assert bn.eps == OFFICIAL_EPS
        assert bn.momentum == OFFICIAL_MOMENTUM


class TestYOLOXBNHyperparams:
    @pytest.mark.parametrize("size", ["n", "t", "s"])
    def test_bare_model_construction(self, size):
        """LibreYOLOXModel itself must apply official BN settings."""
        _assert_official_bn(LibreYOLOXModel(config=size, nb_classes=3))

    def test_wrapper_construction(self):
        _assert_official_bn(LibreYOLOX(size="n", nb_classes=80).model)

    def test_survives_class_count_rebuild(self):
        """The regression: _rebuild_for_new_classes constructs a fresh
        LibreYOLOXModel; official BN settings must survive it."""
        wrapper = LibreYOLOX(size="n", nb_classes=80)
        wrapper._rebuild_for_new_classes(18)
        assert wrapper.nb_classes == 18
        _assert_official_bn(wrapper.model)
