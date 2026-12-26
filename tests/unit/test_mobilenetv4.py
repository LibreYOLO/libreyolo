"""LibreMobileNetV4 unit tests: registry, discriminators, forward, postprocess."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.unit

from libreyolo.models.mobilenetv4.model import LibreMobileNetV4  # noqa: E402
from libreyolo.models.mobilenetv4.nn import MobileNetV4  # noqa: E402
from libreyolo.postprocess.mobilenetv4 import postprocess  # noqa: E402


def test_registered_and_classify_task():
    from libreyolo.models.base import BaseModel

    assert any(c.__name__ == "LibreMobileNetV4" for c in BaseModel._registry)
    m = LibreMobileNetV4(size="s", device="cpu")
    assert m.family == "mobilenetv4"
    assert m.task == "classify"
    assert m.input_size == 224
    assert m.crop_pct == 0.875


def test_filename_detection():
    assert LibreMobileNetV4.detect_size_from_filename("LibreMobileNetV4s-cls.pt") == "s"
    assert LibreMobileNetV4.detect_size_from_filename("LibreMobileNetV4m-cls.pt") == "m"
    assert LibreMobileNetV4.detect_size_from_filename("LibreMobileNetV4l-cls.pt") == "l"
    assert LibreMobileNetV4.detect_task_from_filename("LibreMobileNetV4s-cls.pt") == "classify"


@pytest.mark.parametrize("size,stem", [("s", 32), ("m", 32), ("l", 24)])
def test_detect_size_and_nc(size, stem):
    sd = MobileNetV4(size=size, num_classes=1000).state_dict()
    assert LibreMobileNetV4.can_load(sd) is True
    assert LibreMobileNetV4.detect_size(sd) == size
    assert LibreMobileNetV4.detect_nb_classes(sd) == 1000
    assert int(sd["conv_stem.weight"].shape[0]) == stem


def test_sibling_rejection_bidirectional():
    """MobileNetV4 must not steal detector checkpoints, and vice versa."""
    from libreyolo import LibreYOLOX

    mnv4_sd = MobileNetV4(size="s", num_classes=1000).state_dict()
    yolox_sd = LibreYOLOX(size="s", device="cpu").model.state_dict()

    assert LibreMobileNetV4.can_load(mnv4_sd) is True
    assert LibreMobileNetV4.can_load(yolox_sd) is False
    assert LibreYOLOX.can_load(mnv4_sd) is False


@pytest.mark.parametrize("size,res,nc", [("s", 224, 1000), ("m", 224, 37), ("l", 256, 5)])
def test_forward_shape(size, res, nc):
    net = MobileNetV4(size=size, num_classes=nc).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, res, res))
    assert out.shape == (2, nc)


def test_reset_classifier():
    net = MobileNetV4(size="s", num_classes=1000)
    net.reset_classifier(7)
    assert net.classifier.out_features == 7
    net.eval()  # eval -> BatchNorm uses running stats (batch-1 head is fine)
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 224, 224)).shape == (1, 7)


def test_postprocess_probs():
    logits = torch.randn(1, 1000)
    out = postprocess(logits)
    assert set(out) == {"probs"}
    probs = out["probs"]
    assert probs.shape == (1000,)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    assert int(probs.argmax()) == int(logits.argmax())


# --- Consolidated from test_mobilenetv4_quantize.py ---

import copy

import pytest
import torch



def _net():
    from libreyolo import LibreMobileNetV4

    torch.manual_seed(0)
    net = LibreMobileNetV4(size="s", nb_classes=5, device="cpu").model.eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():  # non-trivial BatchNorm statistics
        for module in net.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                n = module.num_features
                module.running_mean.copy_(torch.randn(n, generator=generator) * 0.1)
                module.running_var.copy_(torch.rand(n, generator=generator) + 0.5)
                module.weight.copy_(torch.rand(n, generator=generator) * 2 + 0.1)
                module.bias.copy_(torch.randn(n, generator=generator) * 0.1)
    return net


def _samples(n=3, size=64):
    generator = torch.Generator().manual_seed(2)
    return [torch.randn(1, 3, size, size, generator=generator) for _ in range(n)]


def test_equalization_is_exact_and_touches_only_linear_stages():
    from libreyolo.models.mobilenetv4.quantize import equalize_residual_streams

    net = _net()
    reference = copy.deepcopy(net)
    samples = _samples()
    stages = equalize_residual_streams(net, samples, alpha=0.5)
    assert stages == [2, 3]  # MobileNetV4-s: stages 0, 1 and 4 are plain convs
    probe = _samples(2)
    with torch.no_grad():
        for x in probe:
            torch.testing.assert_close(net(x), reference(x), rtol=1e-4, atol=1e-4)
    changed = [k for k, v in net.state_dict().items() if not torch.equal(v, reference.state_dict()[k])]
    assert changed and all(k.startswith(("blocks.2", "blocks.3", "blocks.4")) for k in changed)


def test_bound_at_the_largest_value_is_exact_and_adds_a_hardtanh():
    from libreyolo.models.mobilenetv4.quantize import bound_stage_output

    net = _net()
    reference = copy.deepcopy(net)
    samples = _samples()
    bound = bound_stage_output(net, 2, samples, percentile=100.0)
    assert bound > 0
    assert isinstance(list(net.blocks[2])[-1], torch.nn.Hardtanh)
    with torch.no_grad():
        for x in samples:  # the bound is the max over these, so nothing clips
            torch.testing.assert_close(net(x), reference(x), rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError, match="no linear residual stream"):
        bound_stage_output(net, 0, samples, percentile=99.9)
