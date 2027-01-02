"""``train(imgsz=...)`` on the semantic families with a separate training crop (#1148)."""

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo import LibreDDRNet, LibrePPLiteSeg, LibreUNet
from libreyolo.cli.config import build_family_train_kwargs
from libreyolo.models.unet.nn import SIZE_CONFIGS

pytestmark = pytest.mark.unit

NATIVE, CROP = (64, 128), (64, 64)


@pytest.fixture
def tiny_unet(monkeypatch):
    config = {**SIZE_CONFIGS["s"], "base_channels": 4, "imgsz": NATIVE, "train_crop": CROP}
    monkeypatch.setitem(SIZE_CONFIGS, "s", config)
    monkeypatch.setitem(LibreUNet.INPUT_SIZES, "s", NATIVE)


@pytest.fixture
def train_options(tmp_path):
    for split in ("train", "val"):
        for kind in ("images", "masks"):
            (tmp_path / kind / split).mkdir(parents=True)
        for i in range(2):
            pixels = np.random.default_rng(i).integers(0, 256, (48, 48, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / "images" / split / f"{i}.png")
            Image.fromarray(pixels[..., 0] // 128).save(tmp_path / "masks" / split / f"{i}.png")
    data = tmp_path / "data.yaml"
    data.write_text("train: images/train\nval: images/val\nmasks_dir: masks\nnames: [a, b]\n")
    return dict(
        data=str(data), batch=2, device="cpu", workers=0, loggers=[], warmup_epochs=0, project=str(tmp_path / "runs")
    )


@pytest.fixture
def validated_at(monkeypatch):
    from libreyolo.validation import SemanticValidator

    sizes, run = [], SemanticValidator.run
    monkeypatch.setattr(SemanticValidator, "run", lambda self: sizes.append(self.config.imgsz) or run(self))
    return sizes


@pytest.mark.parametrize("imgsz,trained,canvas", [(None, CROP, NATIVE), (32, (32, 32), (32, 32))])
def test_unet_trains_validates_and_reloads_at_imgsz(
    tiny_unet, train_options, validated_at, tmp_path, imgsz, trained, canvas
):
    model = LibreUNet(nb_classes=2, device="cpu")
    last = model.train(epochs=1, imgsz=imgsz, **train_options)["last_checkpoint"]

    saved = torch.load(last, weights_only=True)
    assert (saved["imgsz_h"], saved["imgsz_w"]) == canvas
    assert (saved["train_imgsz_h"], saved["train_imgsz_w"]) == trained
    copy = model.save(str(tmp_path / "copy.pt"))
    for path in (last, copy):
        loaded = LibreUNet(path, device="cpu")
        assert loaded.input_size == canvas
        assert loaded.semantic_train_imgsz == trained

    # A resume keeps both sizes, also from a model that never saw the checkpoint
    LibreUNet(nb_classes=2, device="cpu").train(
        epochs=2, resume=last, **{k: v for k, v in train_options.items() if k != "project"}
    )
    assert validated_at == [canvas, canvas]
    resumed = torch.load(last, weights_only=True)
    assert (resumed["imgsz_h"], resumed["imgsz_w"]) == canvas
    assert (resumed["train_imgsz_h"], resumed["train_imgsz_w"]) == trained

    # Unless the resume asks for another one
    LibreUNet(last, device="cpu").train(epochs=3, resume=True, imgsz=48, **train_options)
    assert validated_at[-1] == (48, 48)


@pytest.mark.parametrize("legacy,requested", [(False, CROP), (True, (48, 48))])
def test_resume_honors_explicit_imgsz(tiny_unet, train_options, validated_at, legacy, requested):
    last = LibreUNet(nb_classes=2, device="cpu").train(epochs=1, **train_options)["last_checkpoint"]
    if legacy:
        checkpoint = torch.load(last, weights_only=True)
        del checkpoint["train_imgsz_h"], checkpoint["train_imgsz_w"]
        torch.save(checkpoint, last)

    result = LibreUNet(last, device="cpu").train(epochs=2, resume=True, imgsz=requested, **train_options)
    assert validated_at == [NATIVE, requested]
    assert LibreUNet(result["last_checkpoint"], device="cpu").input_size == requested


@pytest.mark.parametrize(
    "cls,size,module,crop",
    [
        (LibreDDRNet, "s", "ddrnet.trainer.DDRNetTrainer", (1024, 1024)),
        (LibrePPLiteSeg, "t75", "ppliteseg.trainer.PPLiteSegTrainer", (768, 768)),
    ],
)
def test_imgsz_sets_the_canvas(monkeypatch, tmp_path, cls, size, module, crop):
    sizes = []

    class Trainer:
        def __init__(self, wrapper_model, imgsz, **kwargs):
            sizes.append((imgsz, wrapper_model.semantic_val_imgsz))

        def train(self):
            return {}

    monkeypatch.setattr(f"libreyolo.models.{module}", Trainer)
    model = cls(size=size, device="cpu")
    model._imagenet_init_pending = False
    native = model.input_size
    model.train(data="unused.yaml")
    model.train(data="unused.yaml", imgsz=512)
    loaded = cls(model.save(str(tmp_path / "copy.pt")), size=size, device="cpu")
    loaded.train(data="unused.yaml")

    assert sizes == [(crop, native), ((512, 512), (512, 512)), ((512, 512), (512, 512))]
    workers = cls(size=size, device="cpu")
    workers._load_weights(loaded._ddp_bootstrap_checkpoint(loaded.model.state_dict()))
    assert workers.input_size == (512, 512)


@pytest.mark.parametrize("family", ["unet", "ddrnet", "ppliteseg"])
def test_cli_passes_imgsz_only_when_given(family):
    params = {"imgsz": (512, 1024), "epochs": 3}
    assert build_family_train_kwargs(params, family, user_provided={"epochs"}) == {"epochs": 3}
    assert build_family_train_kwargs(params, family, user_provided={"imgsz"}) == {"imgsz": (512, 1024)}
