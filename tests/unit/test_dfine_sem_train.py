"""CPU contracts for D-FINE-seg semantic training (random weights, tiny inputs)."""

import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from libreyolo import LibreDFINE, LibreYOLO
from libreyolo.models.dfine import sem_trainer
from libreyolo.models.dfine.nn import LibreDFINEModel
from libreyolo.models.dfine.sem_loss import DFINESemLoss
from libreyolo.models.dfine.sem_trainer import (
    DFINESemConfig,
    DFINESemTrainDataset,
    DFINESemTrainer,
    MuonWithAuxAdam,
    OneCycleScheduler,
    default_train_imgsz,
)
from libreyolo.utils.serialization import wrap_libreyolo_checkpoint

pytestmark = pytest.mark.unit

NAMES = {0: "left", 1: "right"}


@pytest.fixture(autouse=True)
def _restore_rng():
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def _write_semantic_dataset(root, count=2):
    import yaml
    from PIL import Image

    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "masks" / split).mkdir(parents=True)
        rng = np.random.default_rng(0)
        for i in range(count):
            image = rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)
            mask = np.zeros((64, 128), dtype=np.uint8)
            mask[:, 64:] = 1
            mask[:4] = 255
            Image.fromarray(image).save(root / "images" / split / f"{i}.png")
            Image.fromarray(mask).save(root / "masks" / split / f"{i}.png")
    data = root / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "masks_dir": "masks",
                "ignore_index": 255,
                "names": NAMES,
            }
        )
    )
    return data


def _small_semantic_model(nb_classes=2):
    model = LibreDFINE(
        None, size="n", nb_classes=nb_classes, task="semantic", device="cpu"
    )
    model.input_size = (64, 128)  # the validation canvas; the default is 1024x2048
    return model


def _train_kwargs(tmp_path, **overrides):
    kwargs = {
        "epochs": 1,
        "batch": 2,
        "imgsz": 64,
        "device": "cpu",
        "workers": 0,
        "loggers": [],
        "project": str(tmp_path / "runs"),
        "name": "sem",
    }
    kwargs.update(overrides)
    return kwargs


# -- loss -------------------------------------------------------------------


def _upstream_criterion(logits, aux, target, num_classes, ignore_index=255):
    """D-FINE-seg ``SemSegCriterion.forward`` (Apache-2.0, commit 87169a0)."""
    weight_dict = {"loss_ce": 1, "loss_dice": 1, "loss_aux": 0.4}
    logits = logits.float()
    valid = target != ignore_index
    if not valid.any():
        zero = logits.sum() * 0.0
        losses = {"loss_ce": zero, "loss_dice": zero}
        if aux is not None:
            losses["loss_aux"] = aux.float().sum() * 0.0
    else:
        prob = logits.softmax(1)
        one_hot = F.one_hot(torch.where(valid, target, 0), num_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).to(prob.dtype)
        v = valid.unsqueeze(1).to(prob.dtype)
        prob, one_hot = prob * v, one_hot * v
        inter = (prob * one_hot).sum((0, 2, 3))
        denom = prob.sum((0, 2, 3)) + one_hot.sum((0, 2, 3))
        dice = (2 * inter + 1.0) / (denom + 1.0)
        losses = {
            "loss_ce": F.cross_entropy(
                logits,
                target,
                weight=None,
                ignore_index=ignore_index,
                label_smoothing=0.0,
            ),
            "loss_dice": 1.0 - dice.mean(),
        }
        if aux is not None:
            losses["loss_aux"] = F.cross_entropy(
                aux.float(), target, ignore_index=ignore_index
            )
    return {k: v * weight_dict[k] for k, v in losses.items()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_aux", [True, False])
def test_loss_is_bitwise_equal_to_upstream_criterion(dtype, with_aux):
    gen = torch.Generator().manual_seed(0)
    logits = (torch.randn(2, 19, 32, 48, generator=gen) * 3).to(dtype)
    aux = (torch.randn(2, 19, 32, 48, generator=gen) * 3).to(dtype)
    target = torch.randint(0, 19, (2, 32, 48), generator=gen)
    target[torch.rand(2, 32, 48, generator=gen) < 0.2] = 255
    target[:, :, :4] = 3  # leaves most classes absent from a column band

    reference = _upstream_criterion(logits, aux if with_aux else None, target, 19)
    outputs = {"semantic_logits": logits}
    if with_aux:
        outputs["semantic_logits_aux"] = aux
    ours = DFINESemLoss()(outputs, target)

    assert set(ours) == set(reference) | {"total_loss"}
    for key, value in reference.items():
        assert torch.equal(ours[key], value), key
    assert torch.equal(ours["total_loss"], sum(reference.values()))
    assert ours["total_loss"].dtype == torch.float32


def test_all_ignored_batch_gives_a_connected_zero():
    logits = torch.randn(1, 3, 8, 8, requires_grad=True)
    aux = torch.randn(1, 3, 8, 8, requires_grad=True)
    target = torch.full((1, 8, 8), 255, dtype=torch.long)
    losses = DFINESemLoss()(
        {"semantic_logits": logits, "semantic_logits_aux": aux}, target
    )
    assert losses["total_loss"].item() == 0.0
    losses["total_loss"].backward()
    assert logits.grad is not None and aux.grad is not None
    assert DFINESemLoss().pixel_loss(logits.detach(), target).item() == 0.0


def test_validation_loss_is_the_ce_and_dice_part(tmp_path):
    trainer = DFINESemTrainer(
        model=torch.nn.Identity(),
        wrapper_model=None,
        data="unused.yaml",
        size="n",
        device="cpu",
    )
    logits = torch.randn(2, 4, 16, 16)
    mask = torch.randint(0, 4, (2, 16, 16))
    terms = DFINESemLoss()({"semantic_logits": logits}, mask)
    pixel_loss = trainer.validation_pixel_loss()
    assert torch.equal(pixel_loss(logits, mask), terms["loss_ce"] + terms["loss_dice"])


# -- recipe -----------------------------------------------------------------


@pytest.mark.parametrize(
    "size,lr0,backbone_mult",
    [
        ("n", 8e-4, None),
        ("s", 2.5e-4, None),
        ("m", 1.5e-4, None),
        ("l", 1.6e-4, 1e-5 / 1.6e-4),
        ("x", 2e-4, 2e-6 / 2e-4),
    ],
)
def test_config_defaults_follow_the_upstream_recipe(size, lr0, backbone_mult):
    config = DFINESemConfig(size=size)
    assert config.lr0 == pytest.approx(lr0)
    if backbone_mult is None:
        assert config.backbone_lr_mult is None
    else:
        assert config.backbone_lr_mult == pytest.approx(backbone_mult)
    assert (config.optimizer, config.scheduler) == ("auto", "onecycle")
    assert config.weight_decay == 1.25e-4
    assert (config.epochs, config.batch, config.no_aug_epochs) == (55, -1, 5)
    assert (config.ema_decay, config.clip_max_norm, config.amp_dtype) == (
        0.9998,
        0.1,
        "bfloat16",
    )
    assert (config.flip_prob, config.degrees, config.hsv_prob) == (0.3, 10.0, 0.0)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"mosaic_prob": 0.5}, "mosaic"),
        ({"mixup_prob": 0.1}, "mosaic or mixup"),
        ({"scheduler": "cos"}, "onecycle"),
        ({"optimizer": "SGD"}, "adamw"),
        ({"imgsz": 100}, "multiple of 32"),
        ({"multi_scale": True}, "multi-scale"),
        ({"warmup_epochs": 60}, "warmup_epochs"),
    ],
)
def test_config_rejects_settings_outside_the_recipe(overrides, error):
    with pytest.raises(ValueError, match=error):
        DFINESemConfig(size="n", **overrides)


def test_default_train_input_is_the_whole_canvas():
    assert default_train_imgsz((1024, 2048)) == (1024, 2048)
    assert default_train_imgsz((512, 512)) == 512


@pytest.mark.parametrize(
    "steps_per_epoch,epochs,pct_start", [(7, 3, 0.1), (50, 4, 0.1), (13, 5, 0.3)]
)
def test_onecycle_matches_torch(steps_per_epoch, epochs, pct_start):
    peak = 1.6e-3
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=peak)
    reference = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=peak,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=pct_start,
        cycle_momentum=False,
    )
    ours = OneCycleScheduler(peak, steps_per_epoch, epochs, pct_start=pct_start)
    for step in range(epochs * steps_per_epoch + 1):
        if step:
            optimizer.step()
            reference.step()
        expected = optimizer.param_groups[0]["lr"]
        assert ours.update_lr(step) == pytest.approx(expected, rel=1e-12, abs=0)


def _optimizer(size, **config):
    torch.manual_seed(0)
    model = LibreDFINEModel(
        size, nb_classes=2, eval_spatial_size=(64, 128), semantic=True
    )
    trainer = DFINESemTrainer(
        model=model,
        wrapper_model=None,
        data="unused.yaml",
        size=size,
        num_classes=2,
        device="cpu",
        **config,
    )
    trainer._unfreeze_stem()
    return model, trainer, trainer._setup_optimizer()


def test_muon_path_groups_and_lr_multipliers():
    model, trainer, optimizer = _optimizer("n")
    assert isinstance(optimizer, MuonWithAuxAdam)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert list(groups) == [
        "backbone",
        "backbone_norm",
        "encdec_norm_bias",
        "rest",
        "muon",
    ]
    # Upstream max_lr list: [2 * base * 5] * 4 + [2 * base * 10].
    assert [groups[k]["lr_mult"] for k in groups] == [5.0, 5.0, 5.0, 5.0, 10.0]
    assert [groups[k]["weight_decay"] for k in groups] == [
        1.25e-4,
        0.0,
        0.0,
        1.25e-4,
        1.25e-4,
    ]
    assert all(groups[k].get("aux_optimizer") == "adan" for k in list(groups)[:4])
    assert groups["muon"]["use_muon"] and groups["muon"]["momentum"] == 0.95

    names = {id(p): n for n, p in model.named_parameters()}
    muon_names = [names[id(p)] for p in groups["muon"]["params"]]
    assert muon_names and all(
        n.startswith("encoder.") and n.endswith("weight") for n in muon_names
    )
    assert all(p.ndim == 2 for p in groups["muon"]["params"])
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    stem = [p for n, p in model.named_parameters() if n.startswith("backbone.stem.")]
    assert stem and all(id(p) in grouped for p in stem)
    assert len(grouped) == sum(1 for _ in model.parameters())

    trainer.optimizer = optimizer
    trainer._set_optimizer_lr(1e-3)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx(
        [5e-3, 5e-3, 5e-3, 5e-3, 1e-2]
    )


def test_large_sizes_keep_the_backbone_on_adamw_at_its_own_lr():
    _, _, optimizer = _optimizer("l")
    groups = {group["name"]: group for group in optimizer.param_groups}
    backbone = groups["backbone"]  # l/x norms are frozen: no backbone_norm group
    assert "backbone_norm" not in groups
    assert backbone.get("aux_optimizer") is None and not backbone["use_muon"]
    assert backbone["betas"] == (0.9, 0.999)
    assert backbone["lr_mult"] == pytest.approx(1e-5 / 1.6e-4)
    assert (
        groups["rest"]["aux_optimizer"] == "adan" and groups["rest"]["lr_mult"] == 5.0
    )


def test_adamw_path_matches_upstream_use_muon_false():
    _, _, optimizer = _optimizer("n", optimizer="adamw")
    assert type(optimizer) is torch.optim.AdamW
    assert {g["name"]: g["lr_mult"] for g in optimizer.param_groups} == {
        "backbone": 1.0,
        "backbone_norm": 1.0,
        "encdec_norm_bias": 1.0,
        "rest": 1.0,
    }
    _, _, optimizer = _optimizer("n", optimizer="adamw", backbone_lr_mult=0.25)
    assert {g["name"]: g["lr_mult"] for g in optimizer.param_groups}["backbone"] == 0.25


def test_adan_first_step_is_a_sign_step_with_decoupled_decay():
    param = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    optimizer = MuonWithAuxAdam(
        [
            {
                "params": [param],
                "lr": 0.1,
                "weight_decay": 0.5,
                "aux_optimizer": "adan",
                "betas": (0.98, 0.92, 0.99),
                "eps": 1e-8,
            }
        ]
    )
    grad = torch.tensor([0.5, -0.25, 2.0])
    param.grad = grad.clone()
    optimizer.step()
    # Step 1: no gradient difference, so the update is lr * g / (|g| + eps).
    expected = (torch.tensor([1.0, -2.0, 3.0]) - 0.1 * grad / (grad.abs() + 1e-8)) / (
        1 + 0.1 * 0.5
    )
    torch.testing.assert_close(param.detach(), expected, rtol=1e-6, atol=1e-7)


def test_muon_step_orthogonalizes_the_update():
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.zeros(8, 4))
    optimizer = MuonWithAuxAdam([{"params": [param], "lr": 1.0, "use_muon": True}])
    param.grad = torch.randn(8, 4)
    optimizer.step()
    # -update / sqrt(rows / cols) has singular values near one.
    singular = torch.linalg.svdvals(-param.detach() / 2**0.5)
    assert torch.all((singular > 0.5) & (singular < 1.5))


# -- training sampler ----------------------------------------------------------


def _sampler(data, **overrides):
    from libreyolo.data.semantic_dataset import resolve_semantic_data

    kwargs = {
        "imgsz": (64, 128),
        "resize_hw": (64, 128),
        "jitter_prob": 0.0,
        "flip_prob": 0.0,
        "degrees": 0.0,
    }
    kwargs.update(overrides)
    return DFINESemTrainDataset(resolve_semantic_data(str(data)), **kwargs)


def _source(data, index=0):
    from PIL import Image

    root = data.parent
    image = np.array(
        Image.open(root / "images" / "train" / f"{index}.png").convert("RGB")
    )
    mask = np.array(Image.open(root / "masks" / "train" / f"{index}.png")).astype(
        np.int64
    )
    return image, mask


def test_sampler_without_jitter_returns_the_stretched_frame(tmp_path):
    data = _write_semantic_dataset(tmp_path)
    image, mask = _source(data)
    img, target, info, _ = _sampler(data)[0]
    assert tuple(img.shape) == (3, 64, 128) and tuple(target.shape) == (64, 128)
    assert torch.equal(img, torch.from_numpy(image).permute(2, 0, 1).float() / 255)
    assert torch.equal(target, torch.from_numpy(mask))
    assert info["resize_mode"] == "stretch" and info["ratio"] == 1.0

    flipped, flipped_mask, _, _ = _sampler(data, flip_prob=1.0)[0]
    assert torch.equal(flipped, img.flip(-1)) and torch.equal(
        flipped_mask, target.flip(-1)
    )


def test_sampler_square_crop_is_a_native_scale_window(tmp_path):
    random.seed(0)
    data = _write_semantic_dataset(tmp_path)
    image, mask = _source(data)
    img, target, _, _ = _sampler(data, imgsz=64)[0]
    assert tuple(img.shape) == (3, 64, 64)
    source = torch.from_numpy(image).permute(2, 0, 1).float() / 255
    assert any(
        torch.equal(img, source[:, :, left : left + 64])
        and torch.equal(target, torch.from_numpy(mask)[:, left : left + 64])
        for left in range(65)
    )


def test_sampler_zoom_out_pads_with_grey_and_ignore(tmp_path):
    random.seed(0)
    data = _write_semantic_dataset(tmp_path)
    sampler = _sampler(data, imgsz=64, jitter_prob=1.0, scale_jitter=(0.5, 0.5))
    img, target, info, _ = sampler[0]
    assert info["ratio"] == 0.5
    # The 64x128 frame shrinks to 32x64 (2 ignored rows) inside a 64x64 crop:
    # 32 padded rows, grey in the image and ignored in the mask.
    assert int((target != 255).sum()) == 30 * 64
    grey_rows = (img == 114 / 255).all(dim=0).all(dim=1)
    assert int(grey_rows.sum()) == 32
    assert torch.all(target[grey_rows] == 255)

    sampler.close_strong_aug()
    assert sampler.jitter_prob == 0.0


def test_sampler_rotation_fills_corners_with_ignore(tmp_path):
    random.seed(0)
    data = _write_semantic_dataset(tmp_path)
    _img, target, _, _ = _sampler(data, degrees=10.0, rotation_prob=1.0)[0]
    _, mask = _source(data)
    corner_rows = slice(4, 64)  # below the ignored band of the source mask
    assert int((target[corner_rows] == 255).sum()) > 0
    assert int((torch.from_numpy(mask)[corner_rows] == 255).sum()) == 0
    assert set(torch.unique(target).tolist()) <= {0, 1, 255}


# -- training ---------------------------------------------------------------


def test_short_training_run_writes_semantic_checkpoints_that_reload(tmp_path):
    data = _write_semantic_dataset(tmp_path)
    model = _small_semantic_model()
    results = model.train(data=str(data), **_train_kwargs(tmp_path))

    best = results["best_checkpoint"] or results["last_checkpoint"]
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    assert checkpoint["model_family"] == "dfine" and checkpoint["task"] == "semantic"
    assert checkpoint["nc"] == 2 and checkpoint["names"] == NAMES
    # The whole-frame canvas, plus the square training crop.
    assert (checkpoint["imgsz"], checkpoint["imgsz_h"], checkpoint["imgsz_w"]) == (
        128,
        64,
        128,
    )
    assert (checkpoint["train_imgsz_h"], checkpoint["train_imgsz_w"]) == (64, 64)
    assert checkpoint["best_metric_key"] == "metrics/mIoU"
    config = checkpoint["config"]
    assert (config["optimizer"], config["scheduler"], config["lr0"]) == (
        "auto",
        "onecycle",
        8e-4,
    )
    assert len(checkpoint["optimizer"]["param_groups"]) == 5

    loaded = LibreYOLO(str(best), device="cpu")
    assert isinstance(loaded, LibreDFINE) and loaded.task == "semantic"
    assert loaded.nb_classes == 2 and loaded.names == NAMES
    assert loaded.input_size == (64, 128)  # the saved canvas, not 1024x2048
    image = np.random.default_rng(1).integers(0, 255, (48, 80, 3), dtype=np.uint8)
    mask = loaded.predict(image, imgsz=(64, 128))[0].semantic_mask.data
    assert tuple(mask.shape) == (48, 80) and int(mask.max()) < 2


def test_class_rebuild_keeps_the_stem_trainable(tmp_path):
    data = _write_semantic_dataset(tmp_path)
    model = LibreDFINE(None, size="n", task="semantic", device="cpu")  # 19 classes
    model.input_size = (64, 128)
    stem = [
        n for n, p in model.model.named_parameters() if n.startswith("backbone.stem.")
    ]
    assert stem and not any(
        p.requires_grad for n, p in model.model.named_parameters() if n in stem
    )
    trainer = DFINESemTrainer(
        model=model.model,
        wrapper_model=model,
        data=str(data),
        size="n",
        num_classes=model.nb_classes,
        **_train_kwargs(tmp_path),
    )
    trainer.setup()
    assert model.nb_classes == 2 and trainer.model is model.model
    params = dict(model.model.named_parameters())
    assert all(params[n].requires_grad for n in stem)
    grouped = {
        id(p) for group in trainer.optimizer.param_groups for p in group["params"]
    }
    assert all(id(params[n]) in grouped for n in stem)


def test_class_rebuild_keeps_sync_batchnorm(tmp_path):
    data = _write_semantic_dataset(tmp_path)
    model = LibreDFINE(None, size="n", task="semantic", device="cpu")  # 19 classes
    model.input_size = (64, 128)
    trainer = DFINESemTrainer(
        model=model.model,
        wrapper_model=model,
        data=str(data),
        size="n",
        num_classes=model.nb_classes,
        **_train_kwargs(tmp_path, sync_bn=True),
    )
    # A DDP run: setup() converted the 19-class network, then the dataset's
    # 2 classes replace it.
    trainer.is_distributed = True
    trainer.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(trainer.model)
    trainer._setup_semantic_data()
    assert model.nb_classes == 2 and trainer.model is model.model
    norms = [
        m
        for m in trainer.model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    assert norms and all(isinstance(m, torch.nn.SyncBatchNorm) for m in norms)


def test_default_training_runs_on_the_whole_frame(tmp_path):
    data = _write_semantic_dataset(tmp_path)
    model = _small_semantic_model()
    kwargs = _train_kwargs(tmp_path, eval_interval=0)
    del kwargs["imgsz"]  # the default is the whole canvas, as upstream trains
    results = model.train(data=str(data), **kwargs)
    checkpoint = torch.load(
        results["last_checkpoint"], map_location="cpu", weights_only=False
    )
    assert (checkpoint["train_imgsz_h"], checkpoint["train_imgsz_w"]) == (64, 128)
    assert tuple(checkpoint["config"]["imgsz"]) == (64, 128)


def test_resume_restores_the_run_and_its_canvas(tmp_path):
    data = _write_semantic_dataset(tmp_path, count=1)
    model = _small_semantic_model()
    common = _train_kwargs(tmp_path, batch=1)
    model.train(data=str(data), **{**common, "epochs": 2, "patience": 0})
    last = tmp_path / "runs" / "sem" / "weights" / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    assert checkpoint["optimizer"]["state"]  # Muon / Adan buffers are saved
    checkpoint["epoch"] = 0  # pretend the run stopped after its first epoch
    torch.save(checkpoint, last)

    resumed = LibreYOLO(str(last), device="cpu")
    results = resumed.train(resume=True, exist_ok=True, loggers=[])
    # The saved two-epoch run continues with its second epoch, on its canvas.
    assert len(results["epoch_losses"]) == 1
    assert resumed.input_size == (64, 128)


def test_train_rejects_unknown_arguments_and_other_pretrained_values(monkeypatch):
    captured = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            captured.clear()
            captured.update(kwargs)

        def train(self):
            return {}

    monkeypatch.setattr(sem_trainer, "DFINESemTrainer", _FakeTrainer)
    model = _small_semantic_model()
    model._training_from_scratch = False

    model.train(data="data.yaml", pretrained=True)
    assert "pretrained" not in captured
    assert model._training_from_scratch is False
    # Recipe defaults: None arguments are left to DFINESemConfig, the input
    # is the whole canvas.
    assert captured["imgsz"] == (64, 128)
    assert "epochs" not in captured and "lr0" not in captured

    loaded = model.model
    model.train(data="data.yaml", pretrained=False)
    assert captured["model"] is not loaded
    assert model._training_from_scratch is True

    with pytest.raises(ValueError, match="pretrained=True"):
        model.train(data="data.yaml", pretrained="other.pt")
    with pytest.raises(TypeError, match="no_such_option"):
        model.train(data="data.yaml", no_such_option=1)


def test_semantic_train_applies_the_seed(monkeypatch):
    # BaseTrainer seeds distributed runs only; train() seeds this one.
    draws = []

    class _FakeTrainer:
        def __init__(self, **kwargs):
            draws.append((random.random(), np.random.rand(), torch.rand(1).item()))

        def train(self):
            return {}

    monkeypatch.setattr(sem_trainer, "DFINESemTrainer", _FakeTrainer)
    model = _small_semantic_model()
    for disturb in (1, 2):
        random.seed(disturb)
        torch.rand(disturb)
        model.train(data="data.yaml", seed=123)
    assert draws[0] == draws[1]


# -- CLI --------------------------------------------------------------------


def _semantic_checkpoint(nb_classes=2):
    torch.manual_seed(0)
    network = LibreDFINEModel(
        "n", nb_classes=nb_classes, eval_spatial_size=(64, 128), semantic=True
    )
    return wrap_libreyolo_checkpoint(
        network.state_dict(),
        model_family="dfine",
        size="n",
        task="semantic",
        nc=nb_classes,
        names=NAMES if nb_classes == 2 else None,
        imgsz=128,
        imgsz_h=64,
        imgsz_w=128,
    )


def test_cli_semantic_train_model_downloads_and_transfers(tmp_path, monkeypatch):
    from libreyolo.cli.commands import train as train_mod

    torch.manual_seed(0)
    detect = LibreDFINEModel("n", nb_classes=80, eval_spatial_size=(640, 640))
    checkpoints = {
        "LibreDFINEn-sem.pt": _semantic_checkpoint(),
        "LibreDFINEn.pt": wrap_libreyolo_checkpoint(
            detect.state_dict(), model_family="dfine", size="n", task="detect", nc=80
        ),
    }

    def fake_download(path, size):
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoints[Path(path).name], path)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("libreyolo.utils.download.download_weights", fake_download)

    semantic = train_mod._create_explicit_task_train_model(
        family="dfine",
        model_path="LibreDFINEn-sem.pt",
        task="semantic",
        resume=False,
        device="cpu",
    )
    assert semantic.task == "semantic" and semantic.nb_classes == 2
    transferred = train_mod._create_explicit_task_train_model(
        family="dfine",
        model_path="LibreDFINEn.pt",
        task="semantic",
        resume=False,
        device="cpu",
    )
    assert transferred.task == "semantic"
    state = transferred.model.state_dict()
    for key, value in detect.state_dict().items():
        if key.startswith(("backbone.", "encoder.")):
            assert torch.equal(state[key], value), key


def test_cli_leaves_the_semantic_recipe_to_train():
    from libreyolo.cli.config import (
        apply_family_defaults,
        build_family_train_kwargs,
        get_train_config_class,
    )

    assert get_train_config_class("dfine", "semantic") is DFINESemConfig
    assert LibreDFINE.train_config_for_task("semantic") is DFINESemConfig
    # Typer defaults of a detection run: the CLI previews the semantic recipe
    # but forwards only what the user set, so train() resolves the per-size
    # LR and the whole canvas.
    params = {
        "epochs": 300,
        "batch": 16,
        "imgsz": 640,
        "lr0": 0.01,
        "scheduler": "flat_cosine",
        "flip_prob": 0.5,
        "mosaic": 0.0,
    }
    shown = apply_family_defaults(
        params, "dfine", "train", user_provided={"batch"}, task="semantic"
    )
    assert (shown["epochs"], shown["scheduler"], shown["batch"]) == (
        55,
        "onecycle",
        16,
    )
    assert build_family_train_kwargs(
        shown, "dfine", user_provided={"batch"}, task="semantic"
    ) == {"batch": 16}
    # Detection keeps forwarding its resolved defaults.
    assert (
        build_family_train_kwargs(
            params, "dfine", user_provided={"batch"}, task="detect"
        )["epochs"]
        == 300
    )


def test_cli_train_task_semantic_runs(tmp_path, monkeypatch):
    import typer
    from typer.testing import CliRunner

    from libreyolo.cli.commands.train import train_cmd
    from libreyolo.cli.parsing import KeyValueCommand

    # A small canvas keeps CPU validation fast.
    monkeypatch.setitem(LibreDFINE.TASK_INPUT_SIZES["semantic"], "n", (64, 128))
    data = _write_semantic_dataset(tmp_path)
    weights = tmp_path / "LibreDFINEn-sem.pt"
    torch.save(_semantic_checkpoint(), weights)

    app = typer.Typer()
    app.command("train", cls=KeyValueCommand)(train_cmd)
    result = CliRunner().invoke(
        app,
        [
            f"model={weights}",
            "task=semantic",
            f"data={data}",
            "epochs=1",
            "batch=2",
            "imgsz=64",
            "device=cpu",
            "workers=0",
            f"project={tmp_path / 'runs'}",
            "name=cli",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "  mIoU: " in result.output and "mAP50" not in result.output
    best = tmp_path / "runs" / "cli" / "weights" / "best.pt"
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    assert checkpoint["task"] == "semantic" and checkpoint["nc"] == 2
    assert (checkpoint["imgsz_h"], checkpoint["imgsz_w"]) == (64, 128)
    assert (checkpoint["train_imgsz_h"], checkpoint["train_imgsz_w"]) == (64, 64)
