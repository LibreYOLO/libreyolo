"""No checkpoint load runs code from the file (issue #1088).

A pickle can carry instructions that call any importable function while the
file is opened. Every place LibreYOLO opens a ``.pt`` file must refuse that,
including the model-family classes, training resume and the backbone loaders.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import pickle
import warnings
from pathlib import Path, PurePosixPath

import pytest
import torch

from libreyolo.utils import serialization
from libreyolo.utils.serialization import CheckpointLoadError, load_untrusted_torch_file

pytestmark = pytest.mark.unit

LIBREYOLO_ROOT = Path(__file__).resolve().parents[2] / "libreyolo"


class _Gadget:
    """Unpickling this calls ``open(marker, "w")``: creates the marker file."""

    def __init__(self, marker: Path):
        self.marker = str(marker)

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _poisoned(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "code-ran"
    path = tmp_path / "evil.pt"
    torch.save({"model": {"w": torch.zeros(1)}, "payload": _Gadget(marker)}, path)
    assert not marker.exists()
    return path, marker


def _refused(exc: BaseException) -> bool:
    while exc is not None:
        if isinstance(exc, (CheckpointLoadError, pickle.UnpicklingError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


# The loader itself


def test_loader_refuses_code_and_names_the_file(tmp_path):
    path, marker = _poisoned(tmp_path)
    with pytest.raises(CheckpointLoadError) as info:
        load_untrusted_torch_file(path, context="test weights")
    assert not marker.exists()
    assert str(path) in str(info.value)
    assert isinstance(info.value, pickle.UnpicklingError)


def test_loader_accepts_namespace_and_paths(tmp_path):
    path = tmp_path / "ok.pt"
    blob = {
        "model": {"w": torch.ones(2)},
        "args": argparse.Namespace(resolution=560, lr=1e-4),
        "config": {"project": Path("runs"), "pure": PurePosixPath("a/b")},
    }
    torch.save(blob, path)
    loaded = load_untrusted_torch_file(path)
    assert loaded["args"].resolution == 560
    assert loaded["config"]["project"] == Path("runs")
    assert torch.equal(loaded["model"]["w"], torch.ones(2))


def test_types_are_scoped_by_hand_without_a_scoped_context(monkeypatch):
    """torch 2.4 has no ``safe_globals`` context: the loader scopes by hand."""
    registry = [dict]
    seen = {}

    class Serialization:
        get_safe_globals = staticmethod(lambda: registry)
        add_safe_globals = staticmethod(lambda entries: registry.extend(entries))

    def fake_load(path, **kwargs):
        seen.update(kwargs, registered=list(registry))
        registry.append(frozenset)  # another thread registers a type meanwhile
        return {"ok": True}

    monkeypatch.setattr(serialization.torch, "serialization", Serialization)
    monkeypatch.setattr(serialization.torch, "load", fake_load)
    monkeypatch.setattr(serialization, "_torch_version", lambda: (2, 4))
    monkeypatch.setattr(serialization, "_supports_weights_only", lambda: True)
    monkeypatch.setattr(serialization, "_warned_vulnerable_torch", True)
    assert load_untrusted_torch_file("model.pt", safe_globals=(set,)) == {"ok": True}
    assert seen["weights_only"] is True
    assert seen["registered"] == [dict, set]
    # The caller's extra type is taken out; everything else is left alone.
    assert registry == [dict, frozenset]


def test_ordinary_load_never_touches_pytorchs_safe_types(tmp_path, monkeypatch):
    path = tmp_path / "tensors.pt"
    torch.save({"model": {"w": torch.zeros(2)}, "epoch": 3}, path)

    def fail(*args, **kwargs):
        raise AssertionError("an ordinary load registered a safe type")

    monkeypatch.setattr(torch.serialization, "add_safe_globals", fail)
    if hasattr(torch.serialization, "safe_globals"):
        monkeypatch.setattr(torch.serialization, "safe_globals", fail)
    assert load_untrusted_torch_file(path)["epoch"] == 3


def test_loader_leaves_pytorchs_safe_types_as_it_found_them(tmp_path):
    path = tmp_path / "ok.pt"
    torch.save({"args": argparse.Namespace(a=1), "path": Path("x")}, path)
    registry = torch.serialization
    original = list(registry.get_safe_globals())
    try:
        load_untrusted_torch_file(path)
        # Nothing is left behind for the host's own torch.load calls...
        assert sorted(map(repr, registry.get_safe_globals())) == sorted(
            map(repr, original)
        )
        # ...and a type the host registered itself is still registered.
        if argparse.Namespace not in original:
            registry.add_safe_globals([argparse.Namespace])
        load_untrusted_torch_file(path)
        assert argparse.Namespace in registry.get_safe_globals()
    finally:
        registry.clear_safe_globals()
        registry.add_safe_globals(original)


def test_forked_child_gets_its_own_load_lock(monkeypatch):
    inherited = serialization._LOAD_LOCK
    monkeypatch.setattr(serialization, "_LOAD_LOCK", inherited)
    serialization._reset_load_lock()
    assert serialization._LOAD_LOCK is not inherited


def test_missing_file_is_reported_as_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_untrusted_torch_file(tmp_path / "weights_only_missing.pt")


def test_non_checkpoint_file_gets_no_allowlist_advice(tmp_path):
    path = tmp_path / "pointer.pt"
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\n")
    with pytest.raises(CheckpointLoadError) as info:
        load_untrusted_torch_file(path)
    assert "Git LFS pointer" in str(info.value)
    assert "add_safe_globals([...])" not in str(info.value).split("PyTorch said")[0]


@pytest.mark.parametrize(
    "version, warns",
    [
        ((2, 4), True),
        ((2, 9), True),
        ((2, 10), False),
        ((2, 14), True),
        ((2, 15), False),
    ],
)
def test_vulnerable_pytorch_is_named_once(monkeypatch, version, warns):
    monkeypatch.setattr(serialization, "_warned_vulnerable_torch", False)
    monkeypatch.setattr(serialization, "_torch_version", lambda: version)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        serialization._warn_if_torch_is_vulnerable()
        serialization._warn_if_torch_is_vulnerable()
    assert len(caught) == (1 if warns else 0)


def test_every_load_checks_the_pytorch_version(tmp_path, monkeypatch):
    path = tmp_path / "ok.pt"
    torch.save({"w": torch.zeros(1)}, path)
    checks = []
    monkeypatch.setattr(
        serialization, "_warn_if_torch_is_vulnerable", lambda: checks.append(1)
    )
    load_untrusted_torch_file(path)
    assert checks == [1]


def test_numpy_hyperparameters_are_saved_as_plain_numbers(tmp_path):
    import numpy as np

    from libreyolo.models.mobilenetv4.config import MobileNetV4Config
    from libreyolo.training.config import TrainConfig

    # MobileNetV4Config has its own __post_init__: the entry point is shared.
    for cls in (TrainConfig, MobileNetV4Config):
        config = cls.from_kwargs(
            lr0=np.float64(0.001),
            epochs=np.int64(3),
            mosaic_scale=(np.float64(0.1), np.float64(2.0)),
        )
        assert type(config.lr0) is float and type(config.epochs) is int
        assert all(type(v) is float for v in config.mosaic_scale)
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=config.lr0)
        path = tmp_path / f"{cls.__name__}.pt"
        torch.save(
            {"config": config.to_dict(), "optimizer": optimizer.state_dict()}, path
        )
        assert load_untrusted_torch_file(path)["config"]["lr0"] == 0.001


def test_numpy_arrays_and_namedtuples_as_hyperparameters(tmp_path):
    import collections

    import numpy as np

    from libreyolo.models.rtdetr.config import RTDETRConfig
    from libreyolo.training.config import TrainConfig

    # An object array keeps NumPy numbers inside ``tolist()``.
    betas = np.array([np.float64(0.9), np.float64(0.999)], dtype=object)
    config = RTDETRConfig.from_kwargs(lr0=np.array(1e-3), betas=betas)
    assert type(config.lr0) is float and config.betas == [0.9, 0.999]
    assert all(type(beta) is float for beta in config.betas)
    optimizer = torch.optim.AdamW(
        [torch.nn.Parameter(torch.zeros(1))], lr=config.lr0, betas=config.betas
    )
    path = tmp_path / "arrays.pt"
    torch.save({"config": config.to_dict(), "optimizer": optimizer.state_dict()}, path)
    load_untrusted_torch_file(path)

    # Tuple and list subclasses come back as the plain type, so the optimizer
    # state never carries a user class.
    Scale = collections.namedtuple("Scale", ["low", "high"])
    config = TrainConfig.from_kwargs(mosaic_scale=Scale(np.float64(0.1), 2.0))
    assert config.mosaic_scale == (0.1, 2.0) and type(config.mosaic_scale) is tuple
    assert config.to_dict()["mosaic_scale"] == [0.1, 2.0]


def test_string_subclasses_and_enums_are_saved_as_plain_values(tmp_path):
    import enum

    from libreyolo.training.config import TrainConfig

    class Optimizer(str, enum.Enum):
        SGD = "sgd"

    class Momentum(float, enum.Enum):
        HIGH = 0.9

    class Rate(float):
        pass

    # ``torch.__version__`` is a ``str`` subclass (``TorchVersion``).
    config = TrainConfig.from_kwargs(
        name=torch.__version__,
        optimizer=Optimizer.SGD,
        momentum=Momentum.HIGH,
        lr0=Rate(0.01),
    )
    # Numbers are plain from the start, so the optimizer state is too.
    assert type(config.momentum) is float and type(config.lr0) is float
    optimizer = torch.optim.SGD(
        [torch.nn.Parameter(torch.zeros(1))], lr=config.lr0, momentum=config.momentum
    )
    saved = config.to_dict()
    assert type(saved["name"]) is str and saved["name"] == str(torch.__version__)
    assert type(saved["optimizer"]) is str and saved["optimizer"] == "sgd"
    path = tmp_path / "config.pt"
    torch.save({"config": saved, "optimizer": optimizer.state_dict()}, path)
    assert load_untrusted_torch_file(path)["config"]["name"] == saved["name"]


def test_config_values_changed_after_creation_are_still_saved_plain(tmp_path):
    import numpy as np

    from libreyolo.training.config import TrainConfig

    config = TrainConfig.from_kwargs(freeze=range(2))
    config.lr0 = np.float32(0.5)
    config.mosaic_scale = np.array([0.1, 2.0])
    config.project = Path("runs/x")
    saved = config.to_dict()
    assert saved["freeze"] == [0, 1]
    assert saved["lr0"] == 0.5 and type(saved["lr0"]) is float
    assert saved["mosaic_scale"] == [0.1, 2.0]
    assert saved["project"] == str(Path("runs/x"))
    path = tmp_path / "config.pt"
    torch.save({"config": saved}, path)
    assert load_untrusted_torch_file(path)["config"] == saved


def test_trusted_loader_is_gone():
    assert not hasattr(serialization, "load_trusted_torch_file")


def test_train_config_saves_paths_as_text():
    from libreyolo.training.config import TrainConfig

    config = TrainConfig.from_kwargs(project=Path("runs/x"))
    assert config.to_dict()["project"] == str(Path("runs/x"))


# Every family class that opens a user file


_FAMILY_CLASSES = [
    ("libreyolo.models.unet.model", "LibreUNet"),
    ("libreyolo.models.segformer.model", "LibreSegformer"),
    ("libreyolo.models.siglip2.model", "LibreSigLIP2"),
    ("libreyolo.models.ppliteseg.model", "LibrePPLiteSeg"),
    ("libreyolo.models.vjepa2.model", "LibreVJEPA2"),
    ("libreyolo.models.rfdetr.model", "LibreRFDETR"),
    ("libreyolo.models.pe.model", "LibrePE"),
    ("libreyolo.models.lingbotvision.model", "LibreLingBotVision"),
    ("libreyolo.models.dinov2.model", "LibreDINOv2"),
    ("libreyolo.models.clip.model", "LibreCLIP"),
    ("libreyolo.models.yolonas.model", "LibreYOLONAS"),
    ("libreyolo.models.dfine.model", "LibreDFINE"),
    ("libreyolo.models.deim.model", "LibreDEIM"),
    ("libreyolo.models.ec.model", "LibreEC"),
]


# Families whose constructor requires a size.
_SIZE = {
    "LibreYOLONAS": "s",
    "LibreDFINE": "n",
    "LibreDEIM": "n",
    "LibreEC": "s",
    "LibreRFDETR": "n",
}


def _tiny_backbone(**kwargs):
    """A stand-in for the DINOv2 backbone build that downloads nothing."""
    backbone = torch.nn.Conv2d(3, kwargs["hidden_dim"], 14, stride=14)
    return torch.nn.Sequential(backbone, torch.nn.Identity())


@pytest.mark.parametrize(
    "module, name", _FAMILY_CLASSES, ids=[n for _, n in _FAMILY_CLASSES]
)
def test_family_class_refuses_poisoned_checkpoint(tmp_path, monkeypatch, module, name):
    try:
        cls = getattr(importlib.import_module(module), name)
        if name == "LibreDINOv2":
            # LibreDINOv2 builds its pretrained backbone before it reads the
            # checkpoint; stub the build so the test makes no network request.
            rfdetr_nn = importlib.import_module("libreyolo.models.rfdetr.nn")
            monkeypatch.setattr(
                rfdetr_nn, "build_backbone", lambda **kwargs: _tiny_backbone(**kwargs)
            )
    except ImportError as exc:  # optional extras (e.g. RF-DETR)
        pytest.skip(f"{name} needs optional dependencies: {exc}")
    path, marker = _poisoned(tmp_path)
    kwargs = {"device": "cpu"}
    if name in _SIZE:
        kwargs["size"] = _SIZE[name]
    with pytest.raises(Exception) as info:
        cls(model_path=str(path), **kwargs)
    assert not marker.exists(), f"{name} ran code from the checkpoint"
    if isinstance(info.value, ImportError):
        pytest.skip(f"{name} needs optional dependencies: {info.value}")
    assert _refused(info.value), (
        f"{name} failed for another reason before the safe load refused the "
        f"file: {info.value!r}"
    )


def test_factory_refuses_poisoned_checkpoint(tmp_path):
    from libreyolo import LibreYOLO

    path, marker = _poisoned(tmp_path)
    with pytest.raises(Exception) as info:
        LibreYOLO(str(path), device="cpu")
    assert not marker.exists()
    assert _refused(info.value)


# Guard: no new unsafe load can be added


def _keyword(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _callee(call: ast.Call) -> str:
    func = call.func
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def test_every_torch_load_in_the_library_is_weights_only():
    offenders = []
    for path in sorted(LIBREYOLO_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if (
            "torch.load" not in source
            and "load_state_dict_from_url" not in source
            and "load_trusted_torch_file" not in source
        ):
            continue
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = _callee(node)
            where = f"{path.relative_to(LIBREYOLO_ROOT.parent)}:{node.lineno}"
            if "load_trusted_torch_file" in callee:
                offenders.append(where)
                continue
            if callee.endswith(("torch.load", "load_state_dict_from_url")):
                flag = _keyword(node, "weights_only")
                if not (isinstance(flag, ast.Constant) and flag.value is True):
                    offenders.append(where)
    assert offenders == [], (
        "torch.load / load_state_dict_from_url without weights_only=True. Use "
        "libreyolo.utils.serialization.load_untrusted_torch_file instead:\n"
        + "\n".join(offenders)
    )
