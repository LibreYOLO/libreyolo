"""Helpers for safe torch loading and LibreYOLO checkpoint metadata."""

from __future__ import annotations

import contextlib
import inspect
import os
import pickle
import threading
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..tasks import normalize_task
from .lazy import lazy_module

# torch is resolved on first use so this module stays importable in a
# torch-free ONNX deployment (discussions/711): warn_on_metadata_schema_version
# and the metadata helpers here sit on backends/onnx.py's import path, while
# only the ``.pt`` loaders below actually need torch. Kept as a module
# attribute rather than a function-local import so ``serialization.torch``
# stays patchable.
torch = lazy_module("torch")


SCHEMA_VERSION = "1.0"

REQUIRED_CHECKPOINT_METADATA_KEYS = (
    "model",
    "schema_version",
    "libreyolo_version",
    "model_family",
    "size",
    "task",
    "nc",
    "names",
    "imgsz",
)


class CheckpointMetadataError(ValueError):
    """Raised when a checkpoint does not satisfy the LibreYOLO metadata schema."""


def get_libreyolo_version() -> str:
    """Return the installed LibreYOLO version, with an editable-install fallback."""
    try:
        return version("libreyolo")
    except PackageNotFoundError:
        return "0.0.0.dev0"


# Non-tensor types that real LibreYOLO-loadable checkpoints carry: upstream
# RF-DETR weights store their training ``args`` as an ``argparse.Namespace``,
# and training checkpoints written before paths were saved as text hold
# ``pathlib`` paths in their config. Both rebuild as inert data (no code
# runs), unlike arbitrary pickled objects. They are allowed only for a file
# that holds one, on a second pass after PyTorch refuses it (``_torch_load``).
_PATH_TYPE_NAMES = (
    "PurePath",
    "PurePosixPath",
    "PureWindowsPath",
    "Path",
    "PosixPath",
    "WindowsPath",
)


# How PyTorch names those types when it refuses a file that holds one.
_INERT_TYPE_MODULES = ("argparse.Namespace", "pathlib.")


def _torch_version() -> tuple[int, int]:
    try:
        major, minor = str(torch.__version__).split("+")[0].split(".")[:2]
        return int(major), int(minor)
    except (AttributeError, ValueError):
        return (0, 0)


def checkpoint_safe_globals() -> list[Any]:
    """Types every LibreYOLO checkpoint load allows besides tensors and containers."""
    import argparse
    import pathlib

    path_types = [getattr(pathlib, name) for name in _PATH_TYPE_NAMES]
    entries: list[Any] = [argparse.Namespace, *path_types]
    if _torch_version() >= (2, 6):
        # Python 3.13 moved the path classes to ``pathlib._local``, so a file
        # written on one side of 3.13 names them differently from the other.
        # torch >= 2.6 accepts (class, "module.name") aliases for that.
        for name, cls in zip(_PATH_TYPE_NAMES, path_types):
            for module in ("pathlib", "pathlib._local"):
                alias = f"{module}.{name}"
                if alias != f"{cls.__module__}.{cls.__qualname__}":
                    entries.append((cls, alias))
    return entries


def _supports_weights_only() -> bool:
    """Return whether the installed torch.load supports ``weights_only``."""
    try:
        signature = inspect.signature(torch.load)
    except (TypeError, ValueError):
        return False
    return "weights_only" in signature.parameters


_warned_vulnerable_torch = False


def _warn_if_torch_is_vulnerable() -> None:
    """Say once when this PyTorch has known holes in ``weights_only`` loading.

    PyTorch before 2.10 can be made to run code from a crafted file even with
    ``weights_only=True`` (CVE-2025-32434, CVE-2026-24747), and 2.14 can be made
    to read local files (GHSA-v32g-mr63-3j83, fixed in 2.15).
    """
    global _warned_vulnerable_torch
    version = _torch_version()
    if _warned_vulnerable_torch or version == (0, 0):
        return
    if version >= (2, 10) and version != (2, 14):
        return
    _warned_vulnerable_torch = True
    warnings.warn(
        f"PyTorch {torch.__version__} has known security bugs in safe checkpoint "
        "loading (weights_only=True): a crafted file can still run code or read "
        "local files. Upgrade to PyTorch 2.15 or newer before opening "
        "checkpoints you do not trust.",
        RuntimeWarning,
        stacklevel=4,
    )


# One LibreYOLO load at a time: the allowed types are registered for the
# duration of a load, and a load that finishes first must not unregister them
# under another. Reentrant, so a load started inside another does not block.
_LOAD_LOCK = threading.RLock()


def _reset_load_lock() -> None:
    """Give a forked child its own lock.

    The parent's lock may be held by a thread that does not exist in the child.
    """
    global _LOAD_LOCK
    _LOAD_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_load_lock)


@contextlib.contextmanager
def _scoped_safe_types(entries: list[Any]):
    """Allow ``entries`` for one load, then leave PyTorch's registry as it was.

    Only entries not registered yet are added, so a type the caller registered
    is still there afterwards. One limit is PyTorch's own: a type that another
    thread registers while a load is using it is removed with it.
    """
    if not entries:
        yield
        return
    serialization = torch.serialization
    with _LOAD_LOCK:
        registered = serialization.get_safe_globals()
        entries = [entry for entry in entries if entry not in registered]
        if hasattr(serialization, "safe_globals"):
            with serialization.safe_globals(entries):
                yield
            return
        # torch 2.4 has no scoped context, and ``get_safe_globals`` hands out
        # its own list there: take out exactly what was added, one entry at a
        # time, so a type another thread registers meanwhile is kept.
        serialization.add_safe_globals(entries)
        try:
            yield
        finally:
            registered = serialization.get_safe_globals()
            for entry in entries:
                if entry in registered:
                    registered.remove(entry)


def _torch_load(
    path: str | Path,
    *,
    map_location: Any,
    context: str,
    safe_globals: list[Any] | tuple[Any, ...] | None = None,
):
    if not _supports_weights_only():
        raise RuntimeError(
            f"Safe loading for {context} requires a PyTorch build that supports "
            "torch.load(..., weights_only=...). Upgrade PyTorch."
        )
    _warn_if_torch_is_vulnerable()
    extras = list(safe_globals or ())
    try:
        try:
            with _scoped_safe_types(extras):
                return torch.load(path, map_location=map_location, weights_only=True)
        except pickle.UnpicklingError as exc:
            # Only a file that holds one of the inert checkpoint types gets
            # them registered, so an ordinary load never touches PyTorch's
            # process-wide list of allowed types.
            if not any(name in str(exc) for name in _INERT_TYPE_MODULES):
                raise
        with _scoped_safe_types(checkpoint_safe_globals() + extras):
            return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as exc:
        if "global" not in str(exc).lower():
            raise CheckpointLoadError(
                f"Could not read {context} from {path}. The file may not be a "
                "PyTorch checkpoint (for example a Git LFS pointer or a saved "
                "error page), or it holds data this PyTorch version does not "
                f"load safely.\nPyTorch said: {exc}"
            ) from exc
        raise CheckpointLoadError(
            f"Refused to load {context} from {path}: it contains Python objects "
            "that LibreYOLO does not unpickle, because unpickling arbitrary "
            "objects can run code from the file. The official weights and "
            "checkpoints written by this version of LibreYOLO do not need "
            "this; a training checkpoint from an older version can, when its "
            "settings held NumPy values or other objects. If you trust this "
            "file and know which types it needs, register them with "
            "torch.serialization.add_safe_globals([...]) before loading.\n"
            f"PyTorch said: {exc}"
        ) from exc


class CheckpointLoadError(pickle.UnpicklingError):
    """Raised when the safe loader cannot or will not read a checkpoint.

    An ``UnpicklingError`` like the torch error it wraps, so callers that
    catch that keep working.
    """


def load_untrusted_torch_file(
    path: str | Path,
    *,
    map_location: Any = "cpu",
    context: str = "model weights",
    safe_globals: list[Any] | tuple[Any, ...] | None = None,
):
    """Load a torch file without running code from it (``weights_only=True``).

    The model and training checkpoints LibreYOLO reads go through here,
    including the ones it wrote itself: a file on disk can have been swapped
    or downloaded, so none is trusted to carry code.
    """
    return _torch_load(
        path,
        map_location=map_location,
        context=context,
        safe_globals=safe_globals,
    )


def build_class_names(nc: int) -> dict[int, str]:
    """Return COCO names for 80 classes, else a generic indexed mapping."""
    if nc == 80:
        from .general import COCO_CLASSES

        return {index: name for index, name in enumerate(COCO_CLASSES)}

    return {index: f"class_{index}" for index in range(nc)}


def normalize_checkpoint_names(names: Any, nc: int) -> dict[int, str]:
    """Normalize checkpoint class names to LibreYOLO's canonical ``dict[int, str]``."""
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        raise CheckpointMetadataError("names must be a dict[int, str] or list[str].")

    normalized: dict[int, str] = {}
    for key, value in names.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise CheckpointMetadataError(
                f"names contains a non-integer class index: {key!r}."
            ) from exc
        normalized[index] = str(value)

    expected = set(range(nc))
    extra = sorted(index for index in normalized if index not in expected)
    if extra:
        raise CheckpointMetadataError(
            "names keys must be within class indices 0..nc-1 "
            f"(nc={nc}, got out-of-range keys {extra})."
        )

    missing = sorted(expected - set(normalized))
    if missing:
        warnings.warn(
            "names is missing class indices "
            f"{missing}; padding with generic class_i labels.",
            RuntimeWarning,
            stacklevel=2,
        )

    return {index: normalized.get(index, f"class_{index}") for index in range(nc)}


def _infer_checkpoint_imgsz(
    *,
    model_family: str,
    size: str,
    task: str,
) -> int | None:
    """Infer input height from registered family metadata when possible."""
    try:
        from ..models.base import BaseModel
    except Exception:
        return None

    for cls in BaseModel._registry:
        if cls.FAMILY != model_family:
            continue
        task_sizes = getattr(cls, "TASK_INPUT_SIZES", {}) or {}
        input_sizes = (
            task_sizes[task] if task in task_sizes else getattr(cls, "INPUT_SIZES", {})
        )
        value = input_sizes.get(size)
        if value is not None:
            if isinstance(value, (tuple, list)) and len(value) == 2:
                return int(value[0])
            return int(value)
    return None


def wrap_libreyolo_checkpoint(
    state_dict: dict[str, torch.Tensor],
    *,
    model_family: str,
    size: str,
    task: str,
    nc: int,
    names: dict[int, str] | list[str] | None = None,
    imgsz: int | None = None,
    libreyolo_version: str | None = None,
    schema_version: str = SCHEMA_VERSION,
    **extra_metadata: Any,
) -> dict[str, Any]:
    """Build a strict LibreYOLO v1.0 metadata-wrapped checkpoint.

    Foreign converters should pass ``names=None`` when source labels are absent
    to derive defaults from their resolved ``nc``. An explicit empty container
    instead follows sparse-name normalization and receives generic labels.
    """
    normalized_task = normalize_task(task)
    if normalized_task is None:
        raise CheckpointMetadataError("task is required.")

    if names is None:
        names = build_class_names(nc)
    normalized_names = normalize_checkpoint_names(names, nc)

    if imgsz is None:
        imgsz = _infer_checkpoint_imgsz(
            model_family=model_family,
            size=size,
            task=normalized_task,
        )
    if imgsz is None:
        raise CheckpointMetadataError(
            "imgsz is required and could not be inferred from model_family/size/task."
        )

    checkpoint: dict[str, Any] = {
        "model": state_dict,
        "schema_version": schema_version,
        "libreyolo_version": libreyolo_version or get_libreyolo_version(),
        "model_family": model_family,
        "size": size,
        "task": normalized_task,
        "nc": nc,
        "names": normalized_names,
        "imgsz": int(imgsz),
    }
    # Optional fields with None are intentionally omitted from checkpoint files.
    checkpoint.update({k: v for k, v in extra_metadata.items() if v is not None})
    validate_checkpoint_metadata(checkpoint, strict=True)
    return checkpoint


def validate_checkpoint_metadata(
    checkpoint: Any,
    *,
    strict: bool = False,
) -> list[str]:
    """Validate a LibreYOLO checkpoint wrapper against metadata schema v1.0.

    This function is intentionally non-mutating. Callers that need normalized
    values should do so explicitly through the schema construction helpers.
    """
    errors: list[str] = []
    if not isinstance(checkpoint, dict):
        errors.append("checkpoint must be a dict.")
    else:
        for key in REQUIRED_CHECKPOINT_METADATA_KEYS:
            if key not in checkpoint:
                errors.append(f"missing required key: {key}")

        model = checkpoint.get("model")
        if "model" in checkpoint and not isinstance(model, dict):
            errors.append("model must be a state_dict dictionary.")

        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            errors.append(
                f"schema_version must be {SCHEMA_VERSION!r}, got "
                f"{checkpoint.get('schema_version')!r}."
            )

        libreyolo_version = checkpoint.get("libreyolo_version")
        if "libreyolo_version" in checkpoint and not (
            isinstance(libreyolo_version, str) and libreyolo_version
        ):
            errors.append("libreyolo_version must be a non-empty string.")

        model_family = checkpoint.get("model_family")
        if "model_family" in checkpoint and not (
            isinstance(model_family, str) and model_family
        ):
            errors.append("model_family must be a non-empty string.")

        size = checkpoint.get("size")
        if "size" in checkpoint and not (isinstance(size, str) and size):
            errors.append("size must be a non-empty string.")

        try:
            task = normalize_task(checkpoint.get("task"))
            if task is None:
                errors.append("task is required.")
        except ValueError as exc:
            errors.append(str(exc))

        nc = checkpoint.get("nc")
        if not isinstance(nc, int) or isinstance(nc, bool) or nc <= 0:
            errors.append("nc must be a positive int.")
            nc_for_names = None
        else:
            nc_for_names = nc

        if "names" in checkpoint and nc_for_names is not None:
            try:
                normalize_checkpoint_names(
                    checkpoint["names"],
                    nc_for_names,
                )
            except CheckpointMetadataError as exc:
                errors.append(str(exc))

        imgsz = checkpoint.get("imgsz")
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz <= 0:
            errors.append("imgsz must be a positive int.")

        if "fitness_source" in checkpoint:
            if checkpoint["fitness_source"] != "callback":
                errors.append("fitness_source must be 'callback' when present.")
            if checkpoint.get("best_metric_key") != "fitness/custom":
                errors.append(
                    "callback fitness requires best_metric_key='fitness/custom'."
                )

    if isinstance(checkpoint, dict) and "interpolation" in checkpoint:
        from ..data.augment.classify import normalize_interpolation

        try:
            normalize_interpolation(checkpoint["interpolation"])
        except ValueError as exc:
            errors.append(str(exc))
    if isinstance(checkpoint, dict) and "input_profile" in checkpoint:
        from .event_histogram import validate_input_profile
        try:
            validate_input_profile(checkpoint["input_profile"], family=checkpoint.get("model_family"), task=checkpoint.get("task"))
            if checkpoint.get("input_initialization") not in {"random", "rgb_mean"}:
                errors.append("input_initialization must be random or rgb_mean for event histograms")
        except ValueError as exc:
            errors.append(str(exc))
    if strict and errors:
        raise CheckpointMetadataError("; ".join(errors))
    return errors


def reject_unsupported_input_kind(metadata: Any, *, artifact: str) -> None:
    """Refuse to load an exported graph whose input rank the backends cannot feed.

    Most exported artifacts take a 4D ``(B, C, H, W)`` image tensor, and the
    shared preprocessing path builds exactly that. An artifact that records
    ``input_kind="video"`` wants a 5D ``(B, F, C, H, W)`` clip instead. Until
    the shared video-input backend contract exists, loading such a graph would
    silently run frame-by-frame image preprocessing and fail with an opaque
    input-rank error deep inside the runtime. Fail here instead, with the
    reason and the working alternative.
    """
    if not isinstance(metadata, dict):
        return
    input_kind = metadata.get("input_kind")
    if isinstance(input_kind, str) and input_kind.lower() == "video":
        frames = metadata.get("frames")
        raise NotImplementedError(
            f"{artifact} is a fixed-frame video-embedding graph "
            f"(input_kind='video'"
            + (f", frames={frames}" if frames is not None else "")
            + "), which expects a 5D (B, F, C, H, W) clip tensor. LibreYOLO's "
            "exported-backend preprocessing currently builds 4D image tensors "
            "only, so this artifact cannot be driven through LibreYOLO(...) "
            "yet. Feed it directly with onnxruntime / torch.jit, or use the "
            "image-embedding export and pool frames yourself."
        )


def warn_on_metadata_schema_version(
    metadata: Any,
    *,
    artifact: str,
    logger: Any,
) -> None:
    """Warn when exported runtime metadata is legacy or from another schema."""
    if not isinstance(metadata, dict) or not metadata:
        return

    schema_version = metadata.get("schema_version")
    if schema_version is None:
        logger.warning(
            "%s metadata has no schema_version; treating it as legacy metadata.",
            artifact,
        )
        return

    if str(schema_version) != SCHEMA_VERSION:
        logger.warning(
            "%s metadata schema_version %r differs from supported %r.",
            artifact,
            schema_version,
            SCHEMA_VERSION,
        )


def is_libreyolo_checkpoint(checkpoint: Any) -> bool:
    """Return whether a loaded object carries complete LibreYOLO v1.0 metadata."""
    return not validate_checkpoint_metadata(checkpoint, strict=False)


def unwrap_libreyolo_checkpoint(
    loaded: Any,
    *,
    strict: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Return ``(state_dict, metadata)`` from a LibreYOLO checkpoint wrapper."""
    if strict:
        validate_checkpoint_metadata(loaded, strict=True)

    if isinstance(loaded, dict) and isinstance(loaded.get("model"), dict):
        metadata = {k: v for k, v in loaded.items() if k != "model"}
        return loaded["model"], metadata

    if strict:
        raise CheckpointMetadataError("checkpoint does not contain a model state_dict.")
    if isinstance(loaded, dict):
        return loaded, {}
    raise CheckpointMetadataError("checkpoint must be a dict.")
