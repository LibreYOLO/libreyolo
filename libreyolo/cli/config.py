"""Family-specific config discovery and model name resolution for the CLI.

Config defaults come from the dataclass source of truth (TrainConfig subclasses).
The CLI discovers them via BaseModel._registry -> TRAIN_CONFIG, so adding a new
model family requires zero CLI changes.
"""

from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, Optional

from libreyolo.tasks import task_to_suffix


def get_unsupported_train_params(
    family: str | None, task: str | None = None
) -> set[str]:
    """Return the set of CLI parameters ignored by a model family's trainer.

    Augmentation knobs come from the declarative spec
    (``libreyolo.data.augment.spec``), which covers every trainable family.
    Families may declare additional non-augmentation ignores via an
    ``UNSUPPORTED_TRAIN_PARAMS`` class attribute (RF-DETR: optimizer/momentum/
    nesterov), which is unioned in. ``task`` selects the alias table: on a
    classification model the CLI ``mixup`` is the classification MixUp field,
    so it is not reported as ignored there. It also reports the knobs that
    only other tasks of a multi-task family honor (D-FINE, EC, LoopDVR,
    DINOv2).
    """
    from libreyolo.data.augment.spec import ignored_aug_params

    from .aliases import train_aliases

    aliases = train_aliases(task)
    internal_to_cli = {v: k for k, v in aliases.items()}
    unsupported: set[str] = set()
    for name in ignored_aug_params(family, task):
        # Fields whose name collides with a CLI alias key (the classification
        # ``mixup`` field vs the ``mixup`` -> ``mixup_prob`` alias) have no CLI
        # spelling of their own; the CLI name belongs to the aliased field.
        if name in aliases:
            continue
        unsupported.add(internal_to_cli.get(name, name))

    if family == "rfdetr":
        from libreyolo.models import try_ensure_rfdetr

        rfcls = try_ensure_rfdetr()
        if rfcls is not None:
            unsupported |= getattr(rfcls, "UNSUPPORTED_TRAIN_PARAMS", set())
    return unsupported


# =========================================================================
# Model name resolution
# =========================================================================

# Maps CLI model names (e.g. "yolox-s") to weight filenames (e.g. "LibreYOLOXs.pt").
_CLI_NAME_TO_WEIGHTS: dict[str, str] = {}


def _weight_filename_for_cli(cls, size_code: str) -> str:
    formatter = getattr(cls, "format_weight_filename", None)
    if callable(formatter):
        return formatter(size_code)
    # Families whose canonical filenames always carry the task suffix
    # (REQUIRE_TASK_SUFFIX, e.g. LibreSegformerb0-sem.pt) must resolve the
    # default-task CLI name to the suffixed file, or the auto-download URL
    # points at a repo that does not exist.
    if getattr(cls, "REQUIRE_TASK_SUFFIX", False):
        suffix = task_to_suffix(getattr(cls, "DEFAULT_TASK", "detect"))
        if suffix:
            return f"{cls.FILENAME_PREFIX}{size_code}-{suffix}{cls.WEIGHT_EXT}"
    return f"{cls.FILENAME_PREFIX}{size_code}{cls.WEIGHT_EXT}"


def _task_sizes_for_cli(cls, task: str) -> dict[str, int]:
    task_sizes = getattr(cls, "TASK_INPUT_SIZES", {}) or {}
    return task_sizes.get(task) or cls.INPUT_SIZES


def _register_cli_names_for_class(cls) -> None:
    default_task = getattr(cls, "DEFAULT_TASK", "detect")
    for size_code in _task_sizes_for_cli(cls, default_task):
        weight_name = _weight_filename_for_cli(cls, size_code)
        cli_name = f"{cls.FAMILY}-{size_code}"
        _CLI_NAME_TO_WEIGHTS[cli_name] = weight_name

        # ``libreyolo models`` prints the explicit task suffix for every
        # non-detection task. Keep the shorter default-task alias too, but make
        # the advertised spelling resolve to the same canonical checkpoint.
        suffix = task_to_suffix(default_task)
        if suffix:
            _CLI_NAME_TO_WEIGHTS[f"{cli_name}-{suffix}"] = weight_name

    weight_tasks = getattr(cls, "WEIGHT_TASKS", None)
    for task in getattr(cls, "SUPPORTED_TASKS", ("detect",)):
        if task == default_task:
            continue
        # Tasks that reuse another task's checkpoint (e.g. CLIP embed on the
        # -cls weights) have no file of their own to name.
        if weight_tasks and task not in weight_tasks:
            continue
        suffix = task_to_suffix(task)
        if suffix is None:
            continue
        for size_code in _task_sizes_for_cli(cls, task):
            cli_name = f"{cls.FAMILY}-{size_code}-{suffix}"
            weight_name = f"{cls.FILENAME_PREFIX}{size_code}-{suffix}{cls.WEIGHT_EXT}"
            _CLI_NAME_TO_WEIGHTS[cli_name] = weight_name


def _build_name_map() -> None:
    """Populate CLI name -> weight filename mapping from model registry."""
    if _CLI_NAME_TO_WEIGHTS:
        return
    from libreyolo.models import try_ensure_rfdetr
    from libreyolo.models.base.model import BaseModel

    # RF-DETR and DINOv2 register together when their optional dependency is
    # available. Trigger that registration before walking the registry so both
    # families receive CLI aliases.
    try_ensure_rfdetr()
    for cls in BaseModel._registry:
        _register_cli_names_for_class(cls)

    # The face-embedding (facial-recognition) family is ONNX-only and lives
    # outside BaseModel._registry; register its embedder names explicitly.
    from libreyolo.models.facerec.weights import FACEREC_SIZES

    for size_code in FACEREC_SIZES:
        weight_name = f"librefacerec-{size_code}.onnx"
        _CLI_NAME_TO_WEIGHTS[f"facerec-{size_code}"] = weight_name
        _CLI_NAME_TO_WEIGHTS[f"librefacerec-{size_code}"] = weight_name


def get_all_cli_names() -> list[str]:
    """Return all valid CLI model names (e.g. ['yolox-n', 'yolox-s', ...])."""
    _build_name_map()
    return list(_CLI_NAME_TO_WEIGHTS.keys())


def is_known_weight_filename(model: str) -> bool:
    """Return whether a path or filename matches a known packaged weight name."""
    _build_name_map()
    filename = Path(model).name.lower()
    return any(
        Path(weight).name.lower() == filename
        for weight in _CLI_NAME_TO_WEIGHTS.values()
    )


def resolve_model_name(model: str) -> str:
    """Resolve a CLI model name to a weight filename or passthrough.

    ``yolox-s`` -> ``LibreYOLOXs.pt``
    ``best.pt`` -> ``best.pt`` (unchanged)
    """
    _build_name_map()
    return _CLI_NAME_TO_WEIGHTS.get(model.lower(), model)


def weight_unavailable_reason(model: str) -> Optional[str]:
    """Return why a CLI model name's checkpoint cannot be auto-downloaded.

    ``None`` means the name routes to a download URL (whether that URL is live
    is only known over the network). Mirrors ``download_weights`` routing.
    """
    _build_name_map()
    weight = _CLI_NAME_TO_WEIGHTS.get(model.lower())
    if weight is None or weight.lower().startswith("librefacerec-"):
        return None
    for cls in _iter_model_classes():
        try:
            url = cls.get_download_url(weight)
        except Exception as exc:  # families raise the reason for their names
            return " ".join(str(exc).split())
        if url:
            return None
    return f"LibreYOLO has no download route for {weight}; pass a local checkpoint."


def detect_family_from_name(model_name: str) -> Optional[str]:
    """Detect model family from a CLI model name like 'yolox-s' or 'libreyolo26-m'."""
    _build_name_map()
    lower = model_name.lower()
    resolved = _CLI_NAME_TO_WEIGHTS.get(lower)
    if resolved is not None:
        return detect_family_from_weight_filename(resolved)
    return None


def _iter_model_classes():
    """Yield registered model classes, including lazy optional families."""
    from libreyolo.models import try_ensure_rfdetr
    from libreyolo.models.base.model import BaseModel

    seen: set[type] = set()
    for cls in BaseModel._registry:
        if cls not in seen:
            seen.add(cls)
            yield cls

    try_ensure_rfdetr()
    for cls in BaseModel._registry:
        if cls not in seen:
            yield cls


def get_model_class(family: str | None):
    """Return the registered wrapper for *family*, including lazy families."""
    return next((cls for cls in _iter_model_classes() if cls.FAMILY == family), None)


def detect_family_from_weight_filename(model: str) -> Optional[str]:
    """Detect model family from a known LibreYOLO weight filename or path."""
    filename = Path(model).name
    for cls in _iter_model_classes():
        if cls.detect_size_from_filename(filename) is not None:
            return cls.FAMILY
    return None


def _unwrap_checkpoint_state(checkpoint: Any) -> Any:
    """Extract a state dict from common trainer checkpoint layouts."""
    if not isinstance(checkpoint, dict):
        return checkpoint
    if "ema" in checkpoint and isinstance(checkpoint.get("ema"), dict):
        ema_data = checkpoint["ema"]
        return ema_data.get("module", ema_data)
    if "model" in checkpoint and isinstance(checkpoint.get("model"), dict):
        return checkpoint["model"]
    return checkpoint


def detect_family_from_checkpoint(model_path: str) -> Optional[str]:
    """Detect model family from an existing PyTorch checkpoint when possible."""
    path = Path(model_path)
    if not path.exists() or path.suffix.lower() not in {".pt", ".pth"}:
        return None

    try:
        from libreyolo.utils.serialization import load_untrusted_torch_file

        checkpoint = load_untrusted_torch_file(
            path,
            map_location="cpu",
            context="CLI model family inspection",
        )
    except Exception:
        return None

    if isinstance(checkpoint, dict):
        family = checkpoint.get("model_family")
        if isinstance(family, str) and family:
            return family

    state = _unwrap_checkpoint_state(checkpoint)
    if not isinstance(state, dict):
        return None

    for cls in _iter_model_classes():
        try:
            if cls.can_load(state):
                return cls.FAMILY
        except Exception:
            continue
    return None


def detect_family_from_model_ref(
    model: str,
    resolved_model_path: str | None = None,
    *,
    inspect_checkpoint: bool = False,
) -> Optional[str]:
    """Detect model family from a CLI model reference and optional resolved path.

    The CLI accepts aliases (``yolox-s``), packaged weight filenames
    (``LibreYOLOXs.pt``), and filesystem paths. Keep this detection registry-based
    so family-specific defaults follow model-class metadata instead of hardcoded
    CLI switches.
    """
    refs = [model]
    if resolved_model_path is not None and resolved_model_path != model:
        refs.append(resolved_model_path)

    for ref in refs:
        family = detect_family_from_name(ref)
        if family is not None:
            return family
        family = detect_family_from_weight_filename(ref)
        if family is not None:
            return family

    if inspect_checkpoint:
        for ref in refs:
            family = detect_family_from_checkpoint(ref)
            if family is not None:
                return family

    return None


# =========================================================================
# Config class discovery via model registry
# =========================================================================


def get_train_config_class(family: str, task: str | None = None) -> type:
    """Look up the TrainConfig subclass for a model family from the registry.

    ``task`` selects the task's own config for families whose tasks train
    with different defaults (``train_config_for_task``). Returns the base
    TrainConfig if the family has no specific config.
    """
    from libreyolo.models.base.model import BaseModel
    from libreyolo.training.config import TrainConfig

    for cls in BaseModel._registry:
        if cls.FAMILY == family and cls.TRAIN_CONFIG is not None:
            return cls.train_config_for_task(task) or cls.TRAIN_CONFIG

    # Check RF-DETR (lazily registered)
    from libreyolo.models import try_ensure_rfdetr

    rfcls = try_ensure_rfdetr()
    if rfcls is not None and rfcls.FAMILY == family and rfcls.TRAIN_CONFIG is not None:
        return rfcls.train_config_for_task(task) or rfcls.TRAIN_CONFIG

    return TrainConfig


def get_family_defaults(family: str, task: str | None = None) -> dict[str, Any]:
    """Get family-specific training defaults from the config dataclass.

    Returns a dict of {field_name: default_value} for fields where the
    family config (``task``'s, when the family has per-task configs) differs
    from the base TrainConfig.
    """
    from libreyolo.training.config import TrainConfig

    config_cls = get_train_config_class(family, task)
    if config_cls is TrainConfig:
        return {}

    base = TrainConfig()
    family_cfg = config_cls()

    # Find fields where the family default differs from the base default
    diffs = {}
    for f in fields(config_cls):
        if not hasattr(base, f.name):
            continue
        base_val = getattr(base, f.name)
        family_val = getattr(family_cfg, f.name)
        if base_val != family_val:
            diffs[f.name] = family_val
    return diffs


# =========================================================================
# Parameter source detection
# =========================================================================


def apply_family_defaults(
    params: dict[str, Any],
    family: str,
    mode: str,
    *,
    user_provided: set[str] | None = None,
    task: str | None = None,
) -> dict[str, Any]:
    """Apply family-specific defaults to parameters that weren't explicitly set.

    Discovers defaults from the model's TRAIN_CONFIG dataclass (the one for
    ``task``, see ``train_config_for_task``), no hardcoded dicts. Only
    overrides values that came from Typer defaults (not user input).
    """
    if mode != "train":
        return params

    family_diffs = get_family_defaults(family, task)
    if not family_diffs:
        return params

    # Reverse alias map: internal name -> CLI name (for user_provided check)
    from .aliases import TRAIN_ALIASES

    internal_to_cli = {v: k for k, v in TRAIN_ALIASES.items()}

    provided = user_provided or set()
    result = dict(params)
    for internal_name, default_value in family_diffs.items():
        # The params dict uses CLI-facing names, so check both
        cli_name = internal_to_cli.get(internal_name, internal_name)
        if cli_name in result and cli_name not in provided:
            result[cli_name] = default_value
    return result


# =========================================================================
# Train kwargs builder (auto-discovered from TrainConfig)
# =========================================================================


def build_train_kwargs(
    params: dict[str, Any], task: str | None = None
) -> dict[str, Any]:
    """Build training kwargs from CLI params, keyed by TrainConfig field names.

    Iterates TrainConfig fields and maps CLI-facing parameter names to
    internal field names using the task's alias table (``train_aliases``).
    Adding a new field to TrainConfig automatically makes it available, no
    manual dict needed. With ``task="classify"`` the CLI ``mixup`` feeds the
    classification MixUp field; the detection ``mixup_prob`` then has no CLI
    spelling and keeps its config default.
    """
    from .aliases import train_aliases
    from libreyolo.training.config import TrainConfig

    aliases = train_aliases(task)
    internal_to_cli = {v: k for k, v in aliases.items()}
    excluded = {"size", "num_classes", "data", "data_dir"}

    kwargs = {}
    for f in fields(TrainConfig):
        if f.name in excluded:
            continue
        # A field whose name is itself a CLI alias key (e.g. the classification
        # ``mixup`` field vs the ``mixup`` -> ``mixup_prob`` detection alias)
        # does not own that CLI name under this task; skip it rather than let
        # the other task's CLI value leak into it.
        if f.name in aliases:
            continue
        cli_name = internal_to_cli.get(f.name, f.name)
        if cli_name in params:
            kwargs[f.name] = params[cli_name]
    return kwargs


def _run_dir_of_checkpoint(checkpoint: Any) -> Path | None:
    """The run directory of a ``<run>/weights/*.pt`` training checkpoint."""
    if not isinstance(checkpoint, (str, Path)):
        return None
    path = Path(checkpoint)
    if path.suffix != ".pt" or path.parent.name != "weights" or not path.is_file():
        return None
    run_dir = path.parent.parent
    return run_dir if run_dir.name else None


def _build_rfdetr_train_kwargs(
    params: dict[str, Any],
    *,
    model_path: str | None = None,
    user_provided: set[str] | None = None,
) -> dict[str, Any]:
    """Build RF-DETR kwargs from resolved family-aware CLI params.

    RF-DETR uses a different training signature than the YOLO-family wrappers.
    The CLI translates only the parameters it intentionally supports.
    """
    from libreyolo.utils.general import increment_path

    provided = user_provided or set()
    resume_run = None
    resuming = "resume" in provided and bool(params.get("resume"))
    if resuming and not {"project", "name"} & provided:
        resume_run = _run_dir_of_checkpoint(
            model_path if params["resume"] is True else params["resume"]
        )
    if resume_run is not None:
        # Resuming continues the source run instead of opening a new one.
        output_dir = resume_run
    else:
        output_dir = increment_path(
            Path(params["project"]) / params["name"],
            exist_ok=params["exist_ok"],
            mkdir=True,
        )

    # The run dir is final here (incremented and created above, or the resumed
    # run), so the wrapper must not increment it (its default is exist_ok=False).
    kwargs: dict[str, Any] = {"output_dir": str(output_dir), "exist_ok": True}

    direct_mappings = {
        "epochs": "epochs",
        "batch": "batch",
        "lr0": "lr0",
        "workers": "num_workers",
        "weight_decay": "weight_decay",
        "eval_interval": "eval_interval",
        "save_plots": "save_plots",
        "warmup_epochs": "warmup_epochs",
        "warmup_lr_start": "warmup_lr_start",
        "min_lr_ratio": "min_lr_ratio",
        "no_aug_epochs": "no_aug_epochs",
        "scheduler": "scheduler",
        "lr_drop": "lr_drop",
        "ema": "use_ema",
        "ema_decay": "ema_decay",
        "save_period": "checkpoint_interval",
        "seed": "seed",
        "device": "device",
        "flip_prob": "flip_prob",
        "amp": "amp",
        "amp_dtype": "amp_dtype",
        "cuda_graph": "cuda_graph",
        "compile": "compile",
        "max_det": "max_det",
        "eval_max_det": "eval_max_det",
        "lora": "lora",
        "freeze": "freeze",
        "log_interval": "log_interval",
        "cache": "cache",
        "class_balanced": "class_balanced",
        "class_weights": "class_weights",
        "cls_pw": "cls_pw",
        "single_cls": "single_cls",
        "classes": "classes",
        "average_best": "average_best",
        "export_check": "export_check",
        "precise_bn": "precise_bn",
    }

    # A resume restores the run's saved settings; only the options the user
    # set may override them, never the CLI defaults.
    for cli_name, target_name in direct_mappings.items():
        if cli_name in params and (not resuming or cli_name in provided):
            kwargs[target_name] = params[cli_name]

    if "imgsz" in provided and params.get("imgsz") is not None:
        kwargs["imgsz"] = params["imgsz"]

    if "patience" in params and (not resuming or "patience" in provided):
        kwargs["early_stopping"] = params["patience"] > 0
        kwargs["early_stopping_patience"] = params["patience"]

    if "resume" in provided:
        resume = params["resume"]
        if resume is True:
            resume = model_path
        elif not resume:
            resume = None
        kwargs["resume"] = resume

    return kwargs


# Families whose train() resolves its own size-, task- or checkpoint-specific
# recipe (GTR resume settings, the train crops of PP-LiteSeg, U-Net and DDRNet, YOLO-NAS's
# per-task optimizer/LR/AMP). Forwarding the generic Typer defaults would
# overwrite that recipe silently, so the CLI passes only the train options the
# user set.
_FAMILY_RESOLVED_TRAIN_DEFAULTS = frozenset({"ddrnet", "gtr", "instanthmr", "ppliteseg", "unet", "yolonas"})

# The same for one task of a family: D-FINE semantic resolves its learning rate
# per size and trains on the whole model canvas unless imgsz is set.
_TASK_RESOLVED_TRAIN_DEFAULTS = frozenset({("dfine", "semantic")})

# Families whose own train() restores a resumed run's saved settings and run
# directory (RF-DETR has its own builder below). On resume the CLI passes only
# the options the user set, as for RESUME_RESTORES_TRAIN_ARGS families.
_SELF_RESTORING_RESUME_FAMILIES = frozenset({"dinov2"})


def build_family_train_kwargs(
    params: dict[str, Any],
    family: str | None,
    *,
    model_path: str | None = None,
    user_provided: set[str] | None = None,
    task: str | None = None,
) -> dict[str, Any]:
    """Build train kwargs, translating family-specific CLI/API mismatches."""
    # A resume restores the run's saved arguments; Typer defaults must not
    # override them, only the options the user set.
    resume_restores = bool(params.get("resume")) and (
        family in _SELF_RESTORING_RESUME_FAMILIES
        or getattr(get_model_class(family), "RESUME_RESTORES_TRAIN_ARGS", False)
    )
    if (
        family in _FAMILY_RESOLVED_TRAIN_DEFAULTS
        or (family, task) in _TASK_RESOLVED_TRAIN_DEFAULTS
        or resume_restores
    ):
        from .aliases import train_aliases

        aliases = train_aliases(task)
        inverse = {value: key for key, value in aliases.items()}
        provided = user_provided or set()
        kwargs = {
            key: value for key, value in build_train_kwargs(params, task=task).items()
            if inverse.get(key, key) in provided
        }
        # GTR resolves resume=True against the CLI model path.
        if family == "gtr" and "resume" in provided:
            resume = params.get("resume", False)
            kwargs["resume"] = (model_path or True) if resume is True else resume
        return kwargs
    if family == "rfdetr":
        return _build_rfdetr_train_kwargs(
            params, model_path=model_path, user_provided=user_provided
        )
    if family == "deimv2":
        kwargs = build_train_kwargs(params, task=task)
        provided = user_provided or set()
        from .aliases import TRAIN_ALIASES

        internal_to_cli = {v: k for k, v in TRAIN_ALIASES.items()}
        size_defaulted = {
            "epochs",
            "batch",
            "imgsz",
            "optimizer",
            "lr0",
            "weight_decay",
            "scheduler",
            "warmup_epochs",
            "warmup_lr_start",
            "no_aug_epochs",
            "min_lr_ratio",
            "mosaic_prob",
            "mixup_prob",
            "hsv_prob",
            "flip_prob",
            "degrees",
            "translate",
            "shear",
            "mosaic_scale",
            "mixup_scale",
            "ema",
            "ema_decay",
            "amp",
            "amp_dtype",
            "name",
        }
        for internal_name in size_defaulted:
            cli_name = internal_to_cli.get(internal_name, internal_name)
            if cli_name not in provided:
                kwargs.pop(internal_name, None)
        return kwargs
    kwargs = build_train_kwargs(params, task=task)
    # Without --name, train() keeps its family run name (dfine_exp, ...)
    # instead of the generic CLI default "exp".
    if "name" not in (user_provided or set()):
        kwargs.pop("name", None)
    return kwargs


# =========================================================================
# Cfg defaults (auto-discovered from config dataclasses)
# =========================================================================


def _to_json_safe(val: Any) -> Any:
    """Convert tuples to lists for JSON serialization."""
    return list(val) if isinstance(val, tuple) else val


def get_cfg_defaults() -> dict[str, Any]:
    """Build configuration defaults from dataclasses for the cfg command.

    All values are derived from TrainConfig and ValidationConfig, nothing
    hardcoded.  Family overrides are auto-discovered from the model registry.
    """
    from libreyolo.models.base.model import BaseModel
    from libreyolo.models import try_ensure_rfdetr
    from libreyolo.training.config import TrainConfig
    from libreyolo.validation.config import ValidationConfig
    from .aliases import TRAIN_ALIASES, VAL_ALIASES

    train_internal_to_cli = {v: k for k, v in TRAIN_ALIASES.items()}
    val_internal_to_cli = {v: k for k, v in VAL_ALIASES.items()}

    # -- Train defaults from TrainConfig() -----------------------------------
    train_exclude = {"size", "num_classes", "data", "data_dir", "device"}
    base = TrainConfig()
    train_defaults = {}
    for f in fields(TrainConfig):
        if f.name in train_exclude:
            continue
        # Skip fields shadowed by a CLI alias key (e.g. the classification
        # ``mixup`` field): the CLI name belongs to the aliased detection field
        # (``mixup_prob``), whose default is the one the CLI actually uses.
        if f.name in TRAIN_ALIASES:
            continue
        cli_name = train_internal_to_cli.get(f.name, f.name)
        train_defaults[cli_name] = _to_json_safe(getattr(base, f.name))

    # -- Val defaults from ValidationConfig field defaults --------------------
    #    (Can't instantiate — __post_init__ requires data.)
    val_exclude = {"data", "data_dir", "device", "save_dir", "iou_thresholds"}
    val_defaults = {}
    for f in fields(ValidationConfig):
        if f.name in val_exclude or f.default is MISSING:
            continue
        cli_name = val_internal_to_cli.get(f.name, f.name)
        val_defaults[cli_name] = _to_json_safe(f.default)

    # -- Predict defaults (no backing dataclass) -----------------------------
    predict_defaults: dict[str, Any] = {
        "conf": 0.25,
        "iou": 0.45,
        "batch": 1,
        "imgsz": None,
    }

    # -- Family overrides (auto-discovered from registry) --------------------
    family_overrides: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for cls in BaseModel._registry:
        if cls.FAMILY in seen:
            continue
        seen.add(cls.FAMILY)
        diffs = get_family_defaults(cls.FAMILY)
        if diffs:
            family_overrides[cls.FAMILY] = {
                train_internal_to_cli.get(k, k): _to_json_safe(v)
                for k, v in diffs.items()
                if k not in train_exclude
            }

    rfcls = try_ensure_rfdetr()
    if rfcls is not None and rfcls.FAMILY not in seen:
        diffs = get_family_defaults(rfcls.FAMILY)
        if diffs:
            family_overrides[rfcls.FAMILY] = {
                train_internal_to_cli.get(k, k): _to_json_safe(v)
                for k, v in diffs.items()
                if k not in train_exclude
            }

    return {
        "train_defaults": train_defaults,
        "val_defaults": val_defaults,
        "predict_defaults": predict_defaults,
        "family_overrides": family_overrides,
    }
