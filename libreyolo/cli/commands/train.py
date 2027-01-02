"""Train command: train a model on a dataset."""

import math
from pathlib import Path
import time
from typing import Optional

import typer

from ..command_utils import (
    exit_if_out_of_range,
    exit_imgsz_error,
    exit_stage_error,
    exit_with_error,
    get_loaded_model_family,
    get_user_provided_params,
    help_json_callback,
    is_imgsz_error,
    load_model_or_exit,
    model_call_error_code,
    parse_imgsz_str,
    resolve_model_or_exit,
)
from ..config import (
    apply_family_defaults,
    build_family_train_kwargs,
    detect_family_from_checkpoint,
    detect_family_from_model_ref,
    get_model_class,
    get_unsupported_train_params,
)
from ..output import OutputHandler
from ...training.freezing import normalize_freeze_selectors, parse_freeze_spec


_LORA_TRAIN_FAMILIES = {
    "rfdetr",
    "dfine",
    "deim",
    "deimv2",
    "rtdetr",
    "rtdetrv2",
    "rtdetrv4",
    "ec",
    "gtr",
    "convnext",
}

# Always own their train loader; class_balanced never reaches create_dataloader.
# EC / YOLO-NAS are task-dependent and are rejected at trainer setup instead.
_CLASS_BALANCED_UNSUPPORTED_FAMILIES = {
    "dfine",
    "deim",
    "deimv2",
    "fomo",
    "vjepa2",
}


def _model_ref_exists(model_path: str) -> bool:
    path = Path(model_path)
    if path.exists():
        return True
    return path.parent == Path(".") and (Path("weights") / path.name).exists()


# Task heads a D-FINE checkpoint of another task can initialize, and the
# LibreDFINE flag that makes the transfer explicit. GTR only transfers to segment.
_DFINE_TRANSFER_FLAGS = {
    "segment": "allow_detect_to_segment_transfer",
    "pose": "allow_detect_to_pose_transfer",
    "semantic": "allow_detect_to_semantic_transfer",
}


def _create_explicit_task_train_model(
    *,
    family: str | None,
    model_path: str,
    task: str | None,
    resume: bool | str,
    device: str,
    pretrained: bool = True,
    seed: int = 0,
):
    """Build a known architecture when training must not load a checkpoint.

    Scratch training covers every G0/G1/G2 family. The older transfer path below
    remains limited to families that need a task-specific architecture before
    loading their published checkpoint.
    """
    from libreyolo.tasks import normalize_task

    if pretrained is False and not resume:
        from libreyolo.models.registry import group_of

        model_cls = get_model_class(family)
        if model_cls is not None and group_of(family) in {"g0", "g1", "g2"}:
            size = model_cls.detect_size_from_filename(Path(model_path).name)
            if size is None:
                return None
            train_task = (
                normalize_task(task)
                if task is not None
                else model_cls.detect_task_from_filename(Path(model_path).name)
                or model_cls.DEFAULT_TASK
            )
            scratch_kwargs = {}
            variant = model_cls.detect_variant_from_filename(Path(model_path).name)
            if variant is not None:
                scratch_kwargs["weight_variant"] = variant
            return model_cls._from_scratch(
                size=size,
                task=train_task,
                device=device,
                seed=seed,
                **scratch_kwargs,
            )

    if family not in {"yolo9", "rfdetr", "dfine", "gtr"} or resume:
        return None

    if family == "yolo9":
        from libreyolo.models.yolo9.model import LibreYOLO9 as model_cls
    elif family == "dfine":
        from libreyolo.models.dfine.model import LibreDFINE as model_cls
    elif family == "gtr":
        from libreyolo.models.gtr.model import LibreGTR as model_cls
    else:
        from libreyolo.models.rfdetr.model import LibreRFDETR as model_cls

    filename_task = model_cls.detect_task_from_filename(Path(model_path).name)
    train_task = normalize_task(task) if task is not None else filename_task
    if train_task is None:
        return None
    if family == "yolo9" and train_task == "detect":
        return None
    if family == "gtr" and train_task != "segment":
        return None
    if family == "dfine" and train_task not in _DFINE_TRANSFER_FLAGS:
        return None
    if task is None and filename_task == train_task and _model_ref_exists(model_path):
        return None

    size = model_cls.detect_size_from_filename(Path(model_path).name)
    if size is None:
        return None
    if family in ("dfine", "gtr") and train_task in _DFINE_TRANSFER_FLAGS:
        if not _model_ref_exists(model_path):
            # Published weights (LibreDFINEn-seg.pt or a detect checkpoint used
            # as transfer source) must auto-download here; falling through to
            # the scratch path would silently train uninitialized.
            url = model_cls.get_download_url(Path(model_path).name)
            if url:
                from libreyolo.utils.download import download_weights

                dl_path = Path(model_path)
                if dl_path.parent == Path("."):
                    dl_path = Path("weights") / dl_path.name
                download_weights(str(dl_path), size)
                model_path = str(dl_path)
        if _model_ref_exists(model_path):
            # Detect checkpoints are legal segment / pose / semantic training
            # starting points (segment ones too, for semantic), but only as an
            # explicit transfer: the new head starts untrained. Checkpoints of
            # the requested task load normally; the flag is inert for them.
            return model_cls(
                model_path,
                size=size,
                task=train_task,
                device=device,
                **{_DFINE_TRANSFER_FLAGS[train_task]: True},
            )
    if family == "rfdetr" and train_task == "segment":
        # RF-DETR has no detect->segment transfer, so segment training starts
        # from a segment checkpoint; falling through to the scratch path would
        # silently train an untrained mask head. An existing file goes to the
        # loader, whose metadata check rejects a detection checkpoint as a
        # cross-task load. A missing detection name fails before downloading
        # weights that could not be used.
        if not _model_ref_exists(model_path) and filename_task != "segment":
            raise ValueError(
                "RF-DETR has no detect-to-segment transfer. Pass a segment "
                f"checkpoint such as {model_cls.FILENAME_PREFIX}{size}-seg"
                f"{model_cls.WEIGHT_EXT} to train --task segment."
            )
        if not _model_ref_exists(model_path):
            url = model_cls.get_download_url(Path(model_path).name)
            if url:
                from libreyolo.utils.download import download_weights

                dl_path = Path(model_path)
                if dl_path.parent == Path("."):
                    dl_path = Path("weights") / dl_path.name
                download_weights(str(dl_path), size)
                model_path = str(dl_path)
        if _model_ref_exists(model_path):
            return model_cls(
                model_path,
                size=size,
                task=train_task,
                device=device,
            )
    if family == "rfdetr" and train_task == "obb" and _model_ref_exists(model_path):
        return model_cls(
            model_path,
            size=size,
            task=train_task,
            device=device,
            allow_detect_to_obb_transfer=True,
        )
    if family == "rfdetr" and train_task == "pose" and _model_ref_exists(model_path):
        return model_cls(
            model_path,
            size=size,
            task=train_task,
            device=device,
            allow_detect_to_pose_transfer=True,
        )
    extra = (
        {"allow_detect_to_obb_transfer": True}
        if family == "rfdetr" and train_task == "obb"
        else {}
    )
    return model_cls(None, size=size, task=train_task, device=device, **extra)



def _create_rfdetr_obb_from_loaded_detect_model(
    loaded_model,
    *,
    model_path: str,
    device: str,
):
    """Switch an already-loaded RF-DETR detect checkpoint to OBB architecture."""
    if (
        get_loaded_model_family(loaded_model) != "rfdetr"
        or getattr(loaded_model, "task", "detect") != "detect"
    ):
        return None

    from libreyolo.models.rfdetr.model import LibreRFDETR

    return LibreRFDETR(
        model_path,
        size=getattr(loaded_model, "size", None),
        task="obb",
        device=device,
        allow_detect_to_obb_transfer=True,
    )


def _create_rfdetr_pose_from_loaded_detect_model(
    loaded_model,
    *,
    model_path: str,
    device: str,
):
    """Switch an already-loaded RF-DETR detect checkpoint to pose architecture."""
    if (
        get_loaded_model_family(loaded_model) != "rfdetr"
        or getattr(loaded_model, "task", "detect") != "detect"
    ):
        return None

    from libreyolo.models.rfdetr.model import LibreRFDETR

    return LibreRFDETR(
        model_path,
        size=getattr(loaded_model, "size", None),
        task="pose",
        device=device,
        allow_detect_to_pose_transfer=True,
    )


def _create_dfine_task_from_loaded_model(
    loaded_model,
    *,
    task: str,
    model_path: str,
    device: str,
):
    """Switch an already-loaded D-FINE/GTR checkpoint to another task's architecture.

    Detect weights start segment, pose or semantic training; segment weights
    also start semantic training (the mask fuser carries over). GTR only
    switches detect to segment.
    """
    family = get_loaded_model_family(loaded_model)
    loaded_task = getattr(loaded_model, "task", "detect")
    if family == "gtr":
        if (loaded_task, task) != ("detect", "segment"):
            return None
        from libreyolo.models.gtr.model import LibreGTR as model_cls
    elif family == "dfine":
        sources = ("detect", "segment") if task == "semantic" else ("detect",)
        if task not in _DFINE_TRANSFER_FLAGS or loaded_task not in sources:
            return None
        from libreyolo.models.dfine.model import LibreDFINE as model_cls
    else:
        return None

    return model_cls(
        model_path,
        size=getattr(loaded_model, "size", None),
        task=task,
        device=device,
        **{_DFINE_TRANSFER_FLAGS[task]: True},
    )


def _create_yolo9_task_from_loaded_model(loaded_model, task: str, device: str):
    if get_loaded_model_family(loaded_model) != "yolo9":
        return None

    from libreyolo.models.yolo9.model import LibreYOLO9

    if task not in LibreYOLO9.SUPPORTED_TASKS:
        return None
    size = getattr(loaded_model, "size", None)
    if size is None:
        return None
    return LibreYOLO9(None, size=size, task=task, device=device)


def _names_a_task_metric(name: str | None) -> bool:
    """Whether a run picked its best epoch on a non-mAP metric (mIoU, top-1, ...)."""
    return bool(name) and name.startswith("metrics/") and "mAP" not in name


def _resolve_train_task(
    normalized_task: str | None, loaded_model, family: str | None, model_path: str
) -> str | None:
    """Best-effort task for CLI-name resolution (classification vs the rest).

    An explicit ``task=`` wins, then the loaded model, then the family class's
    filename convention / default task (the dry-run path never loads a model).
    """
    if normalized_task is not None:
        return normalized_task
    if loaded_model is not None:
        loaded_task = getattr(loaded_model, "task", None)
        if loaded_task is not None:
            return loaded_task
    model_cls = get_model_class(family) if family is not None else None
    if model_cls is None:
        return None
    from_name = model_cls.detect_task_from_filename(Path(model_path).name)
    return from_name or getattr(model_cls, "DEFAULT_TASK", None)


def _family_config_has_field(family: str | None, field_name: str) -> bool:
    """Whether ``family``'s training config declares ``field_name``.

    Unknown families (not resolved before the model loads) pass; the loaded
    family is checked again before training.
    """
    if family is None:
        return True
    from dataclasses import fields

    from ..config import get_train_config_class

    return any(f.name == field_name for f in fields(get_train_config_class(family)))


def _should_use_yolo9_path_as_transfer(model_path: str, task: str | None) -> bool:
    if task is None or not Path(model_path).exists():
        return False

    from libreyolo.models.yolo9.model import LibreYOLO9

    filename_task = LibreYOLO9.detect_task_from_filename(Path(model_path).name)
    return filename_task != task


def _resolve_resume_load_target(
    out: OutputHandler,
    *,
    model: str,
    model_path: str,
    resume_path: str | None,
) -> tuple[str, str]:
    """Return ``(display_model, load_path)`` for loading before training.

    When resuming from an explicit checkpoint path, load that checkpoint
    directly instead of resolving or downloading ``--model``.
    """
    if resume_path is None:
        return model, model_path
    if not Path(resume_path).is_file():
        exit_with_error(
            out,
            "checkpoint_not_found",
            f"Resume checkpoint not found: {resume_path}",
            suggestion=(
                "Resume a run from its checkpoint: "
                "model=<run>/weights/last.pt resume=true."
            ),
        )
    return resume_path, resume_path


def _exit_if_resume_family_mismatch(
    out: OutputHandler,
    *,
    model: str,
    resume_path: str | None,
    requested_family: str | None,
    loaded_family: str | None,
    model_provided: bool,
) -> None:
    if (
        resume_path is not None
        and model_provided
        and requested_family is not None
        and loaded_family is not None
        and loaded_family != requested_family
    ):
        exit_with_error(
            out,
            "model_family_mismatch",
            f"Resume checkpoint '{resume_path}' has family '{loaded_family}', "
            f"which does not match requested model '{model}' ('{requested_family}').",
        )


def train_cmd(
    data: str = typer.Option(
        ..., help="Path to dataset YAML (YOLO format, e.g. coco8.yaml)"
    ),
    model: str = typer.Option("libreyolo26-n", help="Model name or path to weights"),
    task: Optional[str] = typer.Option(
        None,
        help=(
            "Explicit task override: detect, segment, semantic, pose, classify, "
            "gaze, obb, point, depth"
        ),
    ),
    # Training
    epochs: int = typer.Option(300, help="Training epochs"),
    batch: int = typer.Option(16, help="Global batch size, split across GPUs under DDP"),
    imgsz: str = typer.Option("640", help="Training image size: 640 (square) or 480x640 (HxW)"),
    device: str = typer.Option("auto", help="Device: 0, cpu, mps, auto"),
    workers: int = typer.Option(4, help="Dataloader workers"),
    cache: str = typer.Option(
        "false", help="Cache images to speed dataloading: ram, disk, true, false"
    ),
    min_samples: int = typer.Option(
        0,
        help="Epoch-length floor for tiny datasets: when the dataset has "
        "fewer images, draw this many samples per epoch with replacement "
        "(0 = off)",
    ),
    class_balanced: bool = typer.Option(
        False,
        "--class-balanced/--no-class-balanced",
        help="LVIS-style repeat-factor sampling for long-tailed datasets "
        "(default: off)",
    ),
    cls_pw: float = typer.Option(
        0.0,
        min=0.0,
        max=1.0,
        help="Classification inverse-frequency weighting power: 0 off, 1 full "
        "(mean-one class weights; cannot combine with class_weights=True)",
    ),
    class_weights: bool = typer.Option(
        False,
        "--class-weights/--no-class-weights",
        help="Legacy sample-normalized classification loss weights (default: off)",
    ),
    single_cls: bool = typer.Option(
        False,
        "--single-cls/--no-single-cls",
        help="Train a G0/G1 detector with every label remapped to class 0",
    ),
    classes: Optional[str] = typer.Option(
        None,
        help="Train a G0/G1 detector on only these original dataset class "
        "ids, comma-separated (e.g. '0,3,5'); every other class is dropped "
        "as if unlabeled. Ids are kept as-is, not compacted",
    ),
    average_best: int = typer.Option(
        0,
        help="Uniform-average the N best checkpoints by the watched metric "
        "into weights/average.pt at the end of training (0 = off)",
    ),
    export_check: bool = typer.Option(
        False,
        "--export-check/--no-export-check",
        help="Export ONNX before epoch 1 and fail the run if export breaks "
        "(default: off)",
    ),
    precise_bn: int = typer.Option(
        0,
        help="Recompute BatchNorm running stats from this many train images "
        "after the last epoch (0 = off)",
    ),
    aux_weight: Optional[float] = typer.Option(
        None,
        help="YOLO9 only: PGI auxiliary-branch loss weight. Unset: 0.25 when "
        "the weights carry PGI tensors or training starts from scratch, "
        "otherwise no branch. A positive value attaches a branch; 0 trains "
        "the main head only. Resumed runs keep their checkpoint's PGI setup",
    ),
    seed: int = typer.Option(0, help="Random seed"),
    resume: str = typer.Option("", help="Resume training: true, or path to checkpoint"),
    amp: bool = typer.Option(True, help="Automatic Mixed Precision"),
    amp_dtype: str = typer.Option(
        "float16", help="CUDA AMP dtype: float16 or bfloat16"
    ),
    cuda_graph: bool = typer.Option(
        False,
        "--cuda-graph",
        help=(
            "Capture the training forward/backward into CUDA graphs "
            "(single-GPU, supported families only; others run eager)"
        ),
    ),
    compile: str = typer.Option(
        "false",
        help=(
            "torch.compile the training network: true, false, default, "
            "reduce-overhead, max-autotune, max-autotune-no-cudagraphs "
            "(single CUDA GPU; other runs train eager with a warning)"
        ),
    ),
    pretrained: bool = typer.Option(True, help="Use pretrained weights"),
    lora: bool = typer.Option(
        False,
        "--lora",
        help="Enable LoRA fine-tuning for supported transformer families",
    ),
    freeze: str = typer.Option(
        "",
        help="Freeze layers: int count, list of indices, or module name(s)",
    ),
    # Distillation
    distill_model: str = typer.Option(
        "",
        help="Teacher for knowledge distillation: a detector checkpoint, or a "
        "foundation-teacher id (e.g. 'dinov2') for backbone feature distillation",
    ),
    dis: Optional[float] = typer.Option(
        None,
        help="Distillation loss weight (default: per-loss-type published default)",
    ),
    distill_loss_type: str = typer.Option(
        "mgd",
        help="Distillation feature loss for detector teachers: mgd, cwd "
        "(foundation teachers always use feat_mse)",
    ),
    # Optimizer
    optimizer: str = typer.Option("sgd", help="Optimizer: sgd, adam, adamw"),
    lr0: float = typer.Option(0.01, help="Initial learning rate"),
    momentum: float = typer.Option(0.937, help="SGD momentum / Adam beta1"),
    weight_decay: float = typer.Option(5e-4, help="L2 regularization"),
    nesterov: bool = typer.Option(True, help="Nesterov momentum"),
    clip_max_norm: Optional[float] = typer.Option(
        None,
        help="Clip the gradient L2 norm to this value before each optimizer "
        "step; 0 disables clipping (default: the family's value, 10 for YOLO9)",
    ),
    backbone_lr_mult: Optional[float] = typer.Option(
        None,
        help="Learning rate of the backbone as a factor of lr0 "
        "(default: the family's value, 0.15 for LibreYOLO26)",
    ),
    neck_lr_mult: Optional[float] = typer.Option(
        None,
        help="Learning rate of the neck as a factor of lr0 "
        "(default: the family's value, 0.5 for LibreYOLO26)",
    ),
    # Scheduler
    scheduler: str = typer.Option("yoloxwarmcos", help="LR schedule type"),
    warmup_epochs: int = typer.Option(5, help="Warmup duration"),
    warmup_lr_start: float = typer.Option(0.0, help="Initial warmup LR"),
    min_lr_ratio: float = typer.Option(0.05, help="Minimum LR ratio"),
    lr_drop: int = typer.Option(100, help="RF-DETR step LR drop epoch"),
    # Augmentation
    mosaic: float = typer.Option(1.0, help="Mosaic probability"),
    mixup: float = typer.Option(1.0, help="Mixup probability"),
    hsv_prob: float = typer.Option(1.0, help="HSV jitter probability"),
    flip_prob: float = typer.Option(0.5, help="Horizontal flip probability"),
    fliplr: Optional[float] = typer.Option(
        None, help="Horizontal flip probability (ecosystem alias of flip_prob)"
    ),
    flipud: float = typer.Option(0.0, help="Vertical flip probability"),
    degrees: float = typer.Option(10.0, help="Rotation +/- degrees"),
    translate: float = typer.Option(0.1, help="Translation ratio"),
    shear: float = typer.Option(2.0, help="Shear angle"),
    mosaic_scale: str = typer.Option("(0.1,2.0)", help="Mosaic scale range"),
    mixup_scale: str = typer.Option("(0.5,1.5)", help="Mixup scale range"),
    no_aug_epochs: int = typer.Option(
        15, help="Disable augmentation for final N epochs"
    ),
    # Classification augmentation pack (detection families ignore these)
    auto_augment: Optional[str] = typer.Option(
        None,
        help="Classification auto-augment policy: randaugment, autoaugment, "
        "augmix (default: none)",
    ),
    erasing: float = typer.Option(
        0.0, help="Classification RandomErasing probability, 0 <= erasing < 1"
    ),
    cutmix: float = typer.Option(
        0.0,
        help="Classification CutMix probability (soft labels)",
    ),
    scale: str = typer.Option(
        "0.5",
        help="Classification RandomResizedCrop area range: a float lower bound "
        "or an explicit (min,max)",
    ),
    crop_pct: Optional[float] = typer.Option(
        None,
        help="Classification eval resize ratio before the center crop "
        "(default: the model family's native value)",
    ),
    # EMA
    ema: bool = typer.Option(True, help="Exponential Moving Average"),
    ema_decay: float = typer.Option(0.9998, help="EMA decay factor"),
    # Validation
    val: bool = typer.Option(True, help="Validate during training"),
    eval_interval: int = typer.Option(10, help="Validate every N epochs"),
    max_det: int = typer.Option(
        300, help="Maximum predictions per image after validation NMS"
    ),
    eval_max_det: Optional[int] = typer.Option(
        None,
        help="COCO evaluator cap (default: pycocotools AP@100)",
    ),
    faster_coco_eval: bool = typer.Option(
        True,
        "--faster-coco-eval/--no-faster-coco-eval",
        help="Use the faster-coco-eval C++ backend for validation COCO metrics "
        "(default: on when installed; falls back to pycocotools)",
    ),
    save_plots: bool = typer.Option(
        False, help="Save final validation plots during training"
    ),
    plot_samples: int = typer.Option(
        8,
        help="Sample images in the validation sample plot: 0 for none, "
        "-1 for every validated image (does not change the metrics)",
    ),
    patience: int = typer.Option(50, help="Early stopping patience (0=disabled)"),
    # Output
    project: str = typer.Option("runs/train", help="Output directory root"),
    name: str = typer.Option("exp", help="Experiment name"),
    exist_ok: bool = typer.Option(False, help="Reuse existing output directory"),
    save_period: int = typer.Option(10, help="Save checkpoint every N epochs"),
    log_interval: int = typer.Option(10, help="Log loss every N batches"),
    allow_download_scripts: bool = typer.Option(
        False,
        "--allow-download-scripts",
        help="Allow embedded Python in dataset YAML download blocks",
    ),
    # Agent flags
    json_output: bool = typer.Option(False, "--json", help="JSON output to stdout"),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress stderr"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate without executing"),
    help_json: bool = typer.Option(
        False,
        "--help-json",
        is_eager=True,
        callback=help_json_callback,
        help="Dump command schema as JSON",
    ),
) -> None:
    """Train a detection model on a dataset."""
    import ast

    out = OutputHandler(json_mode=json_output, quiet=quiet)
    exit_if_out_of_range(out, epochs=epochs, batch=batch, autobatch=True)

    user_provided = get_user_provided_params()
    normalized_task = None
    if task is not None:
        from libreyolo.tasks import normalize_task

        try:
            normalized_task = normalize_task(task)
        except ValueError as e:
            exit_with_error(out, "config_type_error", str(e))

    # Parse tuple/list strings
    try:
        from libreyolo.utils.amp import normalize_amp_dtype
        from libreyolo.training.config import (
            normalize_compile,
            validate_class_weighting,
        )

        cls_pw = validate_class_weighting(cls_pw, class_weights)
        amp_dtype = normalize_amp_dtype(amp_dtype)
        compile_val = normalize_compile(compile)
        from libreyolo.data.augment.classify import (
            normalize_auto_augment,
            normalize_crop_scale,
        )

        auto_augment = normalize_auto_augment(auto_augment)
        if not 0.0 <= erasing < 1.0:
            raise ValueError(f"erasing must be in [0, 1), got {erasing}")
        if fliplr is not None:
            # Ecosystem spelling of flip_prob; an explicit value wins.
            flip_prob = fliplr
            user_provided.add("flip_prob")
        for knob_name, knob_value in (
            ("flip_prob", flip_prob),
            ("flipud", flipud),
            ("cutmix", cutmix),
        ):
            if not 0.0 <= knob_value <= 1.0:
                raise ValueError(f"{knob_name} must be in [0, 1], got {knob_value}")
        scale_val = normalize_crop_scale(
            ast.literal_eval(scale) if isinstance(scale, str) else scale
        )
        if crop_pct is not None and not 0.0 < crop_pct <= 1.0:
            raise ValueError(f"crop_pct must be in (0, 1], got {crop_pct}")
        if max_det < 1:
            raise ValueError(f"max_det must be >= 1, got {max_det}")
        if eval_max_det is not None and eval_max_det < 1:
            raise ValueError(
                f"eval_max_det must be >= 1, got {eval_max_det}"
            )
        mosaic_scale_val = (
            ast.literal_eval(mosaic_scale)
            if isinstance(mosaic_scale, str)
            else mosaic_scale
        )
        mixup_scale_val = (
            ast.literal_eval(mixup_scale)
            if isinstance(mixup_scale, str)
            else mixup_scale
        )
        freeze_val = parse_freeze_spec(freeze)
        normalize_freeze_selectors(freeze_val)
    except (TypeError, ValueError, SyntaxError) as e:
        exit_with_error(out, "config_type_error", f"Invalid train option value: {e}")

    # Parse cache (can be "ram"/"disk" or a bool string)
    cache_val: bool | str = False
    cache_str = cache.strip().lower()
    if cache_str in ("ram", "disk"):
        cache_val = cache_str
    elif cache_str in ("true", "1", "yes"):
        cache_val = True
    elif cache_str in ("false", "0", "no", ""):
        cache_val = False
    else:
        exit_with_error(
            out,
            "config_type_error",
            f"Invalid cache value: {cache}. Use ram, disk, true, or false.",
        )

    # Parse resume (can be "true"/"false" or a path)
    resume_val: bool | str = False
    if resume:
        if resume.lower() == "true":
            resume_val = True
        elif resume.lower() == "false":
            resume_val = False
        else:
            resume_val = resume

    resume_path = resume_val if isinstance(resume_val, str) else None
    if resume_path is not None and "model" not in user_provided:
        if not dry_run and not Path(resume_path).is_file():
            exit_with_error(
                out,
                "checkpoint_not_found",
                f"Resume checkpoint not found: {resume_path}",
                suggestion=(
                    "Resume a run from its checkpoint: "
                    "model=<run>/weights/last.pt resume=true."
                ),
            )
        model = resume_path
        model_path = resume_path
    else:
        model_path = resolve_model_or_exit(out, model)
    family = detect_family_from_model_ref(
        model,
        model_path,
        inspect_checkpoint=dry_run or bool(single_cls or classes),
    )
    requested_family = family

    if single_cls or classes:
        # Gate before the model is constructed: building it can fetch weights
        # (an explicit task derives a task-suffixed checkpoint name), and a
        # rejected combination must not pay for a download first.
        from libreyolo.models.registry import group_of

        selected_task = normalized_task
        model_cls = get_model_class(family) if family is not None else None
        if selected_task is None and model_cls is not None:
            selected_task = (
                model_cls.detect_task_from_filename(Path(model_path).name)
                or model_cls.DEFAULT_TASK
            )
        group = group_of(family) if family is not None else None
        if group not in {"g0", "g1"} or selected_task != "detect":
            exit_with_error(
                out,
                "config_unsupported",
                "single_cls=True and classes=... are supported only for "
                f"G0/G1 detection models; got family={family!r} ({group}), "
                f"task={selected_task!r}.",
            )

    # A multi-GPU spec (device=0,1) is for train(), which launches the ranks;
    # the model itself is built on the first of those devices.
    from libreyolo.training.distributed import parse_device_arg

    if isinstance(device, str) and device.strip().startswith("["):
        # device=[0,1] means the same GPUs as device=0,1.
        device = device.strip().strip("[]").replace(" ", "")
    requested_gpus = parse_device_arg(device)
    model_device = f"cuda:{requested_gpus[0]}" if len(requested_gpus) > 1 else device

    loaded_model = None
    train_pretrained = pretrained
    if (
        requested_family is None
        and resume_path is not None
        and "model" in user_provided
        and not dry_run
        and Path(model_path).is_file()
        and (
            not Path(resume_path).is_file()
            or Path(model_path).resolve() != Path(resume_path).resolve()
        )
    ):
        requested_family = detect_family_from_checkpoint(model_path)
    if family is None and not dry_run:
        load_ref, load_path = _resolve_resume_load_target(
            out, model=model, model_path=model_path, resume_path=resume_path
        )
        loaded_model = load_model_or_exit(
            out=out, model=load_ref, model_path=load_path, device=model_device
        )
        family = get_loaded_model_family(loaded_model)
        _exit_if_resume_family_mismatch(
            out,
            model=model,
            resume_path=resume_path,
            requested_family=requested_family,
            loaded_family=family,
            model_provided="model" in user_provided,
        )
    if train_pretrained is False and resume_val:
        from libreyolo.models.registry import group_of

        if group_of(family) in {"g0", "g1", "g2"}:
            exit_with_error(
                out,
                "config_unsupported",
                "pretrained=false cannot be combined with resume.",
            )
    if loaded_model is None:
        try:
            loaded_model = _create_explicit_task_train_model(
                family=family,
                model_path=model_path,
                task=normalized_task,
                resume=resume_val,
                device=model_device,
                pretrained=train_pretrained,
                seed=seed,
            )
        except ValueError as exc:
            exit_with_error(out, "config_unsupported", str(exc))
        if loaded_model is not None and train_pretrained is False:
            # The architecture was seeded and built through _from_scratch().
            # Do not rebuild it a second time in the public train wrapper.
            train_pretrained = None
        if (
            loaded_model is not None
            and family == "yolo9"
            and train_pretrained is True
            and _should_use_yolo9_path_as_transfer(model_path, normalized_task)
        ):
            train_pretrained = model_path
    elif normalized_task is not None:
        loaded_task = getattr(loaded_model, "task", "detect")
        if loaded_task != normalized_task:
            replacement = None
            if not resume_val:
                replacement = _create_yolo9_task_from_loaded_model(
                    loaded_model,
                    normalized_task,
                    device=model_device,
                )
                if replacement is None and normalized_task == "obb":
                    replacement = _create_rfdetr_obb_from_loaded_detect_model(
                        loaded_model,
                        model_path=model_path,
                        device=model_device,
                    )
                if replacement is None and normalized_task == "pose":
                    replacement = _create_rfdetr_pose_from_loaded_detect_model(
                        loaded_model,
                        model_path=model_path,
                        device=model_device,
                    )
                if replacement is None and normalized_task in _DFINE_TRANSFER_FLAGS:
                    replacement = _create_dfine_task_from_loaded_model(
                        loaded_model,
                        task=normalized_task,
                        model_path=model_path,
                        device=model_device,
                    )
            if replacement is None:
                exit_with_error(
                    out,
                    "config_unsupported",
                    f"Loaded model task '{loaded_task}' does not match requested task "
                    f"'{normalized_task}'.",
                )
            loaded_model = replacement
            if train_pretrained is True and get_loaded_model_family(loaded_model) == "yolo9":
                train_pretrained = model_path

    # All training params in CLI-facing names (single source of truth).
    # build_train_kwargs() maps these to TrainConfig field names automatically.
    try:
        parsed_imgsz = parse_imgsz_str(imgsz)
    except ValueError as exc:
        exit_with_error(out, "invalid_imgsz", str(exc))

    params = {
        "epochs": epochs,
        "batch": batch,
        "imgsz": parsed_imgsz,
        "device": device,
        "workers": workers,
        "cache": cache_val,
        "min_samples": min_samples,
        "class_balanced": class_balanced,
        "class_weights": class_weights,
        "cls_pw": cls_pw,
        "single_cls": single_cls,
        "classes": classes,
        "average_best": average_best,
        "export_check": export_check,
        "precise_bn": precise_bn,
        "seed": seed,
        "resume": resume_val,
        "amp": amp,
        "amp_dtype": amp_dtype,
        "cuda_graph": cuda_graph,
        "compile": compile_val,
        "lora": lora,
        "freeze": freeze_val,
        "optimizer": optimizer,
        "lr0": lr0,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "nesterov": nesterov,
        "distill_model": distill_model or None,
        "dis": dis,
        "distill_loss_type": distill_loss_type,
        "scheduler": scheduler,
        "warmup_epochs": warmup_epochs,
        "warmup_lr_start": warmup_lr_start,
        "min_lr_ratio": min_lr_ratio,
        "lr_drop": lr_drop,
        "mosaic": mosaic,
        "mixup": mixup,
        "hsv_prob": hsv_prob,
        "flip_prob": flip_prob,
        "flipud": flipud,
        "degrees": degrees,
        "translate": translate,
        "shear": shear,
        "mosaic_scale": mosaic_scale_val,
        "mixup_scale": mixup_scale_val,
        "no_aug_epochs": no_aug_epochs,
        "auto_augment": auto_augment,
        "erasing": erasing,
        "cutmix": cutmix,
        "scale": scale_val,
        "crop_pct": crop_pct,
        "ema": ema,
        "ema_decay": ema_decay,
        "eval_interval": eval_interval,
        "max_det": max_det,
        "eval_max_det": eval_max_det,
        "faster_coco_eval": faster_coco_eval,
        "save_plots": save_plots,
        "plot_samples": plot_samples,
        "patience": patience,
        "project": project,
        "name": name,
        "exist_ok": exist_ok,
        "save_period": save_period,
        "log_interval": log_interval,
        "allow_download_scripts": allow_download_scripts,
    }
    train_task = _resolve_train_task(normalized_task, loaded_model, family, model_path)
    if family:
        params = apply_family_defaults(
            params, family, "train", user_provided=user_provided, task=train_task
        )

    if train_task == "classify" and "mixup" not in user_provided:
        # The Typer default (1.0) is the detection mixup_prob default. On a
        # classification model the CLI ``mixup`` is the batch-MixUp knob,
        # which is off unless requested.
        params["mixup"] = 0.0
    if train_task == "classify":
        from libreyolo.data.augment.classify import validate_mix_probabilities

        try:
            validate_mix_probabilities(params["mixup"], params["cutmix"])
        except ValueError as exc:
            exit_with_error(out, "config_type_error", f"Invalid train option value: {exc}")

    from libreyolo.data.event_histogram import (
        apply_histogram_cli_defaults,
        histogram_recipe_defaults,
    )

    try:
        histogram_input = apply_histogram_cli_defaults(
            params, data=data, family=family, user_provided=user_provided
        )
    except ValueError as exc:
        exit_with_error(out, "config_unsupported", str(exc))

    if params["lora"] and family is not None and family not in _LORA_TRAIN_FAMILIES:
        exit_with_error(
            out,
            "config_unsupported",
            f"LoRA fine-tuning (lora=True) is not supported for {family}.",
            suggestion=(
                "Use a supported family (RF-DETR, D-FINE, DEIM, DEIMv2, "
                "RT-DETR v1/v2/v4, EC, GTR, ConvNeXt) or remove --lora."
            ),
        )

    # Warn when explicitly-set params are ignored by the selected family
    # (spec-driven; see libreyolo/data/augment/spec.py).
    ignored_warnings = []
    unsupported_params = get_unsupported_train_params(family, task=train_task)
    if unsupported_params:
        for param_name in unsupported_params:
            if param_name in user_provided:
                ignored_warnings.append(param_name)
        if ignored_warnings:
            from libreyolo.data.augment.spec import display_name

            out.progress(
                f"Warning: {display_name(family)} ignores these parameters: "
                f"{', '.join(sorted(ignored_warnings))}"
            )

    if (
        family in _CLASS_BALANCED_UNSUPPORTED_FAMILIES
        and "class_balanced" in user_provided
        and params.get("class_balanced")
    ):
        exit_with_error(
            out,
            "config_unsupported",
            f"class_balanced=True is not supported for {family}.",
            suggestion=(
                "This family builds its own dataloader. Use a family that "
                "trains through the shared detection sampler (e.g. YOLO9), "
                "or omit class_balanced."
            ),
        )

    if clip_max_norm is not None:
        if not math.isfinite(clip_max_norm) or clip_max_norm < 0:
            exit_with_error(
                out,
                "config_type_error",
                f"clip_max_norm must be a finite number >= 0, got {clip_max_norm}.",
            )
        if not _family_config_has_field(family, "clip_max_norm"):
            exit_with_error(
                out,
                "config_unsupported",
                f"clip_max_norm is not supported for family={family!r}.",
            )

    lr_mults = {
        key: value
        for key, value in (("backbone_lr_mult", backbone_lr_mult), ("neck_lr_mult", neck_lr_mult))
        if value is not None
    }
    for key, value in lr_mults.items():
        if not math.isfinite(value) or value < 0:
            exit_with_error(out, "config_type_error", f"{key} must be a finite number >= 0, got {value}.")
        if not _family_config_has_field(family, key):
            exit_with_error(out, "config_unsupported", f"{key} is not supported for family={family!r}.")

    # Dry run: validate and show resolved config
    if dry_run:
        resolved_config = {
            "model": model,
            "data": data,
            "epochs": params["epochs"],
            "batch": params["batch"],
            "imgsz": params["imgsz"],
            "optimizer": params["optimizer"],
            "lr0": params["lr0"],
            "momentum": params["momentum"],
            "scheduler": params["scheduler"],
            "amp": params["amp"],
            "amp_dtype": params["amp_dtype"],
            "compile": params["compile"],
            "max_det": params["max_det"],
            "class_balanced": params["class_balanced"],
            "class_weights": params["class_weights"],
            "cls_pw": params["cls_pw"],
            "single_cls": params["single_cls"],
            "classes": params["classes"],
            "average_best": params["average_best"],
            "export_check": params["export_check"],
            "precise_bn": params["precise_bn"],
        }
        if params.get("freeze") is not None:
            resolved_config["freeze"] = params["freeze"]
        if params.get("lora"):
            resolved_config["lora"] = True
        if params.get("distill_model"):
            resolved_config["distill_model"] = params["distill_model"]
            resolved_config["distill_loss_type"] = params["distill_loss_type"]
            if params.get("dis") is not None:
                resolved_config["dis"] = params["dis"]
        if normalized_task is not None:
            resolved_config["task"] = normalized_task
        if family == "rfdetr":
            resolved_config = {
                "model": model,
                "data": data,
                "epochs": params["epochs"],
                "batch": params["batch"],
                "lr0": params["lr0"],
                "workers": params["workers"],
                "weight_decay": params["weight_decay"],
                "eval_interval": params["eval_interval"],
                "warmup_epochs": params["warmup_epochs"],
                "lr_drop": params["lr_drop"],
                "ema": params["ema"],
                "ema_decay": params["ema_decay"],
                "amp": params["amp"],
                "amp_dtype": params["amp_dtype"],
                "compile": params["compile"],
                "max_det": params["max_det"],
                "save_period": params["save_period"],
                "lora": params["lora"],
                "class_balanced": params["class_balanced"],
                "class_weights": params["class_weights"],
                "cls_pw": params["cls_pw"],
                "single_cls": params["single_cls"],
                "classes": params["classes"],
                "average_best": params["average_best"],
                "export_check": params["export_check"],
                "precise_bn": params["precise_bn"],
            }
            if params.get("freeze") is not None:
                resolved_config["freeze"] = params["freeze"]
            if normalized_task is not None:
                resolved_config["task"] = normalized_task
        if params["eval_max_det"] is not None:
            resolved_config["eval_max_det"] = params["eval_max_det"]
        if clip_max_norm is not None:
            resolved_config["clip_max_norm"] = clip_max_norm
        resolved_config.update(lr_mults)

        data_out = {
            "valid": True,
            "mode": "train",
            "model_family": family or "auto-detect",
            "resolved_config": resolved_config,
        }
        if not json_output:
            import yaml

            data_out["_human_text"] = (
                f"Dry run: resolved config for {model}:\n"
                + yaml.dump(data_out["resolved_config"], default_flow_style=False)
            )
        out.result(data_out)
        return

    if allow_download_scripts:
        out.warning(
            "Dataset download scripts are enabled. Embedded Python from the dataset YAML may execute locally."
        )

    # Load model
    if loaded_model is None:
        load_ref, load_path = _resolve_resume_load_target(
            out, model=model, model_path=model_path, resume_path=resume_path
        )
        load_kwargs = {
            "out": out,
            "model": load_ref,
            "model_path": load_path,
            "device": model_device,
        }
        if normalized_task is not None:
            load_kwargs["task"] = normalized_task
        loaded_model = load_model_or_exit(**load_kwargs)
    loaded_family = get_loaded_model_family(loaded_model) or family
    _exit_if_resume_family_mismatch(
        out,
        model=model,
        resume_path=resume_path,
        requested_family=requested_family,
        loaded_family=loaded_family,
        model_provided="model" in user_provided,
    )

    # Build training kwargs, with family-specific translation where needed.
    train_task = _resolve_train_task(
        normalized_task, loaded_model, loaded_family, model_path
    )
    train_kwargs = build_family_train_kwargs(
        params,
        loaded_family,
        model_path=model_path,
        user_provided=user_provided,
        task=train_task,
    )
    if aux_weight is not None:
        if loaded_family != "yolo9":
            exit_with_error(
                out,
                "config_unsupported",
                f"aux_weight applies to YOLO9 only; got family={loaded_family!r}.",
            )
        train_kwargs["aux_weight"] = aux_weight
    if clip_max_norm is not None:
        if not _family_config_has_field(loaded_family, "clip_max_norm"):
            exit_with_error(
                out,
                "config_unsupported",
                f"clip_max_norm is not supported for family={loaded_family!r}.",
            )
        train_kwargs["clip_max_norm"] = clip_max_norm
    for key in lr_mults:
        if not _family_config_has_field(loaded_family, key):
            exit_with_error(out, "config_unsupported", f"{key} is not supported for family={loaded_family!r}.")
    train_kwargs.update(lr_mults)
    if histogram_input:
        train_kwargs.update(histogram_recipe_defaults(family))
    # loaded_model already carries its checkpoint weights (from model_path or
    # resume_path), so do not forward the default pretrained=True: YOLO9/YOLO7
    # interpret pretrained=True as a transfer reload from default Hub weights,
    # which would download and overwrite a local custom checkpoint. Still
    # forward pretrained=False (scratch reset), explicit transfer paths, or an
    # explicit pretrained=True combined with resume so train() can reject it.
    if train_pretrained is False or isinstance(train_pretrained, str):
        train_kwargs["pretrained"] = train_pretrained  # Not in TrainConfig
    elif (
        train_pretrained is True
        and resume_val
        and "pretrained" in user_provided
        and loaded_family != "rfdetr"
    ):
        train_kwargs["pretrained"] = True  # Not in TrainConfig
    if not val:
        train_kwargs["eval_interval"] = 0
    elif resume_val and "val" in user_provided:
        # A resume restores the run's saved eval_interval; an explicit
        # val=true must reach train() to turn validation back on.
        train_kwargs["val"] = True

    # Run training
    if resume_val:
        out.progress(f"Resuming training of {model} on {data}...")
    else:
        out.progress(f"Training {model} on {data} for {params['epochs']} epochs...")
    t0 = time.time()
    try:
        results = loaded_model.train(data=data, **train_kwargs)
    except FileNotFoundError as e:
        if "checkpoint not found" in str(e).lower():
            exit_with_error(
                out,
                "checkpoint_not_found",
                str(e),
                suggestion=(
                    "Resume a run from its checkpoint: "
                    "model=<run>/weights/last.pt resume=true."
                    if resume_val
                    else None
                ),
            )
        exit_with_error(
            out,
            "data_not_found",
            str(e),
            suggestion=f"Check that '{data}' exists and is a valid YOLO-format dataset YAML.",
        )
    except Exception as e:
        if "imgsz" in user_provided and is_imgsz_error(e):
            exit_imgsz_error(out, e)
        exit_stage_error(
            out, stage="Training", detail=e, code=model_call_error_code(e)
        )

    training_hours = (time.time() - t0) / 3600

    # Build output
    epochs_completed = params["epochs"]
    epoch_losses = results.get("epoch_losses")
    if isinstance(epoch_losses, (list, tuple)):
        epochs_completed = len(epoch_losses)
    best_mAP50 = results.get("best_mAP50", None)
    best_mAP50_95 = results.get("best_mAP50_95", None)
    best_metric_name = results.get("best_metric_name")
    best_epoch = results.get("best_epoch", None)
    save_dir = results.get("save_dir") or results.get(
        "output_dir", f"{project}/{params['name']}"
    )
    best_weights = results.get("best_checkpoint")
    last_weights = results.get("last_checkpoint")

    data_out = {
        "status": "complete",
        "model": model,
        "model_family": loaded_family,
        "data": data,
        "device": str(loaded_model.device),
        "epochs_completed": epochs_completed,
        "best_epoch": best_epoch,
        "best_metrics": (
            {"mAP50": best_mAP50, "mAP50_95": best_mAP50_95}
            if best_mAP50 is not None
            else None
        ),
        "best_metric_name": best_metric_name,
        "best_weights": best_weights,
        "last_weights": last_weights,
        "training_time_hours": round(training_hours, 2),
        "save_dir": str(save_dir),
    }

    if not json_output:
        lines = [
            f"Training complete: {epochs_completed} epochs in {training_hours:.2f}h",
        ]
        if best_mAP50 is not None and _names_a_task_metric(best_metric_name):
            # Classify, semantic, depth and restore runs select on one metric
            # (top-1, mIoU, ...), which the mAP fields only carry.
            lines.append(
                f"Best results at epoch {best_epoch}:\n"
                f"  {best_metric_name.rsplit('/', 1)[-1]}: {best_mAP50_95:.4f}"
            )
        elif best_mAP50 is not None:
            lines.append(
                f"Best results at epoch {best_epoch}:\n"
                f"  mAP50: {best_mAP50:.4f}  mAP50-95: {best_mAP50_95:.4f}"
            )
        if best_weights:
            lines.append(f"Weights saved to: {best_weights}")
        else:
            lines.append(f"Artifacts saved to: {save_dir}")
        data_out["_human_text"] = "\n".join(lines)

    out.result(data_out)
