"""Declarative augmentation-knob spec: which family honors which knob.

This module is the single source of truth for how each trainable model family
treats the augmentation knobs on :class:`~libreyolo.training.config.TrainConfig`.
It is a plain-Python table (no torch/cv2 imports) derived by reading each
family's trainer + transform + dataset-wrapper code, and it is pinned to
reality by ``tests/unit/test_augment_spec.py``, which asserts the claimed
statuses against the actual pipeline plumbing.

Consumers:
  - ``libreyolo.cli.config.get_unsupported_train_params`` warns when a user
    explicitly sets a CLI training parameter that the selected family ignores
    (previously this existed only for RF-DETR).
  - ``BaseTrainer._setup_data`` (and FOMO's data setup) warn when
    ``mixup_prob > 0`` can never fire because the family only applies mixup to
    mosaic samples and ``mosaic_prob == 0``.
  - Docs generation can render the support matrix instead of hand-writing it.

Statuses:
  - ``USED``: the knob reaches the family's train pipeline and changes samples.
  - ``GATED_BY_MOSAIC``: the knob is only applied to samples that took the
    mosaic branch (probability ``mosaic_prob``); with ``mosaic_prob == 0`` it
    never fires. This is how the YOLOX-style wrappers apply affine and mixup.
  - ``IGNORED``: the knob never reaches the family's train pipeline; setting
    it silently does nothing.

A ``USED`` knob of a multi-task family may name the ``tasks`` whose pipelines
honor it; ``ignored_aug_params(family, task)`` then reports it as ignored for
the family's other tasks. Without a task, only ``IGNORED`` knobs are reported,
so a warning is never wrong for any task.

Keys are TrainConfig field names (``mosaic_prob``, not the CLI alias
``mosaic``); the CLI consumer maps to CLI spellings via
``libreyolo.cli.aliases.TRAIN_ALIASES``.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, NamedTuple, Optional, Set

USED = "used"
GATED_BY_MOSAIC = "gated_by_mosaic"
IGNORED = "ignored"

_VALID_STATUSES = frozenset({USED, GATED_BY_MOSAIC, IGNORED})


class Support(NamedTuple):
    """How one family treats one augmentation knob."""

    status: str
    note: str = ""
    # Multi-task families: the tasks whose pipelines honor the knob; the
    # family's other tasks ignore it. None means every task.
    tasks: Optional[FrozenSet[str]] = None


# Base TrainConfig augmentation knobs covered by the matrix, with one-line
# descriptions (config-field names, not CLI aliases).
AUG_KNOBS: Dict[str, str] = {
    "mosaic_prob": "Probability of building a 4-image mosaic sample.",
    "mixup_prob": "Probability of blending in a second sample (MixUp).",
    "hsv_prob": "Probability of HSV color jitter.",
    "flip_prob": "Horizontal-flip probability.",
    "degrees": "Random-rotation range for the affine warp, in degrees.",
    "translate": "Random-translation fraction for the affine warp.",
    "mosaic_scale": "Random-scale range for the affine warp.",
    "mixup_scale": "Jitter-scale range applied to the MixUp partner image.",
    "shear": "Random-shear range for the affine warp, in degrees.",
    "perspective": (
        "Projective warp strength added to the affine warp: canvas corners move "
        "inward by up to perspective * 100 * half the canvas side (0 disables)."
    ),
    "flipud": "Vertical-flip probability.",
    "no_aug_epochs": "Final epochs trained with strong augmentation disabled.",
    # Classification-only pack (ImageFolder pipeline; detection families
    # ignore these).
    "auto_augment": "Classification AutoAugment policy (randaugment/autoaugment/augmix).",
    "erasing": "Classification RandomErasing probability.",
    "mixup": "Classification batch-MixUp probability (soft labels); mixup + cutmix <= 1.",
    "cutmix": "Classification batch-CutMix probability (soft labels).",
    "scale": "Classification RandomResizedCrop area range for training.",
    "crop_pct": "Classification eval shorter-side resize ratio before the center crop.",
}

# Human-facing family names for warnings and docs.
FAMILY_DISPLAY_NAMES: Dict[str, str] = {
    "yolox": "YOLOX",
    "yolo7": "YOLOv7",
    "yolo9": "YOLOv9",
    "yolo9_e2e": "YOLOv9-E2E",
    "yolo9_p2": "YOLOv9-P2",
    "libreyolo26": "LibreYOLO26",
    "yolonas": "YOLO-NAS",
    "rtdetr": "RT-DETR",
    "rtdetrv2": "RT-DETRv2",
    "rtdetrv4": "RT-DETRv4",
    "dfine": "D-FINE",
    "gtr": "GTR",
    "domedetr": "Dome-DETR",
    "deim": "DEIM",
    "deimv2": "DEIMv2",
    "tinyformer": "TinyFormer",
    "ec": "EC",
    "loopdvr": "LoopDVR",
    "rtmdet": "RTMDet",
    "picodet": "PICODET",
    "ppyoloe": "PP-YOLOE",
    "rfdetr": "RF-DETR",
    "fomo": "FOMO",
    "resnet": "ResNet",
    "convnext": "ConvNeXt",
    "convnextv2": "ConvNeXt V2",
    "mobilenetv4": "MobileNetV4",
    "efficientnetv2": "EfficientNetV2",
    "dinov2": "DINOv2",
    "segformer": "SegFormer",
    "unet": "U-Net",
    "ddrnet": "DDRNet",
    "lingbotvision": "LingBot-Vision",
    "nafnet": "NAFNet",
}


def _u(note: str = "", tasks: Optional[Iterable[str]] = None) -> Support:
    return Support(USED, note, frozenset(tasks) if tasks is not None else None)


def _g(note: str = "") -> Support:
    return Support(GATED_BY_MOSAIC, note)


def _i(note: str = "") -> Support:
    return Support(IGNORED, note)


_CLS_KNOBS_IGNORED = {
    "auto_augment": _i("Classification-only knob."),
    "erasing": _i("Classification-only knob."),
    "mixup": _i("Classification-only knob (on detection models the CLI --mixup is the mixup_prob alias)."),
    "cutmix": _i("Classification-only knob."),
    "scale": _i("Classification-only knob (detection affine scale is mosaic_scale)."),
    "crop_pct": _i("Classification-only knob."),
}

# YOLOX-style pipeline: per-sample preproc applies HSV + flips; affine and
# MixUp run only inside the mosaic branch (probability mosaic_prob).
_YOLOX_STYLE = {
    "mosaic_prob": _u(),
    "mixup_prob": _g("MixUp only applies to mosaic samples."),
    "hsv_prob": _u(),
    "flip_prob": _u(),
    "degrees": _g("Affine runs on the mosaic canvas only."),
    "translate": _g("Affine runs on the mosaic canvas only."),
    "mosaic_scale": _g("Affine runs on the mosaic canvas only."),
    "mixup_scale": _g("MixUp only applies to mosaic samples."),
    "shear": _g("Affine runs on the mosaic canvas only."),
    "perspective": _g("Affine runs on the mosaic canvas only."),
    "flipud": _u(),
    "no_aug_epochs": _u("Disables mosaic/mixup for the final epochs."),
    **_CLS_KNOBS_IGNORED,
}

# DETR-style pass-through pipeline (torchvision-v2 transform, no mosaic):
# horizontal flip is configurable; photometric distortion / zoom-out /
# IoU-crop are family recipe constants, so hsv_prob and the geometry knobs
# never reach the pipeline.
_DETR_STYLE = {
    "mosaic_prob": _i("DETR-style pipeline has no mosaic."),
    "mixup_prob": _i("DETR-style pipeline has no MixUp."),
    "hsv_prob": _i("Color jitter comes from RandomPhotometricDistort with a fixed recipe probability."),
    "flip_prob": _u(),
    "degrees": _i("DETR-style pipeline has no affine warp."),
    "translate": _i("DETR-style pipeline has no affine warp."),
    "mosaic_scale": _i("DETR-style pipeline has no affine warp."),
    "mixup_scale": _i("DETR-style pipeline has no MixUp."),
    "shear": _i("DETR-style pipeline has no affine warp."),
    "perspective": _i("DETR-style pipeline has no affine warp."),
    "flipud": _i("DETR-style pipeline has no vertical flip."),
    "no_aug_epochs": _u("Stops the strong augs (photometric/zoom-out/IoU-crop) and shapes the LR tail."),
    **_CLS_KNOBS_IGNORED,
}

# Classification ImageFolder pipeline: detection knobs never apply; the
# horizontal flip is a fixed RandomHorizontalFlip(0.5), not flip_prob.
_CLASSIFY_STYLE = {
    "mosaic_prob": _i("Classification pipeline has no mosaic."),
    "mixup_prob": _i("Detection MixUp; classification uses the 'mixup' field instead."),
    "hsv_prob": _i("Classification pipeline has no HSV jitter."),
    "flip_prob": _u("RandomHorizontalFlip(p=flip_prob) on the train crop."),
    "degrees": _i("Classification pipeline has no affine warp."),
    "translate": _i("Classification pipeline has no affine warp."),
    "mosaic_scale": _i("Classification pipeline has no affine warp."),
    "mixup_scale": _i("Classification pipeline has no detection MixUp."),
    "shear": _i("Classification pipeline has no affine warp."),
    "perspective": _i("Classification pipeline has no affine warp."),
    "flipud": _u("RandomVerticalFlip(p=flipud) on the train crop."),
    "no_aug_epochs": _u("Switches off auto_augment/erasing/mixup/cutmix for the final epochs."),
    "auto_augment": _u(),
    "erasing": _u(),
    "mixup": _u("Batch MixUp; the CLI --mixup maps here for classification models."),
    "cutmix": _u(),
    "scale": _u("RandomResizedCrop area range."),
    "crop_pct": _u("Eval resize ratio; None keeps the family's native value."),
}

# Semantic-only pipeline: the family class attributes (semantic_scale_jitter,
# semantic_hsv_prob) drive the augmentation, not the config knobs; the
# horizontal flip is a fixed 0.5.
_SEMANTIC_STYLE = {
    "mosaic_prob": _i("Semantic pipeline has no mosaic."),
    "mixup_prob": _i("Semantic pipeline has no MixUp."),
    "hsv_prob": _i("Semantic HSV comes from the family's semantic_hsv_prob class attribute."),
    "flip_prob": _i("Semantic flip is a fixed 0.5."),
    "degrees": _i("Semantic pipeline has no affine warp."),
    "translate": _i("Semantic pipeline has no affine warp."),
    "mosaic_scale": _i("Semantic scale jitter comes from the family's semantic_scale_jitter class attribute."),
    "mixup_scale": _i("Semantic pipeline has no MixUp."),
    "shear": _i("Semantic pipeline has no affine warp."),
    "perspective": _i("Semantic pipeline has no affine warp."),
    "flipud": _i("Semantic pipeline has no vertical flip."),
    "no_aug_epochs": _u("Shapes the scheduler's tail."),
    **_CLS_KNOBS_IGNORED,
}

FAMILY_AUG_SUPPORT: Dict[str, Dict[str, Support]] = {
    # --- YOLOX-style mosaic pipelines -----------------------------------
    "yolox": dict(_YOLOX_STYLE),
    "yolo7": dict(_YOLOX_STYLE),
    "yolo9": dict(_YOLOX_STYLE),
    "yolo9_e2e": dict(_YOLOX_STYLE),
    "yolo9_p2": dict(_YOLOX_STYLE),
    "rtmdet": {
        **_YOLOX_STYLE,
        "flipud": _i("RTMDet's transform has no vertical flip."),
    },
    "picodet": {
        **_YOLOX_STYLE,
        "flipud": _i("PICODET's transform has no vertical flip."),
    },
    "rtdetr": {
        **_YOLOX_STYLE,
        "flipud": _i("RT-DETR's transform has no vertical flip."),
    },
    "rtdetrv2": {
        **_YOLOX_STYLE,
        "flipud": _i("RT-DETRv2's transform has no vertical flip."),
    },
    "fomo": {
        **_YOLOX_STYLE,
        "perspective": _i("FOMO's mosaic wrapper is built without perspective."),
        "flipud": _i("FOMO's transform has no vertical flip."),
    },
    # --- YOLO-NAS: affine always on, mosaic ignored, mixup independent --
    "yolonas": {
        "mosaic_prob": _i("YOLO-NAS trains with a per-sample affine instead of mosaic."),
        "mixup_prob": _u("MixUp is independent of mosaic here."),
        "hsv_prob": _u(),
        "flip_prob": _u(),
        "degrees": _u("Applied by the always-on per-sample affine."),
        "translate": _u("Applied by the always-on per-sample affine."),
        "mosaic_scale": _u("Reused as the per-sample affine scale range."),
        "mixup_scale": _u(),
        "shear": _u("Applied by the always-on per-sample affine."),
        "perspective": _u("Applied by the always-on per-sample affine."),
        "flipud": _u(),
        "no_aug_epochs": _u("Disables the affine and MixUp for the final epochs."),
        **_CLS_KNOBS_IGNORED,
    },
    # LibreYOLO26 has five tasks: detect and segment use its own mosaic, pose the
    # keypoint affine, obb a turn of the whole image, classify the ImageFolder path.
    "libreyolo26": {
        "mosaic_prob": _u("task='detect' and task='segment'.", tasks=("detect", "segment")),
        "mixup_prob": Support(GATED_BY_MOSAIC, "task='detect' only, on mosaic samples.", frozenset({"detect"})),
        "hsv_prob": _u("All tasks but classify.", tasks=("detect", "segment", "pose", "obb")),
        "flip_prob": _u(),
        "degrees": _u("Turns mosaic samples, and images of 'pose' and 'obb'.", tasks=("detect", "segment", "pose", "obb")),
        "translate": _u("Moves mosaic samples, and images of 'pose' and 'obb'.", tasks=("detect", "segment", "pose", "obb")),
        "mosaic_scale": _u("Scale of mosaic samples, and of the images of 'obb'.", tasks=("detect", "segment", "obb")),
        "mixup_scale": _i("The MixUp partner is not rescaled."),
        "shear": Support(GATED_BY_MOSAIC, "task='detect' and 'segment', on mosaic samples.", frozenset({"detect", "segment"})),
        "perspective": _i("The mosaic is turned, scaled, moved and sheared, without perspective."),
        "flipud": _u("All tasks but pose.", tasks=("detect", "segment", "obb", "classify")),
        "no_aug_epochs": _u("Final epochs without mosaic, moved images or the classification pack."),
        "auto_augment": _u("task='classify' only.", tasks=("classify",)),
        "erasing": _u("task='classify' only.", tasks=("classify",)),
        "mixup": _u("task='classify' only.", tasks=("classify",)),
        "cutmix": _u("task='classify' only.", tasks=("classify",)),
        "scale": _u("task='classify' only.", tasks=("classify",)),
        "crop_pct": _u("task='classify' only.", tasks=("classify",)),
    },
    # PP-YOLOE reuses YOLO-NAS's affine + MixUp wrapper, so the geometric
    # knobs behave the same. Its own transform adds the source recipe's
    # rot90 and RGB-to-BGR swap, which have their own config fields rather
    # than shared knobs.
    "ppyoloe": {
        "mosaic_prob": _i("The source recipe uses a per-sample affine, not mosaic."),
        "mixup_prob": _u("MixUp is independent of mosaic here."),
        "hsv_prob": _u(),
        "flip_prob": _u(),
        "degrees": _u("Applied by the always-on per-sample affine."),
        "translate": _u("Applied by the always-on per-sample affine."),
        "mosaic_scale": _u("Reused as the per-sample affine scale range."),
        "mixup_scale": _u(),
        "shear": _u("Applied by the always-on per-sample affine."),
        "perspective": _u("Applied by the always-on per-sample affine."),
        "flipud": _i(
            "The source recipe has no vertical flip; it uses a random "
            "90-degree rotation (rot90_prob) instead."
        ),
        "no_aug_epochs": _u("Disables the affine and MixUp for the final epochs."),
        **_CLS_KNOBS_IGNORED,
    },
    # --- DETR-style pass-through pipelines ------------------------------
    # D-FINE is multi-task: its pose and semantic pipelines honor knobs that
    # detection and instance segmentation ignore.
    "dfine": {
        **_DETR_STYLE,
        "mosaic_prob": _u("task='pose' only (keypoint mosaic); semantic refuses it.", tasks=("pose",)),
        "hsv_prob": _u("task='semantic' only; detect/pose use fixed photometric recipes.", tasks=("semantic",)),
        "degrees": _u("task='pose' (mosaic affine) and task='semantic' (rotation) only.", tasks=("pose", "semantic")),
        "translate": _u("task='pose' only (mosaic affine).", tasks=("pose",)),
        "mosaic_scale": _u("task='pose' only (mosaic affine scale).", tasks=("pose",)),
        "flipud": _u("task='semantic' only.", tasks=("semantic",)),
    },
    "gtr": {
        **_DETR_STYLE,
        "mosaic_prob": _u("Upstream cached Mosaic for the first mosaic_epochs epochs."),
        "mixup_prob": _u("Upstream batch MixUp for the first mosaic_epochs epochs."),
        "degrees": _u("Rotation of the post-Mosaic affine; OBB: random rotation range."),
        "translate": _u("Translation of the post-Mosaic affine."),
        "mosaic_scale": _u("Scale range of the post-Mosaic affine."),
        "mixup_scale": _i("Batch MixUp blends at a fixed 0.45-0.55 ratio without rescaling."),
        "no_aug_epochs": _u("Stops strong augmentations and controls the final LR plateau."),
        "flip_prob": _u("Horizontal flip; OBB: one horizontal, vertical or diagonal flip."),
    },
    # Dome-DETR inherits DFINETrainer.create_transforms unchanged, so its
    # knob support is D-FINE's. Multi-scale is the one thing it cannot
    # take (MWAS needs the stride-8 map divisible by the window size), and
    # that is enforced by DOMEDETRConfig.multi_scale=False, not here.
    "domedetr": dict(_DETR_STYLE),
    "deim": dict(_DETR_STYLE),
    "deimv2": dict(_DETR_STYLE),
    # TinyFormer trains through DEIMv2's transform path unchanged.
    "tinyformer": dict(_DETR_STYLE),
    # EC is multi-task (detect/segment/pose). Its pose pipeline honors
    # hsv_prob/degrees/translate, so those cannot be marked IGNORED for the
    # family as a whole; the CLI warning must never be wrong for any task.
    # ``tasks`` keeps the warning for the tasks that do ignore them.
    "ec": {
        **_DETR_STYLE,
        "hsv_prob": _u("task='pose' only; detect/segment use fixed photometric recipes.", tasks=("pose",)),
        "degrees": _u("task='pose' only (keypoint-aware affine).", tasks=("pose",)),
        "translate": _u("task='pose' only (keypoint-aware affine).", tasks=("pose",)),
    },
    # LoopDVR reuses EC's multi-task (detect/segment/pose) pipelines.
    "loopdvr": {
        **_DETR_STYLE,
        "hsv_prob": _u("task='pose' only; detect/segment use fixed photometric recipes.", tasks=("pose",)),
        "degrees": _u("task='pose' only (keypoint-aware affine).", tasks=("pose",)),
        "translate": _u("task='pose' only (keypoint-aware affine).", tasks=("pose",)),
    },
    "rtdetrv4": dict(_DETR_STYLE),
    # --- RF-DETR: native pipeline (flip + scale jitter + crop) ----------
    "rfdetr": {
        **_DETR_STYLE,
        "hsv_prob": _i("RF-DETR's native pipeline has no HSV jitter."),
        "no_aug_epochs": _u("Shapes the scheduler's plateau tail."),
    },
    # --- DINOv2 (multi-task: semantic/classify/detect). Only knobs that
    # are ignored across ALL of its trainable tasks are marked IGNORED, so
    # the CLI warning is never wrong for any task. flip_prob reaches the
    # RF-DETR-style detect pipeline; the classification pack applies to
    # task='classify'.
    "dinov2": {
        **_DETR_STYLE,
        "hsv_prob": _i("No HSV jitter in any DINOv2 task pipeline."),
        "no_aug_epochs": _u("Shapes the scheduler's plateau tail."),
        "auto_augment": _u("task='classify' only.", tasks=("classify",)),
        "erasing": _u("task='classify' only.", tasks=("classify",)),
        "mixup": _u("task='classify' only (API-only knob).", tasks=("classify",)),
        "cutmix": _u("task='classify' only.", tasks=("classify",)),
    },
    # --- Classification-only families -----------------------------------
    "resnet": dict(_CLASSIFY_STYLE),
    "convnext": dict(_CLASSIFY_STYLE),
    "convnextv2": dict(_CLASSIFY_STYLE),
    "mobilenetv4": dict(_CLASSIFY_STYLE),
    "efficientnetv2": dict(_CLASSIFY_STYLE),
    # --- Semantic-only: the semantic pipeline reads family class
    # attributes (semantic_scale_jitter / semantic_hsv_prob), not config
    # knobs; horizontal flip is a fixed 0.5.
    "segformer": dict(_SEMANTIC_STYLE),
    "unet": dict(_SEMANTIC_STYLE),
    "ddrnet": dict(_SEMANTIC_STYLE),
    "lingbotvision": dict(_SEMANTIC_STYLE),
    # --- Restoration: coupled crop/flip/rot90 with fixed probabilities --
    "nafnet": {
        "mosaic_prob": _i("Restore pipeline has no mosaic."),
        "mixup_prob": _i("Restore pipeline has no MixUp."),
        "hsv_prob": _i("Restore pipeline has no HSV jitter."),
        "flip_prob": _i("Restore flips are coupled input/target ops with fixed 0.5 probability."),
        "degrees": _i("Restore pipeline has no affine warp."),
        "translate": _i("Restore pipeline has no affine warp."),
        "mosaic_scale": _i("Restore pipeline has no affine warp."),
        "mixup_scale": _i("Restore pipeline has no MixUp."),
        "shear": _i("Restore pipeline has no affine warp."),
        "perspective": _i("Restore pipeline has no affine warp."),
        "flipud": _i("Restore vertical flip is a coupled op with fixed 0.5 probability."),
        "no_aug_epochs": _u("Shapes the scheduler's tail."),
        **_CLS_KNOBS_IGNORED,
    },
}

# Family-specific augmentation knobs that live on the family's TrainConfig
# subclass rather than the base TrainConfig. Documentation-oriented; the CLI
# does not expose these.
FAMILY_EXTRA_AUG_KNOBS: Dict[str, Dict[str, str]] = {
    "yolo9": {
        "copy_paste": "Copy-paste instance augmentation probability (task='segment' only).",
        "copy_paste_mode": "Copy-paste source: 'flip' (same sample mirrored) or 'mixup' (second sample).",
        "rot90": "Random 90-degree rotation probability (detect/OBB).",
    },
    "yolo9_e2e": {
        "copy_paste": "Copy-paste instance augmentation probability (task='segment' only).",
        "copy_paste_mode": "Copy-paste source: 'flip' or 'mixup'.",
        "rot90": "Random 90-degree rotation probability.",
    },
    "yolo9_p2": {
        "copy_paste": "Copy-paste instance augmentation probability (task='segment' only).",
        "copy_paste_mode": "Copy-paste source: 'flip' or 'mixup'.",
        "rot90": "Random 90-degree rotation probability.",
    },
    "rfdetr": {
        "copy_paste": "Copy-paste probability for task='segment' ('flip' mode only).",
        "copy_paste_mode": "Copy-paste source mode for task='segment'.",
        "crop_resize_prob": "Random crop-resize probability in the native pipeline.",
    },
    "dfine": {
        "crop_resize_prob": "Random crop-resize probability (task='segment').",
    },
    "ec": {
        "crop_resize_prob": "Random crop-resize probability (task='segment').",
        "brightness_contrast_prob": "Brightness/contrast jitter probability (task='pose').",
        "affine_prob": "Keypoint-aware affine probability (task='pose').",
    },
    "yolonas": {
        "brightness_contrast_prob": "Brightness/contrast jitter probability (task='pose').",
        "affine_prob": "Keypoint-aware affine probability (task='pose').",
    },
}


def aug_support(family: Optional[str]) -> Optional[Dict[str, Support]]:
    """Return the knob-support table for a family, or None if unknown."""
    if family is None:
        return None
    return FAMILY_AUG_SUPPORT.get(family)


def ignored_aug_params(family: Optional[str], task: Optional[str] = None) -> Set[str]:
    """TrainConfig field names of augmentation knobs a family ignores.

    With ``task``, knobs that only other tasks of the family honor (see
    ``Support.tasks``) count as ignored too. Returns an empty set for unknown
    families (no spurious warnings for families the spec does not cover yet).
    """
    table = aug_support(family)
    if table is None:
        return set()
    return {
        knob
        for knob, support in table.items()
        if support.status == IGNORED
        or (task is not None and support.tasks is not None and task not in support.tasks)
    }


def uses_mosaic_gating(family: Optional[str]) -> bool:
    """Whether the family's MixUp only fires on mosaic samples."""
    table = aug_support(family)
    if table is None:
        return False
    return table.get("mixup_prob", Support(IGNORED)).status == GATED_BY_MOSAIC


def display_name(family: Optional[str]) -> str:
    """Human-facing family name for warnings and docs."""
    if not family:
        return "This model family"
    return FAMILY_DISPLAY_NAMES.get(family, family)


def mixup_gating_warning(
    family: Optional[str],
    mosaic_prob: float,
    mixup_prob: float,
) -> Optional[str]:
    """Warning text when mixup can never fire, or None when it can.

    For families whose MixUp only applies to mosaic samples, ``mixup_prob > 0``
    with ``mosaic_prob <= 0`` silently disables mixup. Callers log the returned
    message; this stays a pure function so it is trivially testable and never
    touches the RNG stream.
    """
    if not uses_mosaic_gating(family):
        return None
    if float(mixup_prob or 0.0) > 0.0 and float(mosaic_prob or 0.0) <= 0.0:
        return (
            f"mixup_prob={mixup_prob} has no effect for {display_name(family)}: "
            "mixup only applies to mosaic samples and mosaic_prob=0. "
            "Set mosaic_prob > 0 to enable mixup."
        )
    return None
