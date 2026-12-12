"""LibreYOLO9 inference and training wrapper."""

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from libreyolo.training.ddp_spawn import ddp_aware
from PIL import Image

from ...training.callbacks import TrainCallbacks
from ..base import BaseModel
from ...training.config import YOLO9Config
from ...tasks import normalize_task
from ...utils.image_loader import ImageInput
from ...utils.serialization import (
    REQUIRED_CHECKPOINT_METADATA_KEYS,
    load_untrusted_torch_file,
    validate_checkpoint_metadata,
)
from .convert import upgrade_legacy_state_dict
from .nn import LibreYOLO9Model, aux_branch_from_state_dict, supported_aux_branches
from ...postprocess.yolo9 import postprocess
from .utils import preprocess_image
from ...validation.preprocessors import YOLO9ValPreprocessor

# Single source of truth for training defaults
_TRAIN_DEFAULTS = YOLO9Config()
logger = logging.getLogger(__name__)


def _is_yolo9_aux_key(key: str) -> bool:
    """True for PGI tensors (``aux.*`` neck or ``aux_head.*``)."""
    return str(key).startswith("aux.") or str(key).startswith("aux_head.")


def _upgraded_keys(weights_dict: dict) -> dict:
    """``weights_dict`` in the current key layout (legacy keys renamed)."""
    return upgrade_legacy_state_dict(
        {k: v for k, v in weights_dict.items() if isinstance(k, str)}
    )


_E2E_KEY_MARKERS = (
    "one2one_cv2",
    "one2one_cv3",
    "one_to_one_anchor_convs",
    "one_to_one_class_convs",
)
_CLASS_TOWER_HIDDEN_KEY = "head.class_convs.0.0.conv.weight"


def resolve_aux_weight(aux_weight) -> float:
    """Canonical PGI weight. ``None`` is the recipe default; ``0`` stays off."""
    if aux_weight is None:
        return 0.25
    return float(aux_weight)


class LibreYOLO9(BaseModel):
    """YOLOv9 model for object detection and pose estimation.

    Args:
        model_path: Path to weights, pre-loaded state_dict, or None for fresh model.
        size: Model size variant ("t", "s", "m", "c").
        reg_max: Regression max value for DFL (default: 16).
        nb_classes: Number of classes (default: 80 for COCO).
        device: Device for inference.
        task: ``"detect"`` or ``"pose"``; resolved from the checkpoint when
            loading one and defaulted to detect for fresh builds.
        num_keypoints: Keypoint count for pose heads (default 17, COCO).
        keypoint_dim: 3 for xyv pose labels, 2 for xy-only ones.

    Example::

        >>> model = LibreYOLO9(model_path="path/to/weights.pt", size="s")
        >>> detections = model(image=image_path, save=True)
        >>> pose = LibreYOLO9("LibreYOLO9t-pose.pt")
        >>> results = pose("person.jpg")
    """

    # Class-level metadata
    FAMILY = "yolo9"
    FILENAME_PREFIX = "LibreYOLO9"
    INPUT_SIZES = {"t": 640, "s": 640, "m": 640, "c": 640}
    SUPPORTED_TASKS = ("detect", "pose")
    TASK_INPUT_SIZES = {
        "detect": INPUT_SIZES,
        "pose": INPUT_SIZES,
    }
    # Pose head defaults for fresh builds; a loaded checkpoint's layout wins
    # (see _match_pose_head) and pose training reads kpt_shape from the
    # dataset yaml.
    POSE_NUM_KEYPOINTS = 17
    POSE_KEYPOINT_DIM = 3
    # State-dict marker of the pose branch: the keypoint towers exist only on
    # pose heads, so they separate pose from detect without touching any
    # shared backbone/neck/class key.
    _POSE_HEAD_KEY = "head.kpt_convs"
    TRAIN_CONFIG = YOLO9Config
    RESUME_RESTORES_TRAIN_ARGS = True
    val_preprocessor_class = YOLO9ValPreprocessor
    # The detection forward is pure tensor work with no host sync, so it
    # captures and replays bit-identically (tests/unit/test_cuda_graph.py).
    SUPPORTS_CUDA_GRAPH = True
    # P5 feature maps are concatenated with upsampled ones, so every input
    # side must be a multiple of 32; other sizes are rounded up.
    IMGSZ_STRIDE = 32
    # Additional checkpoint model_family values accepted as transfer-learning
    # sources (subclass hook; e.g. yolo9_p2 accepts base yolo9 checkpoints).
    TRANSFER_COMPATIBLE_FAMILIES: tuple = ()

    # =========================================================================
    # Registry classmethods
    # =========================================================================

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        keys_lower = [k.lower() for k in weights_dict]
        # Explicitly exclude E2E checkpoints (legacy ``one2one_cv*`` and
        # current ``one_to_one_*`` spellings) so LibreYOLO9E2E.can_load wins.
        if any(marker in k for k in keys_lower for marker in _E2E_KEY_MARKERS):
            return False
        # Explicitly exclude P2 checkpoints so LibreYOLO9P2.can_load wins first.
        if any(
            k.startswith("neck.elan_up3") or k.startswith("neck.elan_down0")
            for k in weights_dict
        ):
            return False
        return any(
            "repncspelan" in k or "adown" in k or "sppelan" in k for k in keys_lower
        ) or any("backbone.elan" in k or "neck.elan" in k for k in weights_dict)

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        weights_dict = _upgraded_keys(weights_dict)
        key = "backbone.conv0.conv.weight"
        if key not in weights_dict:
            return None
        first_channel = weights_dict[key].shape[0]
        if first_channel == 16:
            return "t"
        if first_channel == 64:
            return "c"
        if first_channel == 32:
            secondary_key = "backbone.elan1.conv1.conv.weight"
            if secondary_key in weights_dict:
                mid_channel = weights_dict[secondary_key].shape[0]
                if mid_channel == 64:
                    return "s"
                elif mid_channel == 128:
                    return "m"
        return None

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> Optional[int]:
        if "head.linear.weight" in weights_dict:
            return int(weights_dict["head.linear.weight"].shape[0])
        if "head.predict.weight" in weights_dict:
            return int(weights_dict["head.predict.weight"].shape[0])
        for key, tensor in _upgraded_keys(weights_dict).items():
            if re.match(r"head\.class_convs\.\d+\.2\.weight", key):
                return tensor.shape[0]
        return None

    @classmethod
    def convert_upstream_state_dict(cls, state_dict: dict) -> Optional[dict]:
        """Remap upstream numbered-index YOLO9 layouts to native semantic keys.

        Claims only the upstream numbered layout; bare native-keyed dicts keep
        going through the factory's legacy path unchanged.
        """
        from .convert import convert_state_dict, infer_config, is_upstream_state_dict

        if not is_upstream_state_dict(state_dict):
            return None
        config = infer_config(state_dict)
        if config is None:
            return None
        converted, _stats = convert_state_dict(state_dict, config)
        return converted

    @classmethod
    def is_pose_state_dict(cls, weights_dict: dict) -> bool:
        """True when the dict carries the keypoint towers of a pose head."""
        return any(str(k).startswith(cls._POSE_HEAD_KEY) for k in weights_dict)

    @classmethod
    def detect_pose_layout(cls, weights_dict: dict) -> Optional[tuple[int, int]]:
        """Infer ``(num_keypoints, keypoint_dim)`` from a pose state dict.

        The final 1x1 conv of the first keypoint tower emits ``K * fields``
        channels: ``K * 3`` with a visibility logit, ``K * 2`` for xy-only
        heads. A dict whose channel count divides by neither is rejected.
        """
        pattern = re.compile(r"^head\.kpt_convs\.\d+\.2\.weight$")
        for key, tensor in weights_dict.items():
            if pattern.match(str(key)):
                out_channels = int(tensor.shape[0])
                if out_channels > 0 and out_channels % 3 == 0:
                    return out_channels // 3, 3
                if out_channels > 0 and out_channels % 2 == 0:
                    return out_channels // 2, 2
                return None
        return None

    @classmethod
    def detect_num_keypoints(cls, weights_dict: dict) -> Optional[int]:
        layout = cls.detect_pose_layout(weights_dict)
        return layout[0] if layout else None

    @classmethod
    def detect_checkpoint_task(cls, weights_dict: dict) -> Optional[str]:
        """Infer YOLO9 task from task-specific head branches."""
        return "pose" if cls.is_pose_state_dict(weights_dict) else None

    # =========================================================================
    # Initialization
    # =========================================================================

    @staticmethod
    def _detect_pose(model_path) -> bool:
        """Probe a checkpoint file for the pose head (yolonas precedent)."""
        if not isinstance(model_path, (str, Path)):
            return False
        try:
            ckpt = load_untrusted_torch_file(
                model_path, map_location="cpu", context="YOLO9 task probe"
            )
            if isinstance(ckpt, dict) and isinstance(ckpt.get("task"), str):
                return normalize_task(ckpt["task"]) == "pose"
            if isinstance(ckpt, dict):
                state = (
                    ckpt.get("model")
                    if isinstance(ckpt.get("model"), dict)
                    else ckpt.get("state_dict", ckpt)
                )
                if isinstance(state, dict):
                    return LibreYOLO9.is_pose_state_dict(state)
            return False
        except Exception:
            return False

    def __init__(
        self,
        model_path,
        size: str,
        reg_max: int = 16,
        nb_classes: int = 80,
        device: str = "auto",
        task: str | None = None,
        num_keypoints: int | None = None,
        keypoint_dim: int | None = None,
        **kwargs,
    ):
        self.reg_max = reg_max
        # A checkpoint path without an explicit task resolves from the file's
        # metadata or its pose-head tensors, mirroring the YOLO-NAS wrapper;
        # the "-pose" filename suffix is resolved by the shared filename
        # matcher on top of this.
        if task is None and self._detect_pose(model_path):
            task = "pose"
        # Keypoint layout for fresh pose builds; a loaded pose checkpoint's
        # own layout wins (_match_pose_head) and pose training takes it from
        # the dataset kpt_shape.
        self.num_keypoints = (
            int(num_keypoints) if num_keypoints else self.POSE_NUM_KEYPOINTS
        )
        self.keypoint_dim = (
            int(keypoint_dim) if keypoint_dim else self.POSE_KEYPOINT_DIM
        )
        # Unmarked checkpoints (LibreYOLO <=1.5) used top-left letterbox.
        # Official MTL conversions stamp ``center``. Never flip unmarked files.
        from ...preprocess.letterbox import DEFAULT_LETTERBOX_PAD

        self.letterbox_pad = DEFAULT_LETTERBOX_PAD
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            task=task,
            **kwargs,
        )
        if isinstance(model_path, str):
            self._load_weights(model_path)

    # =========================================================================
    # Model lifecycle
    # =========================================================================

    def _init_model(self) -> nn.Module:
        if self.task == "pose":
            return LibreYOLO9Model(
                config=self.size,
                reg_max=self.reg_max,
                nb_classes=self.nb_classes,
                num_keypoints=self.num_keypoints,
                keypoint_dim=self.keypoint_dim,
            )
        return LibreYOLO9Model(
            config=self.size,
            reg_max=self.reg_max,
            nb_classes=self.nb_classes,
        )

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        return {
            "backbone_conv0": self.model.backbone.conv0,
            "backbone_conv1": self.model.backbone.conv1,
            "backbone_elan1": self.model.backbone.elan1,
            "backbone_down2": self.model.backbone.down2,
            "backbone_elan2": self.model.backbone.elan2,
            "backbone_down3": self.model.backbone.down3,
            "backbone_elan3": self.model.backbone.elan3,
            "backbone_down4": self.model.backbone.down4,
            "backbone_elan4": self.model.backbone.elan4,
            "backbone_spp": self.model.backbone.spp,
            "neck_elan_up1": self.model.neck.elan_up1,
            "neck_elan_up2": self.model.neck.elan_up2,
            "neck_elan_down1": self.model.neck.elan_down1,
            "neck_elan_down2": self.model.neck.elan_down2,
        }

    def _strict_loading(self) -> bool:
        return False

    def _validate_loaded_state_dict_for_task(
        self,
        state_dict: dict,
        checkpoint: dict | None = None,
    ) -> None:
        if isinstance(checkpoint, dict) and "letterbox_pad" in checkpoint:
            from ...preprocess.letterbox import normalize_letterbox_pad

            self.letterbox_pad = normalize_letterbox_pad(checkpoint.get("letterbox_pad"))

    def _filter_incoming_state_dict(
        self,
        state_dict: dict,
        *,
        loaded: dict | None = None,
        checkpoint_task: str | None = None,
    ) -> dict:
        """Drop training-only ``aux.*`` keys when the live model is single-head.

        Official conversions keep PGI weights so fine-tunes can load them.
        Inference and old unmarked checkpoints stay on the main head only.
        """
        has_aux = getattr(self.model, "aux", None) is not None
        if has_aux:
            return state_dict
        return {
            k: v
            for k, v in state_dict.items()
            if not _is_yolo9_aux_key(k)
        }

    def _save_extra_metadata(self) -> dict:
        from ...preprocess.letterbox import normalize_letterbox_pad

        return {"letterbox_pad": normalize_letterbox_pad(self.letterbox_pad)}

    def _prepare_state_dict(
        self,
        state_dict: dict,
    ) -> dict:
        """Rename legacy keys (``detect.*``, ``cv*``/``m`` block names, the
        ``cv2``/``cv3`` head towers) to the current layout and drop the
        legacy DFL weight; see :func:`~.convert.upgrade_legacy_key`."""
        return upgrade_legacy_state_dict(state_dict)

    def _upgrade_quant_manifest(self, manifest: dict) -> dict:
        """Rename legacy module names in the manifest's name lists.

        Exclusions such as ``backbone.elan1.cv1.`` would otherwise stop
        matching the renamed layers, and the rebuilt model would quantize a
        layer the checkpoint stored in float.
        """
        from .convert import upgrade_legacy_module_name

        upgraded = dict(manifest)
        for field in ("keep_high_precision", "fp8_tensorwise_weights"):
            names = manifest.get(field)
            if names is not None:
                upgraded[field] = type(names)(
                    upgrade_legacy_module_name(n) if isinstance(n, str) else n
                    for n in names
                )
        return upgraded

    def _ddp_prepare_train_kwargs(self, train_kw: dict) -> dict:
        """Pin the PGI default for a from-scratch run before DDP spawns.

        Workers rebuild the model from a temporary bootstrap file, which
        would make a from-scratch run look like a fine-tune from weights
        without PGI tensors.
        """
        if (
            train_kw.get("aux_weight") is None
            and not train_kw.get("resume")
            and not train_kw.get("pretrained")
            and not self.model_path
            and normalize_task(self.task) != "pose"
            and type(self.model).__name__ == "LibreYOLO9Model"
        ):
            train_kw = dict(train_kw, aux_weight=_TRAIN_DEFAULTS.aux_weight)
        return train_kw

    def _rebuild_detect_class_layers(self, detect, new_nc: int) -> None:
        detect.set_num_classes(new_nc)
        # LibreYOLO has always re-applied the head's bias init to both tower
        # types on a class-count change; kept so fine-tunes stay reproducible.
        detect.init_bias()
        detect.to(next(self.model.parameters()).device)

    def _rebuild_for_new_classes(self, new_nc: int):
        """Replace only the final classification layers for a new class count."""
        self.nb_classes = new_nc
        self.model.nc = new_nc
        self._rebuild_detect_class_layers(self.model.head, new_nc)
        aux_head = getattr(self.model, "aux_head", None)
        if aux_head is not None:
            self._rebuild_detect_class_layers(aux_head, new_nc)

    def _rebuild_for_checkpoint_classes(self, new_nc: int, state_dict: dict):
        """Match YOLO9 checkpoints with either COCO-width or scratch class towers."""
        hidden_key = _CLASS_TOWER_HIDDEN_KEY
        checkpoint_hidden = (
            int(state_dict[hidden_key].shape[0]) if hidden_key in state_dict else None
        )
        current_hidden = None
        current_state = self.model.state_dict()
        if hidden_key in current_state:
            current_hidden = int(current_state[hidden_key].shape[0])

        if checkpoint_hidden is not None and current_hidden != checkpoint_hidden:
            self.nb_classes = new_nc
            self.names = {i: f"class_{i}" for i in range(new_nc)}
            self.model = self._init_model()
            self.model.to(self.device)
            # Transfer-trained checkpoints keep the source checkpoint's tower
            # width, which a fresh build at new_nc may not reproduce (e.g.
            # yolo9_p2 transfer-initialized from stock yolo9 towers).
            self._align_class_towers_for_transfer(state_dict)
            return

        self._rebuild_for_new_classes(new_nc)

    def _prepare_model_for_state_dict(self, state_dict: dict) -> None:
        """Match the checkpoint's class-tower width when the class count matches.

        A fine-tune keeps its source checkpoint's tower width, which a fresh
        build at the same ``nc`` may not reproduce: 2-class YOLO9-t towers
        fine-tuned from COCO are 80 wide, a 2-class build is 64 wide. DDP
        workers build at the checkpoint's ``nc`` before loading it.
        """
        self._match_pose_head(state_dict)
        self._align_class_towers_for_transfer(state_dict)
        self._match_aux_branch(state_dict)
        super()._prepare_model_for_state_dict(state_dict)

    def _match_pose_head(self, state_dict: dict) -> None:
        """Rebuild the keypoint towers to the checkpoint's layout.

        A pose checkpoint's ``kpt_convs`` channel count decides the keypoint
        count and field count; a fresh pose build uses the class defaults. A
        detect checkpoint loaded into a pose wrapper (transfer init) has no
        keypoint tensors and keeps the pose towers as built.
        """
        if self.task != "pose":
            return
        layout = self.detect_pose_layout(state_dict)
        if layout is None:
            return
        num_keypoints, keypoint_dim = layout
        head = self.model.head
        if head.num_keypoints == num_keypoints and head.keypoint_dim == keypoint_dim:
            self.num_keypoints = num_keypoints
            self.keypoint_dim = keypoint_dim
            self.model.num_keypoints = num_keypoints
            self.model.keypoint_dim = keypoint_dim
            return
        logger.info(
            "Rebuilding the YOLO9 keypoint towers for %d keypoints "
            "(keypoint_dim=%d); the checkpoint carries a different layout.",
            num_keypoints,
            keypoint_dim,
        )
        head.set_num_keypoints(num_keypoints, keypoint_dim=keypoint_dim)
        self.num_keypoints = num_keypoints
        self.keypoint_dim = keypoint_dim
        self.model.num_keypoints = num_keypoints
        self.model.keypoint_dim = keypoint_dim

    def _rebuild_for_new_keypoints(
        self, new_num_keypoints: int, keypoint_dim: Optional[int] = None
    ) -> None:
        """Rebuild only the keypoint towers for a new dataset layout.

        Used by pose training when the dataset ``kpt_shape`` differs from the
        loaded checkpoint. The backbone, neck, box and class towers keep
        their pretrained weights (transfer learning).
        """
        new_num_keypoints = int(new_num_keypoints)
        keypoint_dim = int(keypoint_dim) if keypoint_dim else self.keypoint_dim
        if (
            new_num_keypoints == self.num_keypoints
            and keypoint_dim == self.keypoint_dim
        ):
            return
        logger.info(
            "Rebuilding YOLO9 keypoint towers for %d keypoints "
            "(keypoint_dim=%d; was %d, dim %d)",
            new_num_keypoints,
            keypoint_dim,
            self.num_keypoints,
            self.keypoint_dim,
        )
        self.model.head.set_num_keypoints(
            new_num_keypoints, keypoint_dim=keypoint_dim
        )
        self.num_keypoints = new_num_keypoints
        self.keypoint_dim = keypoint_dim
        self.model.num_keypoints = new_num_keypoints
        self.model.keypoint_dim = keypoint_dim

    def _restore_after_training(self, results: dict) -> None:
        """Reload the saved checkpoint and leave the model ready for inference."""
        checkpoint = None
        for key in ("best_checkpoint", "last_checkpoint"):
            path = results.get(key)
            if path and Path(path).exists():
                checkpoint = str(path)
                break

        if checkpoint is not None:
            self.model_path = checkpoint
            self._load_weights(checkpoint)

        self.model.to(self.device).eval()

    def _align_class_towers_for_transfer(self, state_dict: dict) -> None:
        """Match COCO-width class towers before partial transfer loading."""
        hidden_key = _CLASS_TOWER_HIDDEN_KEY
        if hidden_key not in state_dict:
            return
        self._rebuild_class_towers(int(state_dict[hidden_key].shape[0]))

    def _rebuild_class_towers(self, class_neck: int, head=None) -> None:
        """Rebuild a head's class towers at ``class_neck`` hidden width.

        The checkpoint's width always wins: fine-tunes keep their source
        checkpoint's tower width, which a fresh build may not reproduce.
        No-op when the width already matches. ``head`` defaults to the main
        head; the PGI loader passes ``aux_head``.
        """
        head = self.model.head if head is None else head
        if int(head.class_convs[0][0].conv.weight.shape[0]) == class_neck:
            return
        channels = [int(tower[0].conv.weight.shape[1]) for tower in head.class_convs]
        head.class_convs = head.build_class_convs(channels, class_neck, self.nb_classes)
        head.class_neck = class_neck
        head.num_classes = self.nb_classes
        head.init_bias()
        head._loss_fn = None
        head.to(next(self.model.parameters()).device)

    def _load_transfer_weights(self, weights: str | Path) -> dict[str, int]:
        """Partially load same-family weights for training initialization."""
        path = Path(self._resolve_weights_path(str(weights)))
        if not path.exists():
            from ...utils.download import download_weights

            download_weights(str(path), self.size)

        if not path.exists():
            raise FileNotFoundError(f"Transfer weights not found at {weights}")

        loaded = load_untrusted_torch_file(
            str(path),
            map_location="cpu",
            context="transfer weights",
        )
        if isinstance(loaded, dict):
            metadata_keys = set(REQUIRED_CHECKPOINT_METADATA_KEYS) - {"model"}
            if metadata_keys & set(loaded):
                metadata_errors = validate_checkpoint_metadata(loaded, strict=False)
                if metadata_errors:
                    raise RuntimeError(
                        "Transfer checkpoint metadata is incomplete: "
                        + "; ".join(metadata_errors)
                    )
            if "letterbox_pad" in loaded:
                from ...preprocess.letterbox import normalize_letterbox_pad

                self.letterbox_pad = normalize_letterbox_pad(loaded.get("letterbox_pad"))

            ckpt_family = loaded.get("model_family", "")
            allowed_families = {
                self._get_model_name(),
                *getattr(self, "TRANSFER_COMPATIBLE_FAMILIES", ()),
            }
            if ckpt_family and ckpt_family not in allowed_families:
                raise RuntimeError(
                    f"Transfer checkpoint model_family='{ckpt_family}' does not "
                    f"match '{self._get_model_name()}'."
                )

            ckpt_task = loaded.get("task")
            if ckpt_task is not None:
                normalized_ckpt_task = normalize_task(ckpt_task)
                if normalized_ckpt_task != self.task and normalized_ckpt_task != "detect":
                    raise RuntimeError(
                        f"Transfer checkpoint task='{normalized_ckpt_task}' is "
                        f"not compatible with task='{self.task}'."
                    )

            if "model" in loaded:
                state_dict = loaded["model"]
            elif "state_dict" in loaded:
                state_dict = loaded["state_dict"]
            else:
                state_dict = loaded
        else:
            state_dict = loaded

        state_dict = self._prepare_state_dict(self._strip_ddp_prefix(state_dict))
        total_tensors = len(state_dict)
        self._align_class_towers_for_transfer(state_dict)
        self._match_aux_branch(state_dict)
        self._align_aux_class_towers(state_dict)

        current = self.model.state_dict()
        matched = {
            key: value
            for key, value in state_dict.items()
            if key in current and current[key].shape == value.shape
        }
        current.update(matched)
        self.model.load_state_dict(current, strict=True)
        self.model.to(self.device)
        return {
            "loaded": len(matched),
            "skipped": max(total_tensors - len(matched), 0),
            "aux_loaded": sum(1 for key in matched if _is_yolo9_aux_key(key)),
        }

    def _default_transfer_weights_name(self) -> str:
        """Return the matching detect checkpoint filename for transfer learning."""
        return f"{self.FILENAME_PREFIX}{self.size}{self.WEIGHT_EXT}"

    def _train_pose(
        self,
        data: str,
        *,
        epochs: int,
        batch: int,
        imgsz,
        lr0: float,
        optimizer: str,
        device,
        workers: int,
        seed: int,
        project: str,
        name: str,
        exist_ok: bool,
        resume: bool | str | Path,
        amp: bool,
        amp_dtype: str,
        patience: int,
        allow_download_scripts: bool,
        pretrained: bool | str | Path | None,
        callbacks,
        loggers,
        **kwargs,
    ) -> dict:
        """Train the YOLO9 pose head on a YOLO-format keypoint dataset.

        The dataset ``data.yaml`` must declare ``kpt_shape: [num_keypoints, 2|3]``.
        If the keypoint layout differs from the loaded checkpoint, only the
        keypoint towers are rebuilt; the backbone, neck, box and class towers
        keep their weights, so ``pretrained=True`` initializes a fresh pose
        head from the matching detect checkpoint.
        """
        from libreyolo.data import load_data_config

        from .pose_trainer import YOLO9PoseTrainer

        if seed >= 0:
            import random

            import numpy as np

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if str(device).lower() not in ("cpu", "mps") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        try:
            data_config = load_data_config(
                data,
                autodownload=True,
                allow_scripts=allow_download_scripts,
                single_cls=bool(kwargs.get("single_cls", False)),
            )
            data = data_config.get("yaml_file", data)
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset config '{data}': {e}")

        kpt_shape = data_config.get("kpt_shape")
        if not kpt_shape or len(kpt_shape) < 1:
            raise ValueError(
                "Pose training requires 'kpt_shape: [num_keypoints, 2|3]' in the "
                "dataset data.yaml."
            )
        num_keypoints = int(kpt_shape[0])
        keypoint_dim = int(kpt_shape[1]) if len(kpt_shape) > 1 else 3
        if keypoint_dim not in (2, 3):
            raise ValueError(
                "Pose training requires kpt_shape second value to be 2 or 3 "
                f"(got {keypoint_dim})."
            )

        yaml_nc = data_config.get("nc")
        yaml_names = data_config.get("names")
        if yaml_nc is None and yaml_names is not None:
            yaml_nc = len(yaml_names)
        if yaml_nc is not None:
            yaml_nc = int(yaml_nc)

        # Keypoint layout first, class count second: the class rebuild
        # replaces the class towers only, so either order is safe, but the
        # keypoint rebuild re-initializes the towers the class rebuild does
        # not touch and mirrors the YOLO-NAS pose order.
        self._rebuild_for_new_keypoints(num_keypoints, keypoint_dim)
        if yaml_nc is not None and yaml_nc != self.nb_classes:
            self._rebuild_for_new_classes(yaml_nc)

        if yaml_names is not None:
            if isinstance(yaml_names, list):
                yaml_names = {i: n for i, n in enumerate(yaml_names)}
            self.names = self._sanitize_names(yaml_names, self.nb_classes)

        if resume and pretrained:
            raise ValueError("pretrained transfer cannot be combined with resume=True.")
        resume_path = self._resume_checkpoint(resume) if resume else None

        if pretrained:
            transfer_weights: str | Path
            if pretrained is True:
                transfer_weights = self._default_transfer_weights_name()
            else:
                transfer_weights = pretrained
            stats = self._load_transfer_weights(transfer_weights)
            logger.info(
                "Loaded %d transfer tensors from %s; skipped %d incompatible tensors.",
                stats["loaded"],
                transfer_weights,
                stats["skipped"],
            )

        trainer_kwargs = dict(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            num_keypoints=num_keypoints,
            keypoint_dim=keypoint_dim,
            data=data,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            optimizer=optimizer.lower(),
            device=device if device else "auto",
            workers=workers,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            resume=bool(resume_path),
            amp=amp,
            amp_dtype=amp_dtype,
            patience=patience,
            allow_download_scripts=allow_download_scripts,
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )
        trainer = YOLO9PoseTrainer(**trainer_kwargs)

        if resume_path:
            trainer.resume_source = resume_path
            trainer.setup()
            trainer.resume(resume_path)

        results = trainer.train()

        self._restore_after_training(results)

        return results

    def _trainer_class(self):
        """Trainer class used by ``train()`` (subclass hook)."""
        from .trainer import YOLO9Trainer

        return YOLO9Trainer

    def _extract_checkpoint_state(self, source: str | Path | dict | None) -> dict:
        """Return the weight dict from a path or already-loaded checkpoint."""
        if source is None:
            return {}
        if isinstance(source, dict):
            loaded = source
        else:
            path = Path(source)
            if not path.exists():
                return {}
            loaded = load_untrusted_torch_file(
                str(path),
                map_location="cpu",
                context="yolo9 aux probe",
            )
        if not isinstance(loaded, dict):
            return {}
        if "model" in loaded and isinstance(loaded["model"], dict):
            state = loaded["model"]
        elif "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
            state = loaded["state_dict"]
        else:
            state = loaded
        return self._prepare_state_dict(self._strip_ddp_prefix(state))

    def _maybe_enable_aux_from_path(
        self, source: str | Path | dict | None, aux_weight: float | None = None
    ) -> int:
        """Attach PGI if *source* carries aux tensors. Returns loaded aux count."""
        weight = resolve_aux_weight(aux_weight)
        if weight <= 0 or type(self.model).__name__ != "LibreYOLO9Model":
            return 0
        state = self._extract_checkpoint_state(source)
        if not any(_is_yolo9_aux_key(key) for key in state):
            return 0
        self.model.enable_aux(weight=weight, branch=self._checkpoint_aux_branch(state))
        return self._load_aux_tensors(state)

    def _reload_aux_from_path(self, source: str | Path | dict | None) -> int:
        """Load aux tensors into an already-attached PGI branch."""
        if getattr(self.model, "aux", None) is None:
            return 0
        return self._load_aux_tensors(self._extract_checkpoint_state(source))

    def _checkpoint_aux_branch(self, state_dict: dict) -> Optional[str]:
        """PGI branch kind stored in ``state_dict``, if this size can build it.

        yolo9-m/c checkpoints written by LibreYOLO 1.6.0 carry the top-down
        branch (``aux.spp`` / ``aux.elan_a4`` / ``aux.elan_a3``); newer ones
        and upstream conversions carry the ``aux.cblinear*`` second backbone.
        """
        branch = aux_branch_from_state_dict(state_dict)
        size = getattr(self.model, "config", None)
        try:
            supported = supported_aux_branches(size)
        except KeyError:
            return None
        return branch if branch in supported else None

    def _match_aux_branch(self, state_dict: dict) -> None:
        """Rebuild an attached PGI branch as the kind ``state_dict`` stores.

        No-op without an attached branch, without ``aux.*`` tensors in the
        dict, or when the kinds already agree. Otherwise the stored tensors
        would match no parameter and be dropped.
        """
        model = self.model
        if getattr(model, "aux", None) is None or not hasattr(model, "aux_branch"):
            return
        branch = self._checkpoint_aux_branch(state_dict)
        if branch is None or branch == model.aux_branch:
            return
        logger.info(
            "The weights carry the %r PGI auxiliary branch; building it instead "
            "of the %r one.",
            branch,
            model.aux_branch,
        )
        model.enable_aux(weight=model.aux_weight, branch=branch)

    def _align_aux_class_towers(self, state_dict: dict) -> None:
        """Give an attached PGI head the checkpoint's class-tower width.

        The checkpoint's width wins for the PGI head as for the main head;
        otherwise its class towers mismatch and silently stay random.
        """
        aux_head = getattr(self.model, "aux_head", None)
        aux_hidden = state_dict.get(f"aux_{_CLASS_TOWER_HIDDEN_KEY}")
        if aux_head is not None and aux_hidden is not None:
            self._rebuild_class_towers(int(aux_hidden.shape[0]), head=aux_head)

    def _load_aux_tensors(self, state_dict: dict) -> int:
        if not state_dict:
            return 0
        self._match_aux_branch(state_dict)
        self._align_aux_class_towers(state_dict)
        current = self.model.state_dict()
        matched = {
            key: value
            for key, value in state_dict.items()
            if _is_yolo9_aux_key(key)
            and key in current
            and current[key].shape == value.shape
        }
        if not matched:
            return 0
        current.update(matched)
        self.model.load_state_dict(current, strict=True)
        self.model.to(self.device)
        return len(matched)

    # =========================================================================
    # Inference pipeline
    # =========================================================================

    def _get_preprocess_numpy(self):
        from functools import partial

        from .utils import preprocess_numpy

        # INT8 calibration must see the same pad placement as inference.
        return partial(preprocess_numpy, letterbox_pad=self.letterbox_pad)

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int], float]:
        effective_size = (
            input_size if input_size is not None else self._get_input_size()
        )
        tensor, img, size = preprocess_image(
            image,
            input_size=effective_size,
            color_format=color_format,
            letterbox_pad=self.letterbox_pad,
        )
        return tensor, img, size, 1.0

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        return self.model(input_tensor)

    def _postprocess(
        self,
        output: Any,
        conf_thres: float,
        iou_thres: float,
        original_size: Tuple[int, int],
        max_det: int = 300,
        ratio: float = 1.0,
        **kwargs,
    ) -> Dict:
        actual_input_size = kwargs.get("input_size", self._get_input_size())
        return postprocess(
            output,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            input_size=actual_input_size,
            original_size=original_size,
            max_det=max_det,
            letterbox=kwargs.get("letterbox", True),
            letterbox_pad=self.letterbox_pad,
        )

    def _get_val_preprocessor(self, img_size: int | None = None):
        if getattr(self, "input_profile", None) is not None:
            return super()._get_val_preprocessor(img_size)
        if img_size is None:
            img_size = self._get_input_size()
        from ...utils.image_size import imgsz_to_hw

        return self.val_preprocessor_class(
            img_size=imgsz_to_hw(img_size),
            letterbox_pad=self.letterbox_pad,
        )

    # =========================================================================
    # Public API
    # =========================================================================

    def get_distill_config(self) -> Dict:
        """Return distillation config derived from this model's architecture.

        The tap points are the three neck FPN outputs (P3, P4, P5) and
        channel dimensions come from ``YOLO9_CONFIGS[size]["head_channels"]``.
        """
        from .nn import YOLO9_CONFIGS

        cfg = YOLO9_CONFIGS[self.size]
        return {
            "tap_points": ["neck.elan_up2", "neck.elan_down1", "neck.elan_down2"],
            "channels": list(cfg["head_channels"]),
            "strides": [8, 16, 32],
        }

    def get_backbone_distill_config(self) -> Dict:
        """Single-scale backbone config for foundation-teacher distillation.

        Used when the teacher is a semantic ViT (e.g. DINOv2) rather than a
        detector: supervision lands on the stride-16 backbone stage (P4,
        ``backbone.elan3``) instead of the detection-specific neck. The teacher
        is single-scale, so this returns one tap point.
        """
        from .nn import YOLO9_CONFIGS

        cfg = YOLO9_CONFIGS[self.size]
        p4_channels = cfg["stages"][1][1]  # elan3 (P4) output width
        return {
            "tap_points": ["backbone.elan3"],
            "channels": [p4_channels],
            "strides": [16],
        }

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int = _TRAIN_DEFAULTS.epochs,
        batch: int = _TRAIN_DEFAULTS.batch,
        imgsz: Union[int, Tuple[int, int]] = _TRAIN_DEFAULTS.imgsz,
        lr0: float = _TRAIN_DEFAULTS.lr0,
        optimizer: str = _TRAIN_DEFAULTS.optimizer,
        device: str = "",
        workers: int = _TRAIN_DEFAULTS.workers,
        seed: int = _TRAIN_DEFAULTS.seed,
        project: str = _TRAIN_DEFAULTS.project,
        name: str = _TRAIN_DEFAULTS.name,
        exist_ok: bool = _TRAIN_DEFAULTS.exist_ok,
        resume: bool | str | Path = _TRAIN_DEFAULTS.resume,
        amp: bool = _TRAIN_DEFAULTS.amp,
        amp_dtype: str = _TRAIN_DEFAULTS.amp_dtype,
        patience: int = _TRAIN_DEFAULTS.patience,
        allow_download_scripts: bool = False,
        pretrained: bool | str | Path | None = None,
        callbacks: TrainCallbacks = None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Train the YOLOv9 model on a dataset.

        Args:
            data: Path to data.yaml file (required).
            epochs: Number of epochs to train.
            batch: Batch size.
            imgsz: Input image size. Accepts an int (square) or (height, width) tuple.
            lr0: Initial learning rate.
            optimizer: Optimizer name ('SGD', 'Adam', 'AdamW').
            device: Device to train on ('' = auto-detect).
            workers: Number of dataloader workers.
            seed: Random seed for reproducibility.
            project: Root directory for training runs.
            name: Experiment name.
            exist_ok: If True, overwrite existing experiment directory.
            resume: True resumes the loaded training checkpoint; a path resumes
                that checkpoint. The run restores its saved training arguments
                (data, epochs, imgsz, batch, lr0, ...) and continues in its own
                directory; arguments passed explicitly override the saved ones.
            amp: Enable automatic mixed precision training.
            amp_dtype: CUDA AMP dtype, ``float16`` or ``bfloat16``.
            patience: Early stopping patience.
            pretrained: Optional training initialization weights. Use True to
                load the matching LibreYOLO9 detect checkpoint for transfer
                learning, or pass a checkpoint path/name.
            callbacks: Optional callback or iterable. One object may define
                fitness(metrics) to select best.pt and drive patience; custom
                fitness requires a new run (resume=False).
            loggers: Optional built-in experiment loggers: a registered name,
                a configured logger instance, or an iterable mixing both.

        Returns:
            Training results dict with final_loss, best_mAP50, best_mAP50_95, etc.
        """
        if normalize_task(getattr(self, "task", None) or "detect") == "pose":
            return self._train_pose(
                data,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                lr0=lr0,
                optimizer=optimizer,
                device=device,
                workers=workers,
                seed=seed,
                project=project,
                name=name,
                exist_ok=exist_ok,
                resume=resume,
                amp=amp,
                amp_dtype=amp_dtype,
                patience=patience,
                allow_download_scripts=allow_download_scripts,
                pretrained=pretrained,
                callbacks=callbacks,
                loggers=loggers,
                **kwargs,
            )

        from libreyolo.data import load_data_config

        # Seed before adapting the class head. Rebuilding for a dataset with a
        # different class count initializes new parameters, so seeding later
        # would make identical seed= runs start from different heads.
        if seed >= 0:
            import random
            import numpy as np

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if str(device).lower() not in ("cpu", "mps") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        try:
            data_config = load_data_config(
                data,
                autodownload=True,
                allow_scripts=allow_download_scripts,
                single_cls=bool(kwargs.get("single_cls", False)),
            )
            data = data_config.get("yaml_file", data)
        except ValueError:
            raise
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset config '{data}': {e}") from e

        yaml_nc = data_config.get("nc")
        yaml_names = data_config.get("names")

        # If no nc in data.yaml, infer it by counting.
        if yaml_nc is None and yaml_names is not None:
            yaml_nc = len(yaml_names)
        if yaml_nc is not None:
            yaml_nc = int(yaml_nc)

        if yaml_nc is not None and yaml_nc != self.nb_classes:
            self._rebuild_for_new_classes(yaml_nc)

        # Apply custom class names from data config
        if yaml_names is not None:
            if isinstance(yaml_names, list):
                yaml_names = {i: n for i, n in enumerate(yaml_names)}
            self.names = self._sanitize_names(yaml_names, self.nb_classes)

        if resume and pretrained:
            raise ValueError("pretrained transfer cannot be combined with resume=True.")
        resume_path = self._resume_checkpoint(resume) if resume else None

        # PGI aux is training-only. Attach before trainer.setup() so the
        # optimizer / EMA / DDP see the extra parameters. Resume of a
        # single-head 1.5 checkpoint stays single-head.
        aux_weight = resolve_aux_weight(kwargs.get("aux_weight", _TRAIN_DEFAULTS.aux_weight))
        aux_loaded = 0
        if type(self.model).__name__ == "LibreYOLO9Model":
            if resume_path:
                self._maybe_enable_aux_from_path(resume_path, aux_weight)
            elif aux_weight > 0:
                self.model.enable_aux(weight=aux_weight)
                # Inference load stripped aux.* from official converts; put
                # those PGI tensors back now that the branch exists.
                aux_loaded = self._reload_aux_from_path(self.model_path)
            else:
                # A PGI branch left over from an earlier train() in this
                # session must not keep training when aux_weight=0.
                self.model.disable_aux()

        if pretrained:
            transfer_weights: str | Path
            if pretrained is True:
                transfer_weights = self._default_transfer_weights_name()
            else:
                transfer_weights = pretrained
            stats = self._load_transfer_weights(transfer_weights)
            aux_loaded += stats.get("aux_loaded", 0)
            logger.info(
                "Loaded %d transfer tensors from %s; skipped %d incompatible tensors.",
                stats["loaded"],
                transfer_weights,
                stats["skipped"],
            )

        # Pretrained weights without PGI tensors (every published LibreYOLO9
        # checkpoint) would leave the branch randomly initialised on top of a
        # converged model. Train the main head only unless aux_weight was
        # passed explicitly; from-scratch runs keep the branch.
        if (
            not resume_path
            and getattr(self.model, "aux", None) is not None
            and kwargs.get("aux_weight") is None
            and aux_loaded == 0
            and (self.model_path or pretrained)
        ):
            self.model.disable_aux()
            logger.info(
                "The loaded weights carry no PGI auxiliary tensors; training the "
                "main head only. Pass aux_weight=%s to train a new auxiliary branch.",
                aux_weight,
            )

        trainer_kwargs = dict(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            data=data,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            optimizer=optimizer.lower(),
            device=device if device else "auto",
            workers=workers,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            resume=bool(resume_path),
            amp=amp,
            amp_dtype=amp_dtype,
            patience=patience,
            allow_download_scripts=allow_download_scripts,
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )
        trainer = self._trainer_class()(**trainer_kwargs)

        if resume_path:
            trainer.resume_source = resume_path
            trainer.setup()
            trainer.resume(resume_path)

        results = trainer.train()

        self._restore_after_training(results)

        return results
