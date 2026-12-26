"""LibreDFINE — BaseModel wrapper for the D-FINE native detection family."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from libreyolo.training.ddp_spawn import ddp_aware

from ...training.callbacks import TrainCallbacks
from ...training.config import DFINEConfig
from ...tasks import normalize_task, task_to_suffix
from ...utils.image_loader import ImageInput
from ...utils.image_size import imgsz_to_hw
from ...validation.preprocessors import DFINEValPreprocessor
from ...utils.serialization import load_untrusted_torch_file
from ..base import BaseModel
from .nn import LibreDFINEModel
from ...postprocess.dfine import (
    postprocess,
    postprocess_pose,
    postprocess_seg,
    postprocess_semantic,
    semantic_logits_at,
)
from .utils import (
    preprocess_cv2_image,
    preprocess_image,
    unwrap_dfine_checkpoint,
)

logger = logging.getLogger(__name__)

_TRAIN_DEFAULTS = DFINEConfig()

# Cityscapes train-ID names, spelled as the other LibreYOLO Cityscapes
# families spell them. The D-FINE-seg checkpoints hyphenate two of them
# (``traffic-light``, ``traffic-sign``); ``upstream_checkpoint_metadata`` maps
# that released label map onto these names.
CITYSCAPES_NAMES = {
    0: "road",
    1: "sidewalk",
    2: "building",
    3: "wall",
    4: "fence",
    5: "pole",
    6: "traffic light",
    7: "traffic sign",
    8: "vegetation",
    9: "terrain",
    10: "sky",
    11: "person",
    12: "rider",
    13: "car",
    14: "truck",
    15: "bus",
    16: "train",
    17: "motorcycle",
    18: "bicycle",
}

# D-FINE-seg's Cityscapes semantic models run on the native (height, width)
# canvas they were trained at.
SEMANTIC_INPUT_SIZE = (1024, 2048)

# Decoder buffers rebuilt from ``eval_spatial_size`` rather than loaded, for
# the tasks in ``LibreDFINE.REGENERATED_ANCHOR_TASKS``.
ANCHOR_BUFFER_KEYS = ("decoder.anchors", "decoder.valid_mask")


class LibreDFINE(BaseModel):
    """LibreYOLO wrapper for D-FINE.

    Loads upstream ``dfine_{n,s,m,l,x}_coco.pth`` checkpoints and supports
    inference, fine-tuning (via ``DFINETrainer``), validation, and export
    (ONNX / TensorRT / OpenVINO).

    ``task='segment'`` adds the D-FINE-seg mask head.
    COCO-pretrained ``LibreDFINE{n,s,m,l,x}-seg.pt`` weights auto-download from
    the LibreYOLO Hugging Face org (converted from ArgoSA/D-FINE-seg,
    Apache-2.0). Fine-tuning from detect weights instead requires an explicit
    transfer (``allow_detect_to_segment_transfer=True``, which the
    ``libreyolo train ... task=segment`` CLI passes automatically).

    ``task='semantic'`` replaces the DETR decoder with the D-FINE-seg dense
    head: ``LibreDFINE{n,s,m,l,x}-sem.pt`` are the Cityscapes models, run on
    the native 1024x2048 canvas. ``task='pose'`` adds the D-FINE-seg keypoint
    head: ``LibreDFINEs-pose.pt`` is the COCO person model (17 keypoints).
    Both are converted from ArgoSA/D-FINE-seg. The third column of pose
    ``keypoints`` is the presence probability (is the point labelled at
    all); the head's separate visibility output is not exposed. Training a
    pose model from detect weights (``allow_detect_to_pose_transfer=True``)
    or a semantic model from detect or segment weights
    (``allow_detect_to_semantic_transfer=True``) is an explicit transfer
    too; the CLI passes the flag for ``task=pose`` / ``task=semantic``.
    """

    FAMILY = "dfine"
    RESUME_RESTORES_TRAIN_ARGS = True
    FILENAME_PREFIX = "LibreDFINE"
    TRAIN_CONFIG = DFINEConfig
    INPUT_SIZES = {"n": 640, "s": 640, "m": 640, "l": 640, "x": 640}
    SUPPORTED_TASKS = ("detect", "segment", "semantic", "pose")
    # Forward is pure tensor work with no host sync, verified to capture and
    # replay bit-identically (tests/unit/test_cuda_graph_families.py).
    SUPPORTS_CUDA_GRAPH = True
    DEFAULT_TASK = "detect"
    TASK_INPUT_SIZES = {
        "detect": INPUT_SIZES,
        "segment": INPUT_SIZES,
        "semantic": {s: SEMANTIC_INPUT_SIZE for s in INPUT_SIZES},
        "pose": INPUT_SIZES,
    }
    POSE_NUM_KEYPOINTS = 17
    KEYPOINT_DIM = 3
    # D-FINE-seg published its COCO keypoint model for size s only.
    UNPUBLISHED_WEIGHTS: Dict[str, str] = {
        f"LibreDFINE{size}-pose": (
            "D-FINE-seg released a COCO keypoint checkpoint for size s only "
            "(LibreDFINEs-pose.pt). Train this size from its detect weights "
            f"instead: libreyolo train model=LibreDFINE{size}.pt task=pose "
            "data=<your pose yaml>."
        )
        for size in ("n", "m", "l", "x")
    }
    # D-FINE-seg rebuilds the decoder anchors at inference instead of loading
    # them, and its checkpoints carry EMA-drifted copies (up to 4e-4 on the
    # published -seg weights), so these tasks keep the model's own. Detect
    # loads them, as the original D-FINE does.
    REGENERATED_ANCHOR_TASKS: Tuple[str, ...] = ("segment", "pose")
    # The D-FINE-seg models (segment, semantic, pose) were trained and predict
    # upstream with OpenCV linear resizing, as LibreYOLO's D-FINE validation
    # resizes. PIL's antialiased bilinear moved scores by up to 0.15 and lost
    # detections on downscaled frames. Detect keeps the original D-FINE resize
    # (PIL, as its torchvision pipeline).
    CV2_RESIZE_TASKS: Tuple[str, ...] = ("segment", "semantic", "pose")
    # Read by the shared semantic dataset, validator and exporter: the
    # semantic models take a plain stretch to the canvas, no padding.
    semantic_resize_mode = "stretch"
    semantic_imgsz_divisor = 32
    # Scale range of the semantic training sampler's jitter (sem_trainer.py):
    # the range upstream's mosaic samples, which that jitter replaces.
    semantic_scale_jitter = (0.5, 1.5)
    val_preprocessor_class = DFINEValPreprocessor
    TTA_FIXED_SIZE = True  # resizes to a fixed square; multi-scale TTA is a no-op
    # The eval forward (HGNetv2 backbone + hybrid encoder + FDR decoder) is
    # pure tensor work at a fixed eval_spatial_size: anchors are regenerated
    # lazily but settle during capture warmup, and top-k selection has a
    # static output shape. Captures and replays bit-identically
    # (tests/unit/test_cuda_graph_detr_families.py).
    SUPPORTS_CUDA_GRAPH = True

    @classmethod
    def train_config_for_task(cls, task):
        # Keypoint and semantic training have their own recipes and fields.
        # Subclasses (LibreGTR, LibreRTDETRv4, ...) keep their config.
        if cls.FAMILY == "dfine" and task == "pose":
            from .pose_trainer import DFINEPoseConfig

            return DFINEPoseConfig
        if cls.FAMILY == "dfine" and task == "semantic":
            from .sem_trainer import DFINESemConfig

            return DFINESemConfig
        return cls.TRAIN_CONFIG

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        # D-FINE-unique decoder key prefix.  ``pre_bbox_head`` is present in
        # D-FINE but absent from RT-DETR (which otherwise shares
        # ``dec_bbox_head``, ``denoising_class_embed``, and ``enc_bbox_head``).
        #
        # Dome-DETR derives from D-FINE and carries ``pre_bbox_head`` too, so
        # reject its DeFE-bearing checkpoints explicitly. Registry order
        # already puts LibreDOMEDETR first; this makes the rejection hold even
        # when ``can_load`` is consulted on its own.
        if "backbone.backbone._model.blocks.0.attn.gk_proj.0.weight" in weights_dict:
            return False
        if any(k.startswith("encoder.DeFE.") for k in weights_dict):
            return False
        # RiO-DETRv2 also carries ``pre_bbox_head``; its angle head is unique.
        if any(k.startswith("decoder.dec_angle_head.") for k in weights_dict):
            return False
        if cls.is_semantic_state_dict(weights_dict):
            return True
        return any("decoder.pre_bbox_head." in k for k in weights_dict)

    @staticmethod
    def is_semantic_state_dict(weights_dict: dict) -> bool:
        """D-FINE-seg dense head: no DETR decoder, a classifier on the mask fuser."""
        return (
            "decoder.classifier.weight" in weights_dict
            and "decoder.neck.0.0.weight" in weights_dict
            and "encoder.lateral_convs.0.conv.weight" in weights_dict
            and "backbone.stem.stem1.conv.weight" in weights_dict
            and any(k.startswith("decoder.mask_decoder.") for k in weights_dict)
            and not any(k.startswith("decoder.pre_bbox_head.") for k in weights_dict)
        )

    @classmethod
    def detect_size_from_filename(cls, filename: str) -> Optional[str]:
        detected = super().detect_size_from_filename(filename)
        if detected is not None:
            return detected
        # Covers upstream D-FINE (dfine_hgnetv2_n_coco.pth) and D-FINE-seg
        # (dfine_seg_n_coco.pt, dfine_sem_n_cityscapes.pt, dfine_kpts_s_coco.pt)
        # release filenames.
        m = re.search(
            r"dfine(?:_hgnetv2)?(?:_seg|_sem|_kpts)?_([nsmlx])(?:_|\.|$)",
            filename.lower(),
        )
        if m:
            return m.group(1)
        return None

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        """Infer size from distinctive shapes.

        Strategy: encoder hidden_dim (via ``encoder.lateral_convs.0.conv.weight``
        in-channels) separates N (128) / X (384) / the rest (256). Among the
        256-group, encoder input_proj[0] in-channels (backbone stage out
        channels) distinguishes S (256, B0) / M (384, B2) / L (512, B4).
        """
        enc_hidden_key = "encoder.lateral_convs.0.conv.weight"
        if enc_hidden_key not in weights_dict:
            return None
        enc_hidden = int(weights_dict[enc_hidden_key].shape[1])

        enc_levels = sum(
            1
            for k in weights_dict
            if k.startswith("encoder.input_proj.") and "conv.weight" in k
        )

        if enc_hidden == 128 and enc_levels == 2:
            return "n"
        if enc_hidden == 384 and enc_levels == 3:
            return "x"
        if enc_hidden == 256 and enc_levels == 3:
            enc0_key = "encoder.input_proj.0.conv.weight"
            if enc0_key in weights_dict:
                enc0_in = int(weights_dict[enc0_key].shape[1])
                return {256: "s", 384: "m", 512: "l"}.get(enc0_in)
        return None

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> Optional[int]:
        if cls.is_semantic_state_dict(weights_dict):
            return int(weights_dict["decoder.classifier.weight"].shape[0])
        key = "decoder.dec_score_head.0.bias"
        if key in weights_dict:
            return int(weights_dict[key].shape[0])
        return None

    @classmethod
    def detect_num_keypoints(cls, weights_dict: dict) -> Optional[int]:
        """Keypoint count of a D-FINE-seg keypoint head (4 outputs per point)."""
        for key in (
            "decoder.kpt_head.0.layers.2.weight",
            "decoder.kpt_head.0.layers.2.base_layer.weight",
        ):
            weight = weights_dict.get(key)
            if weight is not None:
                return int(weight.shape[0]) // 4
        return None

    @classmethod
    def detect_checkpoint_task(cls, weights_dict: dict) -> Optional[str]:
        # The dense semantic head reuses the instance mask fuser, so it is
        # told apart before the mask keys are read.
        if cls.is_semantic_state_dict(weights_dict):
            return "semantic"
        if any(k.startswith("decoder.kpt_head.") for k in weights_dict):
            return "pose"
        if any(
            k.startswith("decoder.mask_decoder.") or k.startswith("decoder.mask_head.")
            for k in weights_dict
        ):
            return "segment"
        return None

    @classmethod
    def default_checkpoint_names(
        cls, nc: int, task: Optional[str] = None
    ) -> Optional[Dict[int, str]]:
        if task == "semantic" and nc == len(CITYSCAPES_NAMES):
            return dict(CITYSCAPES_NAMES)
        if task == "pose" and nc == 1:
            return {0: "person"}
        return None

    @classmethod
    def upstream_checkpoint_metadata(cls, loaded: Any, *, source=None) -> dict:
        """Names, canvas and keypoint layout from a D-FINE-seg ``meta`` block."""
        meta = loaded.get("meta") if isinstance(loaded, dict) else None
        if not isinstance(meta, dict):
            return {}
        metadata: Dict[str, Any] = {}
        label_to_name = meta.get("label_to_name")
        if isinstance(label_to_name, dict) and label_to_name:
            names = {int(k): str(v) for k, v in label_to_name.items()}
            spaced = {k: v.replace("-", " ") for k, v in names.items()}
            metadata["names"] = (
                dict(CITYSCAPES_NAMES) if spaced == CITYSCAPES_NAMES else names
            )
        img_size = meta.get("img_size")
        if isinstance(img_size, (list, tuple)) and len(img_size) == 2:
            height, width = int(img_size[0]), int(img_size[1])
            metadata["imgsz"] = max(height, width)
            if height != width:
                metadata.update(imgsz_h=height, imgsz_w=width)
        kpts = meta.get("kpts")
        if isinstance(kpts, dict):
            shape = kpts.get("shape")
            if isinstance(shape, (list, tuple)) and shape:
                metadata["num_keypoints"] = int(shape[0])
                metadata["keypoint_dim"] = int(shape[1]) if len(shape) > 1 else 2
            sigmas = kpts.get("sigmas")
            if isinstance(sigmas, (list, tuple)) and sigmas:
                metadata["oks_sigmas"] = [float(s) for s in sigmas]
        return metadata

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def __init__(
        self,
        model_path,
        size: str,
        nb_classes: int = 80,
        device: str = "auto",
        task: str | None = None,
        allow_detect_to_segment_transfer: bool = False,
        allow_detect_to_pose_transfer: bool = False,
        allow_detect_to_semantic_transfer: bool = False,
        **kwargs,
    ):
        # Must be set before super().__init__ — weight loading (and its task
        # validation hook) runs inside the base constructor.
        self._allow_detect_to_segment_transfer = bool(allow_detect_to_segment_transfer)
        self._allow_detect_to_pose_transfer = bool(allow_detect_to_pose_transfer)
        self._allow_detect_to_semantic_transfer = bool(
            allow_detect_to_semantic_transfer
        )
        # Pose head width; a checkpoint with another count rebuilds the head
        # when it loads. LibreGTR sets its own before delegating here.
        if not hasattr(self, "num_keypoints"):
            self.num_keypoints = self.POSE_NUM_KEYPOINTS
        if not hasattr(self, "keypoint_dim"):
            self.keypoint_dim = self.KEYPOINT_DIM
        # OKS sigmas a pose checkpoint records; model.save() writes them back.
        if not hasattr(self, "oks_sigmas"):
            self.oks_sigmas = None
        checkpoint = model_path if isinstance(model_path, dict) else None
        if isinstance(model_path, dict):
            model_path = unwrap_dfine_checkpoint(model_path)
        if nb_classes == 80 and task is not None and self.FAMILY == "dfine":
            # A fresh pose or semantic model defaults to the classes of the
            # published weights (COCO person, Cityscapes) rather than the 80
            # COCO detection classes; a checkpoint still sets its own count.
            # Subclasses (LibreGTR) keep their own defaults.
            nb_classes = {"pose": 1, "semantic": len(CITYSCAPES_NAMES)}.get(
                normalize_task(task), nb_classes
            )
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            task=task,
            **kwargs,
        )
        self.TRAIN_CONFIG = self.train_config_for_task(self.task)
        if checkpoint is not None:
            self._cache_checkpoint_train_config(checkpoint)
        if isinstance(model_path, str):
            self._load_weights(model_path)
        if self.task == "semantic" and self.nb_classes == len(CITYSCAPES_NAMES):
            if all(name == f"class_{i}" for i, name in self.names.items()):
                self.names = dict(CITYSCAPES_NAMES)

    @property
    def _is_segmentation(self) -> bool:
        # Adapter flag derived from the canonical task state; shared surfaces
        # (tiled predict, export naming) dispatch mask handling on it.
        return self.task == "segment"

    @property
    def semantic_val_imgsz(self):
        """Semantic training validates on the full canvas."""
        return self.input_size if self.task == "semantic" else None

    def _init_model(self) -> nn.Module:
        if self.task == "pose" and self.names == {0: "class_0"}:
            self.names = {0: "person"}
        return LibreDFINEModel(
            config=self.size,
            nb_classes=self.nb_classes,
            eval_spatial_size=imgsz_to_hw(self.input_size),
            enable_mask_head=self.task == "segment",
            semantic=self.task == "semantic",
            num_kpts=self.num_keypoints if self.task == "pose" else 0,
            train_from_scratch=self._is_scratch_build(),
        )

    def _rebuild_for_num_keypoints(self, num_keypoints: int) -> None:
        """Rebuild the pose head for another keypoint count, keeping the rest."""
        old_state = self.model.state_dict()
        self.num_keypoints = int(num_keypoints)
        self._in_rebuild = True
        try:
            self.model = self._init_model()
        finally:
            self._in_rebuild = False
        self._reapply_input_configuration()
        new_state = self.model.state_dict()
        for key, value in old_state.items():
            if key in new_state and new_state[key].shape == value.shape:
                new_state[key] = value
        self.model.load_state_dict(new_state)
        self.model.to(self.device)

    def _restore_keypoint_layout(self, loaded: dict) -> None:
        """Take the label layout and OKS sigmas a pose checkpoint records."""
        keypoint_dim = loaded.get("keypoint_dim")
        if keypoint_dim is not None:
            self.keypoint_dim = int(keypoint_dim)
        sigmas = loaded.get("oks_sigmas")
        if sigmas:
            self.oks_sigmas = [float(s) for s in sigmas]

    def _save_extra_metadata(self) -> Dict[str, Any]:
        """``model.save()`` keeps the keypoint fields the pose trainer saves."""
        if self.task != "pose":
            return {}
        metadata: Dict[str, Any] = {
            "num_keypoints": int(self.num_keypoints),
            "keypoint_dim": int(self.keypoint_dim),
        }
        if self.oks_sigmas:
            metadata["oks_sigmas"] = [float(s) for s in self.oks_sigmas]
        return metadata

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        if self.task == "semantic":
            return {
                "backbone": self.model.backbone,
                "backbone_stem": self.model.backbone.stem,
                "encoder": self.model.encoder,
                "encoder_input_proj": self.model.encoder.input_proj,
                "encoder_fpn": self.model.encoder.fpn_blocks,
                "encoder_pan": self.model.encoder.pan_blocks,
                "decoder": self.model.decoder,
                "mask_decoder": self.model.decoder.mask_decoder,
                "semantic_neck": self.model.decoder.neck,
                "classifier": self.model.decoder.classifier,
            }
        layers = {
            "backbone": self.model.backbone,
            "backbone_stem": self.model.backbone.stem,
            "encoder": self.model.encoder,
            "encoder_input_proj": self.model.encoder.input_proj,
            "encoder_fpn": self.model.encoder.fpn_blocks,
            "encoder_pan": self.model.encoder.pan_blocks,
            "decoder": self.model.decoder,
            "decoder_input_proj": self.model.decoder.input_proj,
            "dec_bbox_head": self.model.decoder.dec_bbox_head,
            "dec_score_head": self.model.decoder.dec_score_head,
        }
        if self.task == "segment":
            layers["mask_decoder"] = self.model.decoder.mask_decoder
            layers["mask_head"] = self.model.decoder.mask_head
        if self.task == "pose":
            layers["kpt_head"] = self.model.decoder.kpt_head
            if getattr(self.model.decoder, "kpt_decoder", None) is not None:
                layers["kpt_decoder"] = self.model.decoder.kpt_decoder
        return layers

    def _get_preprocess_numpy(self):
        if getattr(self, "task", "detect") in self.CV2_RESIZE_TASKS:
            from ...preprocess.dfine import preprocess_cv2_numpy

            return preprocess_cv2_numpy
        from .utils import preprocess_numpy

        return preprocess_numpy

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Any, Tuple[int, int], float]:
        effective_size = input_size if input_size is not None else self.input_size
        if self.task in self.CV2_RESIZE_TASKS:
            return preprocess_cv2_image(
                image,
                input_size=effective_size,
                color_format=color_format,
            )
        return preprocess_image(
            image,
            input_size=effective_size,
            color_format=color_format,
        )

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        return self.model(input_tensor)

    def _postprocess(
        self,
        output: Any,
        conf_thres: float,
        iou_thres: float,
        original_size: Tuple[int, int],
        max_det: int = 300,
        **kwargs,
    ) -> Dict:
        if self.task == "semantic":
            return postprocess_semantic(output, original_size=original_size)
        if self.task == "pose":
            return postprocess_pose(
                output,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                original_size=original_size,
                max_det=max_det,
            )
        if self.task == "segment":
            return postprocess_seg(
                output,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                original_size=original_size,
                max_det=max_det,
                # Route the mask upsample through the model input resolution so
                # PyTorch masks match the exported-backend two-step resize path.
                input_size=kwargs.get("input_size") or self.input_size,
            )
        return postprocess(
            output,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            original_size=original_size,
            max_det=max_det,
        )

    def _postprocess_semantic_logits(self, output, original_size, ratio=1.0, **kwargs):
        """Pre-argmax logits at ``original_size``; used by flip TTA."""
        return semantic_logits_at(output, original_size)

    @staticmethod
    def _apply_lora(model) -> None:
        """LoRA recipe replayed when loading an adapter checkpoint."""
        from ...training.lora import apply_lora_to_detr

        apply_lora_to_detr(model)

    def _strict_loading(self) -> bool:
        # D-FINE checkpoints carry buffers (anchors, valid_mask) that are
        # regenerated at forward time from eval_spatial_size. Tolerate drift.
        return False

    def _prepare_state_dict(self, state_dict: dict) -> dict:
        if self.task in self.REGENERATED_ANCHOR_TASKS:
            state_dict = {
                k: v for k, v in state_dict.items() if k not in ANCHOR_BUFFER_KEYS
            }
        if (
            self.task == "semantic"
            and getattr(self, "_allow_detect_to_semantic_transfer", False)
            and not self.is_semantic_state_dict(state_dict)
        ):
            # Detect / segment weights: the backbone, the encoder and (from
            # -seg weights) the mask fuser carry over; the DETR decoder does
            # not exist in the dense model.
            state_dict = {
                k: v
                for k, v in state_dict.items()
                if not k.startswith("decoder.") or k.startswith("decoder.mask_decoder.")
            }
        return state_dict

    def _prepare_model_for_state_dict(self, state_dict: dict) -> None:
        super()._prepare_model_for_state_dict(state_dict)
        if self.task == "pose":
            num_keypoints = self.detect_num_keypoints(state_dict)
            if num_keypoints and num_keypoints != self.num_keypoints:
                self._rebuild_for_num_keypoints(num_keypoints)

    def _validate_loaded_state_dict_for_task(
        self,
        state_dict: dict,
        checkpoint: dict | None = None,
    ) -> None:
        detected_task = self.detect_checkpoint_task(state_dict)
        if (
            detected_task == "segment"
            and self.task != "segment"
            and not (self.task == "semantic" and self._task_transfer_allowed("segment"))
        ):
            raise RuntimeError(
                "D-FINE segmentation checkpoints must be loaded with task='segment' "
                "or a '-seg' filename suffix."
            )
        if detected_task in ("semantic", "pose") and self.task != detected_task:
            raise RuntimeError(
                f"D-FINE {detected_task} checkpoints must be loaded with "
                f"task='{detected_task}' or a '-{task_to_suffix(detected_task)}' "
                "filename suffix."
            )
        if self.task in ("semantic", "pose") and detected_task != self.task:
            head = "semantic" if self.task == "semantic" else "keypoint"
            source = detected_task or "detect"
            if self._task_transfer_allowed(source):
                logger.info(
                    "Initializing D-FINE %s model from %s weights: the %s head is "
                    "randomly initialized and requires training.",
                    self.task,
                    source,
                    head,
                )
                return
            flag = f"allow_detect_to_{self.task}_transfer"
            raise RuntimeError(
                f"This D-FINE checkpoint has no {head} head ({source} weights), "
                f"but the model was initialized for task='{self.task}'. Load a "
                f"D-FINE {self.task} checkpoint such as "
                f"{self.FILENAME_PREFIX}{self.size}-{task_to_suffix(self.task)}.pt, "
                f"or pass {flag}=True to start {self.task} training from these "
                f"weights (the `libreyolo train ... task={self.task}` CLI does "
                "this for you)."
            )
        if self.task == "segment" and detected_task is None:
            # Detect weights carry no mask head; predicting with a randomly
            # initialized one would silently return garbage masks.
            if not getattr(self, "_allow_detect_to_segment_transfer", False):
                raise RuntimeError(
                    "This D-FINE checkpoint has no mask head (detect weights), but "
                    "the model was initialized for task='segment'. Detect-to-segment "
                    "initialization is only supported as an explicit training "
                    "transfer: pass allow_detect_to_segment_transfer=True to "
                    "LibreDFINE (the `libreyolo train ... task=segment` CLI does "
                    "this for you), then train before predicting."
                )
            logger.info(
                "Initializing D-FINE segment model from detect weights: the mask "
                "head is randomly initialized and requires training."
            )

    def _task_transfer_allowed(self, source_task: str) -> bool:
        """Whether ``source_task`` weights may initialize this task's model."""
        if source_task == self.task:
            return True
        if self.task == "segment":
            return source_task == "detect" and self._allow_detect_to_segment_transfer
        if self.task == "pose":
            return source_task == "detect" and self._allow_detect_to_pose_transfer
        if self.task == "semantic":
            return source_task in ("detect", "segment") and getattr(
                self, "_allow_detect_to_semantic_transfer", False
            )
        return False

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int | None = None,
        batch: int | None = None,
        imgsz: int | None = None,
        lr0: float | None = None,
        device: str = "",
        workers: int = 4,
        seed: int = 0,
        project: str = "runs/train",
        name: str | None = None,
        exist_ok: bool = False,
        resume: bool = False,
        amp: bool = _TRAIN_DEFAULTS.amp,
        patience: int = 50,
        callbacks: TrainCallbacks = None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Fine-tune or train D-FINE on a YOLO-format dataset config.

        For v1 inference-only usage, just don't call this. To fine-tune from
        upstream weights, pass ``data="coco128.yaml"`` (or your own data yaml).

        ``task='semantic'`` trains the dense head with its own recipe (see
        ``sem_trainer.train_semantic``); the defaults below are the
        detection recipe used by the other tasks.

        Args:
            data: Path to the dataset YAML file.
            epochs: Number of epochs to train (default 132).
            batch: Batch size (default 16).
            imgsz: Input image size (default 640).
            lr0: Initial learning rate (default 2e-4).
            device: Device to train on ('' = auto-detect).
            workers: Number of dataloader workers.
            seed: Random seed for reproducibility.
            project: Root directory for training runs.
            name: Experiment name (default "dfine_exp").
            exist_ok: If True, overwrite existing experiment directory.
            resume: If True, resume training from the loaded checkpoint.
            amp: Enable automatic mixed precision training.
            patience: Early stopping patience.
            callbacks: Optional training callback or iterable of callbacks.
            loggers: Optional built-in experiment loggers: a registered name,
                a configured logger instance, or an iterable mixing both.
        """
        if self.task == "semantic":
            from .sem_trainer import train_semantic

            return train_semantic(
                self,
                data=data,
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                lr0=lr0,
                device=device,
                workers=workers,
                seed=seed,
                project=project,
                name=name,
                exist_ok=exist_ok,
                resume=resume,
                amp=amp,
                patience=patience,
                callbacks=callbacks,
                loggers=loggers,
                **kwargs,
            )
        epochs = 132 if epochs is None else epochs
        batch = 16 if batch is None else batch
        imgsz = 640 if imgsz is None else imgsz
        lr0 = 2e-4 if lr0 is None else lr0
        name = _TRAIN_DEFAULTS.name if name is None else name

        from libreyolo.data import load_data_config

        if self.task == "pose":
            from .pose_trainer import DFINEPoseTrainer as DFINETrainer
        else:
            from .trainer import DFINETrainer

        try:
            data_config = load_data_config(
                data,
                autodownload=True,
                single_cls=bool(kwargs.get("single_cls", False)),
            )
            data = data_config.get("yaml_file", data)
        except ValueError:
            raise
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset config '{data}': {e}") from e

        if self.task == "pose":
            # kpt_shape sizes the keypoint head (rebuilt when K differs) and
            # gives the trainer num_keypoints / keypoint_dim / flip_idx.
            from .pose_trainer import prepare_pose_training

            kwargs = prepare_pose_training(self, data_config, kwargs)

        yaml_nc = data_config.get("nc")
        yaml_names = data_config.get("names")
        if yaml_nc is not None and yaml_nc != self.nb_classes:
            self._rebuild_for_new_classes(yaml_nc)
        if yaml_names is not None:
            if isinstance(yaml_names, list):
                yaml_names = {i: n for i, n in enumerate(yaml_names)}
            self.names = self._sanitize_names(yaml_names, self.nb_classes)

        if seed >= 0:
            import random

            import numpy as np

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if str(device).lower() not in ("cpu", "mps") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        trainer = DFINETrainer(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            data=data,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            device=device if device else "auto",
            workers=workers,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            resume=resume,
            amp=amp,
            patience=patience,
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )

        if resume:
            trainer.setup()
            trainer.resume(self._resume_checkpoint(resume))
            return trainer.train()

        results = trainer.train()

        best_ckpt = results.get("best_checkpoint")
        if best_ckpt and Path(best_ckpt).exists():
            self.model_path = best_ckpt
            self._load_weights(best_ckpt)

        # The trainer may have forced a different device than the wrapper's
        # (e.g., MPS-fallback to CPU). Restore the model to the wrapper's
        # device so subsequent ``model.val()`` / ``model.predict()`` calls
        # don't hit input/weight device mismatches.
        self.model.to(self.device)

        return results

    def _load_weights(self, model_path: str):
        model_path = self._resolve_weights_path(model_path)
        path = Path(model_path)
        download_error = None
        if not path.exists():
            from ...utils.download import download_weights

            try:
                download_weights(model_path, self.size)
            except Exception as exc:
                download_error = exc
        if not path.exists():
            if download_error is not None:
                raise FileNotFoundError(
                    f"D-FINE weights file not found: {model_path}\n"
                    f"Auto-download failed: {download_error}"
                ) from download_error
            raise FileNotFoundError(f"D-FINE weights file not found: {model_path}")

        try:
            loaded = load_untrusted_torch_file(
                model_path, map_location="cpu", context="D-FINE weights"
            )
            self._cache_checkpoint_train_config(loaded)
            state_dict = unwrap_dfine_checkpoint(loaded)
            state_dict = self._prepare_state_dict(
                self._strip_ddp_prefix(dict(state_dict))
            )
            self._validate_loaded_state_dict_for_task(
                state_dict, loaded if isinstance(loaded, dict) else None
            )

            if isinstance(loaded, dict):
                ckpt_family = loaded.get("model_family", "")
                own_family = self._get_model_name()
                if ckpt_family and ckpt_family != own_family:
                    raise RuntimeError(
                        f"Checkpoint was trained with model_family='{ckpt_family}' "
                        f"but is being loaded into '{own_family}'."
                    )
                ckpt_task = loaded.get("task")
                if ckpt_task is not None:
                    normalized_ckpt_task = normalize_task(ckpt_task)
                    if not self._task_transfer_allowed(normalized_ckpt_task):
                        raise RuntimeError(
                            f"Checkpoint was trained for task='{normalized_ckpt_task}' "
                            f"but this model was initialized for task='{self.task}'. "
                            "Pass the matching task."
                        )
                ckpt_nc = loaded.get("nc")
                if ckpt_nc is not None and ckpt_nc != self.nb_classes:
                    self._rebuild_for_new_classes(int(ckpt_nc))
                ckpt_names = loaded.get("names")
                effective_nc = int(ckpt_nc) if ckpt_nc is not None else self.nb_classes
                if ckpt_names is not None:
                    self.names = self._sanitize_names(ckpt_names, effective_nc)
                # A semantic model fine-tuned on another canvas reloads at it.
                self._restore_checkpoint_input_size(loaded)
                if self.task == "pose":
                    self._restore_keypoint_layout(loaded)

            self._prepare_model_for_state_dict(state_dict)

            # Replay LoRA injection for adapter checkpoints. A model trained
            # with lora=True saves its transformer Linears under peft keys
            # (``.base_layer.``/``lora_A``/``lora_B``); rebuild the adapted
            # graph before loading so those keys line up.
            from ...training.lora import module_has_lora, state_dict_has_lora

            if state_dict_has_lora(state_dict) and not module_has_lora(self.model):
                self._apply_lora(self.model)

            from ...utils.input_channels import restore_channels

            restore_channels(self, loaded)
            missing, unexpected = self.model.load_state_dict(
                state_dict, strict=self._strict_loading()
            )
            # Loudly surface unexpected keys during bring-up — silent drift here
            # has historically masked whole-module misalignment.
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys when loading D-FINE weights: {sorted(unexpected)[:10]}"
                    + (
                        f" (+{len(unexpected) - 10} more)"
                        if len(unexpected) > 10
                        else ""
                    )
                )
            # A class-count or keypoint rebuild above replaces the module with a
            # fresh one in training mode; leave it in eval, as the base loader does.
            self.model.to(self.device).eval()
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(
                f"Failed to load D-FINE weights from {model_path}: {e}"
            ) from e
