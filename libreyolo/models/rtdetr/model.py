"""LibreRTDETR implementation for LibreYOLO."""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from libreyolo.training.ddp_spawn import ddp_aware
from PIL import Image

from ...training.callbacks import TrainCallbacks
from ..base import BaseModel
from ...postprocess.rtdetr import postprocess as rtdetr_postprocess
from ...utils.image_loader import ImageInput
from .nn import RTDETRModel
from .config import RTDETRConfig
from ...validation.preprocessors import RTDETRValPreprocessor

_TRAIN_DEFAULTS = RTDETRConfig()


# Model configs — derived from official RT-DETR YAML configs
RTDETR_CONFIGS = {
    "r18": {
        "backbone_depth": 18,
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": False,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 256,
        "encoder_dim_feedforward": 1024,
        "encoder_expansion": 0.5,
        "decoder_hidden_dim": 256,
        "num_decoder_layers": 3,
        "eval_idx": -1,
    },
    "r34": {
        "backbone_depth": 34,
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": False,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 256,
        "encoder_dim_feedforward": 1024,
        "encoder_expansion": 0.5,
        "decoder_hidden_dim": 256,
        "num_decoder_layers": 4,
        "eval_idx": -1,
    },
    "r50": {
        "backbone_depth": 50,
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": True,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 256,
        "encoder_dim_feedforward": 1024,
        "encoder_expansion": 1.0,
        "decoder_hidden_dim": 256,
        "num_decoder_layers": 6,
        "eval_idx": -1,
    },
    "r50m": {
        "backbone_depth": 50,
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": True,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 256,
        "encoder_dim_feedforward": 1024,
        "encoder_expansion": 0.5,
        "decoder_hidden_dim": 256,
        "num_decoder_layers": 6,
        "eval_idx": 2,
    },
    "r101": {
        "backbone_depth": 101,
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": True,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 384,
        "encoder_dim_feedforward": 2048,
        "encoder_expansion": 1.0,
        "decoder_hidden_dim": 256,
        "decoder_dim_feedforward": 1024,
        "num_decoder_layers": 6,
        "eval_idx": -1,
    },
    "l": {
        "backbone_type": "hgnetv2",
        "backbone_arch": "L",
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": True,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 256,
        "encoder_dim_feedforward": 1024,
        "encoder_expansion": 1.0,
        "decoder_hidden_dim": 256,
        "num_decoder_layers": 6,
        "eval_idx": -1,
    },
    "x": {
        "backbone_type": "hgnetv2",
        "backbone_arch": "X",
        "backbone_freeze_at": 0,
        "backbone_freeze_norm": True,
        "backbone_pretrained": True,
        "encoder_hidden_dim": 384,
        "encoder_dim_feedforward": 2048,
        "encoder_expansion": 1.0,
        "decoder_hidden_dim": 256,
        "decoder_dim_feedforward": 1024,
        "num_decoder_layers": 6,
        "eval_idx": -1,
    },
}


class LibreRTDETR(BaseModel):
    """RT-DETR model for object detection.

    RT-DETR is a real-time Detection Transformer using ResNet backbone with
    hybrid encoder and multi-scale deformable attention decoder.

    Args:
        model_path: Path to weights, pre-loaded state_dict, or None for fresh model.
        size: Model size variant ("r18", "r34", "r50", "r50m", "r101").
        nb_classes: Number of classes (default: 80 for COCO).
        device: Device for inference.

    Example::

        >>> model = LibreRTDETR(size="r50")
        >>> detections = model.predict("path/to/image.jpg")
    """

    # Class-level metadata
    FAMILY = "rtdetr"
    FILENAME_PREFIX = "LibreRTDETR"
    # Forward is pure tensor work with no host sync, verified to capture and
    # replay bit-identically (tests/unit/test_cuda_graph_families.py).
    SUPPORTS_CUDA_GRAPH = True
    TTA_FIXED_SIZE = True  # resizes to a fixed square; multi-scale TTA is a no-op
    INPUT_SIZES = {
        "r18": 640,
        "r34": 640,
        "r50": 640,
        "r50m": 640,
        "r101": 640,
        "l": 640,
        "x": 640,
    }
    TRAIN_CONFIG = RTDETRConfig
    RESUME_RESTORES_TRAIN_ARGS = True
    val_preprocessor_class = RTDETRValPreprocessor

    # =========================================================================
    # Registry classmethods
    # =========================================================================

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        """Detect RT-DETR-specific keys in the state dict.

        RT-DETR and D-FINE share several decoder head names, so require the
        RT-DETR decoder input projection path that D-FINE does not have.
        """
        keys = set(weights_dict.keys())
        # RiO-DETRv2 shares the RT-DETRv2 input projections and heads; its
        # angle-distribution head is unique to it.
        if any(k.startswith("decoder.dec_angle_head.") for k in keys):
            return False
        has_backbone = any(
            k.startswith(("backbone.res_layers", "backbone.stages")) for k in keys
        )
        has_encoder_input_proj = any(k.startswith("encoder.input_proj") for k in keys)
        has_decoder_input_proj = any(k.startswith("decoder.input_proj") for k in keys)
        has_decoder_head = any(
            k.startswith(("decoder.dec_score_head", "decoder.enc_score_head"))
            for k in keys
        )
        return (
            has_backbone
            and has_encoder_input_proj
            and has_decoder_input_proj
            and has_decoder_head
        )

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        """Detect model size from weights."""
        keys = set(weights_dict.keys())

        # HGNetv2 backbone (l/x): distinguish by encoder hidden_dim (256 vs 384).
        if any(k.startswith("backbone.stages") for k in keys):
            for k, v in weights_dict.items():
                if k == "encoder.input_proj.0.0.weight":
                    return "x" if v.shape[0] == 384 else "l"
            return "l"

        enc0 = weights_dict.get("encoder.input_proj.0.0.weight")
        if enc0 is not None and int(enc0.shape[0]) == 384:
            return "r101"

        # PResNet bottleneck checkpoints use branch2c, not a "conv3" name.
        has_bottleneck = any(
            k.startswith("backbone.res_layers.") and ".branch2c." in k for k in keys
        )

        if not has_bottleneck:
            # r18 or r34 — check by layer count
            # r18: [2,2,2,2], r34: [3,4,6,3]
            # Count unique layer indices in backbone.res_layers.0
            stage0_keys = [
                k
                for k in weights_dict.keys()
                if k.startswith("backbone.res_layers.0.blocks.")
            ]
            block_indices = set()
            for k in stage0_keys:
                parts = k.split(".")
                if len(parts) > 5:
                    try:
                        block_indices.add(int(parts[4]))
                    except ValueError:
                        pass
            if len(block_indices) <= 2:
                return "r18"
            else:
                return "r34"

        stage2_blocks = {
            int(k.split(".")[4])
            for k in keys
            if k.startswith("backbone.res_layers.2.blocks.")
            and len(k.split(".")) > 5
            and k.split(".")[4].isdigit()
        }
        if len(stage2_blocks) > 6:
            return "r101"

        # r50m uses encoder_expansion=0.5, so the first CSPRepLayer projects to
        # 128 channels; r50 uses expansion=1.0 and keeps 256 channels.
        fpn_key = "encoder.fpn_blocks.0.conv1.conv.weight"
        if fpn_key in weights_dict and int(weights_dict[fpn_key].shape[0]) == 128:
            return "r50m"
        return "r50"

    @classmethod
    def convert_upstream_state_dict(cls, weights_dict: dict) -> Optional[dict]:
        """Remap upstream RT-DETR checkpoints to the v1 key layout.

        Upstream v1 releases already use the native numeric encoder
        input-projection keys and pass straight through; v2 releases name
        those submodules (``.conv``/``.norm``) and need the remap. ResNet
        checkpoints with v2's discrete-sampling buffers belong to
        LibreRTDETRv2; v2 HGNetv2 checkpoints ship under this v1 family.
        """
        from .convert import (
            V2_SAMPLING_FRAGMENT,
            convert_to_v1,
            has_upstream_input_proj_keys,
        )

        if has_upstream_input_proj_keys(weights_dict):
            if not cls.can_load(weights_dict):
                return None
            is_resnet = any(
                k.startswith("backbone.res_layers") for k in weights_dict
            )
            if is_resnet and any(V2_SAMPLING_FRAGMENT in k for k in weights_dict):
                return None
            return convert_to_v1(weights_dict)
        return super().convert_upstream_state_dict(weights_dict)

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> int:
        """Detect number of classes from the classification head."""
        # The classification head is decoder.dec_score_head.{last_layer}.bias
        # Find the last dec_score_head layer
        score_head_keys = [
            k
            for k in weights_dict.keys()
            if "dec_score_head" in k and k.endswith(".bias")
        ]
        if score_head_keys:
            # Get the last layer's bias shape
            last_key = sorted(score_head_keys)[-1]
            return weights_dict[last_key].shape[0]
        return 80  # default COCO

    @classmethod
    def get_download_url(cls, filename: str) -> Optional[str]:
        # Legacy size inference below accepts tokens such as "-l" anywhere.
        # Autodownload must not mistake another family's "-log" or "-layered"
        # variant for RT-DETR-L. Keep that inference only for local checkpoints.
        basename = os.path.basename(filename)
        # Ecosystem names (rtdetr-l.pt) and the hyphenated LibreRTDETR-l.pt
        # download the canonical LibreRTDETR<size>.pt, as in 1.5.0.
        alias = re.fullmatch(
            r"(?:rtdetr|librertdetr)-([a-z0-9]+)\.pt", basename.lower()
        )
        if alias is not None and alias.group(1) in cls.INPUT_SIZES:
            basename = f"{cls.FILENAME_PREFIX}{alias.group(1)}.pt"
        pattern = cls._filename_regex()
        if pattern is None or pattern.fullmatch(basename.lower()) is None:
            return None
        canonical = cls.FILENAME_PREFIX + basename[len(cls.FILENAME_PREFIX) :].lower()
        return super().get_download_url(canonical)

    @classmethod
    def detect_size_from_filename(cls, filename: str) -> Optional[str]:
        """Override to handle multi-char size codes like r18, r34, r50, r50m, r101."""
        sizes = list(cls.INPUT_SIZES.keys())
        # Sort by length descending to match r50m before r50
        sizes_sorted = sorted(sizes, key=len, reverse=True)
        basename = os.path.basename(filename)
        for size in sizes_sorted:
            pattern = rf"{cls.FILENAME_PREFIX}[-_]?{re.escape(size)}[^a-z0-9]"
            if re.search(pattern, basename):
                return size
            # Also try just the size code anywhere in the filename.
            # The basename.startswith() branch is restricted to multi-char
            # sizes (r18, r34, r50, r50m, r101): single-char codes like "l"
            # and "x" match arbitrary English filenames ("last.pt",
            # "xlnet.pt") and would misroute unrelated checkpoints here.
            # Require a non-alphanumeric delimiter after the size code so
            # substrings like "_x" inside "model_xlnet.pt" do not match.
            if re.search(rf"(?:-|_){re.escape(size)}[^a-z0-9]", basename):
                return size
            if len(size) > 1 and basename.startswith(f"{size}"):
                return size
        return None

    # =========================================================================
    # Initialization
    # =========================================================================

    def __init__(
        self,
        model_path=None,
        size: str = "r50",
        nb_classes: int = 80,
        device: str = "auto",
        **kwargs,
    ):
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            **kwargs,
        )

        if isinstance(model_path, str):
            self._load_weights(model_path)

    # =========================================================================
    # Model lifecycle
    # =========================================================================

    def _init_model(self) -> nn.Module:
        """Initialize the RTDETR model."""
        cfg = RTDETR_CONFIGS[self.size]
        # Skip pretrained download when weights will be loaded immediately after
        # (_loading_from_weights) or when called from _rebuild_for_new_classes
        # (_in_rebuild) — in both cases the backbone weights are overwritten anyway.
        scratch = self._is_scratch_build()
        skip = (
            scratch
            or getattr(self, "_in_rebuild", False)
            or getattr(self, "_loading_from_weights", False)
        )
        pretrained = cfg["backbone_pretrained"] and not skip
        freeze_at = -1 if scratch else cfg["backbone_freeze_at"]
        freeze_norm = False if scratch else cfg["backbone_freeze_norm"]
        backbone_kwargs: Dict[str, Any] = {}
        if cfg.get("backbone_type") == "hgnetv2":
            from .hgnetv2 import HGNetv2

            backbone_kwargs["backbone"] = HGNetv2(
                name=cfg["backbone_arch"],
                return_idx=[1, 2, 3],
                freeze_at=freeze_at,
                freeze_norm=freeze_norm,
                pretrained=pretrained,
            )
        else:
            backbone_kwargs.update(
                backbone_depth=cfg["backbone_depth"],
                backbone_freeze_at=freeze_at,
                backbone_freeze_norm=freeze_norm,
                backbone_pretrained=pretrained,
            )
        return RTDETRModel(
            num_classes=self.nb_classes,
            **backbone_kwargs,
            hidden_dim=cfg["encoder_hidden_dim"],
            dim_feedforward=cfg["encoder_dim_feedforward"],
            expansion=cfg["encoder_expansion"],
            decoder_hidden_dim=cfg["decoder_hidden_dim"],
            decoder_dim_feedforward=cfg.get("decoder_dim_feedforward", 1024),
            num_decoder_layers=cfg["num_decoder_layers"],
            eval_idx=cfg["eval_idx"],
        )

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        """Return mapping of layer names to module objects."""
        return {
            "backbone": self.model.backbone,
            "encoder": self.model.encoder,
            "decoder": self.model.decoder,
        }

    def _strict_loading(self) -> bool:
        """RTDETR uses non-strict loading to handle variable layer counts."""
        return False

    def _prepare_model_for_state_dict(self, state_dict: dict) -> None:
        """Replay LoRA injection for adapter checkpoints.

        RT-DETR loads non-strictly, so without the replay a lora=True
        checkpoint's adapter tensors would be dropped silently instead of
        erroring. Rebuild the adapted graph so the peft keys line up.
        """
        from ...training.lora import (
            apply_lora_to_detr,
            module_has_lora,
            state_dict_has_lora,
        )

        if state_dict_has_lora(state_dict) and not module_has_lora(self.model):
            apply_lora_to_detr(self.model)

    @classmethod
    def _get_trainer_class(cls):
        """Hook for sibling families to override; defaults to v1's trainer."""
        from .trainer import RTDETRTrainer

        return RTDETRTrainer

    # =========================================================================
    # Inference pipeline
    # =========================================================================

    @staticmethod
    def _get_preprocess_numpy():
        from .utils import preprocess_numpy

        return preprocess_numpy

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Image.Image, Tuple[int, int], float]:
        """Preprocess image for RTDETR: resize to 640x640, normalize to [0,1], no letterbox."""
        import cv2
        from ...utils.image_loader import ImageLoader

        img = ImageLoader.load(image, color_format=color_format)
        orig_w, orig_h = img.size
        original_size = (orig_w, orig_h)

        # Convert PIL to numpy (RGB)
        img_np = np.array(img)

        effective_size = input_size if input_size is not None else self.input_size

        # Resize to square
        img_resized = cv2.resize(img_np, (effective_size, effective_size))

        # Normalize to [0, 1]
        img_float = img_resized.astype(np.float32) / 255.0

        # HWC -> CHW
        img_chw = img_float.transpose(2, 0, 1)

        # To tensor and add batch dimension
        input_tensor = torch.from_numpy(img_chw).unsqueeze(0)

        ratio = 1.0  # RTDETR uses direct resize, not letterbox
        return input_tensor, img, original_size, ratio

    def _forward(self, input_tensor: torch.Tensor) -> Any:
        """Run model forward pass."""
        with torch.no_grad():
            outputs = self.model(input_tensor)
        return outputs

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
        """Convert RTDETR outputs to detection results.

        Delegates to ``libreyolo.postprocess.rtdetr.postprocess`` (extracted
        verbatim from this method).
        """
        return rtdetr_postprocess(
            output,
            conf_thres,
            iou_thres,
            original_size,
            max_det=max_det,
            ratio=ratio,
            **kwargs,
        )

    # =========================================================================
    # Public API
    # =========================================================================

    def export(
        self, format: str = "onnx", *, opset: int | None = None, **kwargs
    ) -> str:
        """Export model. RTDETR requires opset >= 17 for deformable attention (F.grid_sample)."""
        if opset is None and str(format).lower() != "qnn":
            opset = 17
        if opset is not None:
            kwargs["opset"] = opset
        return super().export(format, **kwargs)

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int = _TRAIN_DEFAULTS.epochs,
        batch: int = _TRAIN_DEFAULTS.batch,
        imgsz: int = _TRAIN_DEFAULTS.imgsz,
        lr0: float = _TRAIN_DEFAULTS.lr0,
        lr_backbone: float = _TRAIN_DEFAULTS.lr_backbone,
        optimizer: str = _TRAIN_DEFAULTS.optimizer,
        scheduler: str = _TRAIN_DEFAULTS.scheduler,
        device: str = "",
        workers: int = _TRAIN_DEFAULTS.workers,
        seed: int = _TRAIN_DEFAULTS.seed,
        project: str = _TRAIN_DEFAULTS.project,
        name: str = _TRAIN_DEFAULTS.name,
        exist_ok: bool = _TRAIN_DEFAULTS.exist_ok,
        pretrained: bool = True,
        resume: bool = _TRAIN_DEFAULTS.resume,
        amp: bool = _TRAIN_DEFAULTS.amp,
        patience: int = _TRAIN_DEFAULTS.patience,
        allow_download_scripts: bool = False,
        callbacks: TrainCallbacks = None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Train the RT-DETR model on a dataset.

        Args:
            data: Path to data.yaml file (required).
            epochs: Number of epochs to train.
            batch: Batch size.
            imgsz: Input image size.
            lr0: Initial learning rate for encoder/decoder.
            lr_backbone: Initial learning rate for backbone (typically 10x lower).
            optimizer: Optimizer name ('AdamW', 'Adam', 'SGD').
            scheduler: LR scheduler ('linear', 'cos', 'warmcos').
            device: Device to train on ('' = auto-detect).
            workers: Number of dataloader workers.
            seed: Random seed for reproducibility.
            project: Root directory for training runs.
            name: Experiment name.
            exist_ok: If True, overwrite existing experiment directory.
            pretrained: Use pretrained weights if available.
            resume: If True, resume training from the loaded checkpoint.
            amp: Enable automatic mixed precision training.
            patience: Early stopping patience.
            callbacks: Optional training callback or iterable of callbacks.
            loggers: Optional built-in experiment loggers: a registered name,
                a configured logger instance, or an iterable mixing both.

        Returns:
            Training results dict with final_loss, best_mAP50, best_mAP50_95, etc.
        """
        trainer_cls = self._get_trainer_class()
        from libreyolo.data import load_data_config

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
        if yaml_nc is not None and yaml_nc != self.nb_classes:
            self._rebuild_for_new_classes(yaml_nc)

        # Apply custom class names from data config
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

        trainer = trainer_cls(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=self.nb_classes,
            data=data,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            lr_backbone=lr_backbone,
            optimizer=optimizer.lower(),
            scheduler=scheduler.lower(),
            device=device if device else "auto",
            workers=workers,
            seed=seed,
            project=project,
            name=name,
            exist_ok=exist_ok,
            resume=resume,
            amp=amp,
            patience=patience,
            allow_download_scripts=allow_download_scripts,
            callbacks=callbacks,
            loggers=loggers,
            **kwargs,
        )

        if resume:
            trainer.setup()
            trainer.resume(self._resume_checkpoint(resume))

        results = trainer.train()

        best_ckpt = results.get("best_checkpoint")
        if best_ckpt and Path(best_ckpt).exists():
            self._load_weights(best_ckpt)

        # Restore wrapper-side device after possible MPS->CPU trainer fallback
        # (no-op if the trainer didn't change device). Matches the D-FINE
        # pattern; safe for v1 since trainer there doesn't fall back.
        self.model.to(self.device)

        return results
