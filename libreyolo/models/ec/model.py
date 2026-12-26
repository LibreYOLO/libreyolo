"""LibreEC — BaseModel wrapper for the EC (EdgeCrafter detection) family."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from libreyolo.training.ddp_spawn import ddp_aware

from ...training.callbacks import TrainCallbacks
from ...tasks import normalize_task
from ...utils.image_loader import ImageInput
from ...utils.serialization import load_untrusted_torch_file
from ...validation.preprocessors import ECValPreprocessor
from ..base import BaseModel
from .nn import LibreECModel, LibreECPoseModel, LibreECSegModel
from ...postprocess.ec import postprocess, postprocess_pose, postprocess_seg
from .postprocess import preprocess_image, unwrap_ec_checkpoint

_POSE_HEAD_KEY = "decoder.keypoint_embedding.weight"
_SEG_HEAD_KEY = "decoder.decoder.segmentation_head.bias"


class LibreEC(BaseModel):
    """LibreYOLO wrapper for EdgeCrafter EC / ECPose / ECSeg."""

    FAMILY = "ec"
    RESUME_RESTORES_TRAIN_ARGS = True
    FILENAME_PREFIX = "LibreEC"
    INPUT_SIZES = {"s": 640, "m": 640, "l": 640, "x": 640}
    POSE_INPUT_SIZES = {"s": 640, "m": 640, "l": 640, "x": 640}
    SEG_INPUT_SIZES = {"s": 640, "m": 640, "l": 640, "x": 640}
    SUPPORTED_TASKS = ("detect", "pose", "segment")
    # Forward is pure tensor work with no host sync, verified to capture and
    # replay bit-identically (tests/unit/test_cuda_graph_families.py).
    SUPPORTS_CUDA_GRAPH = True
    DEFAULT_TASK = "detect"
    TASK_INPUT_SIZES = {
        "detect": INPUT_SIZES,
        "pose": POSE_INPUT_SIZES,
        "segment": SEG_INPUT_SIZES,
    }
    WEIGHT_VARIANTS = ("obj2coco",)
    POSE_NUM_KEYPOINTS = 17
    KEYPOINT_DIM = 3
    val_preprocessor_class = ECValPreprocessor
    # EC shares the D-FINE decoder line (ECTrainer subclasses DFINETrainer)
    # with an ECViT backbone; the eval forward is pure tensor work at a fixed
    # eval_spatial_size. Captures and replays bit-identically
    # (tests/unit/test_cuda_graph_detr_families.py).
    SUPPORTS_CUDA_GRAPH = True

    _GH_RELEASE_BASE = (
        "https://github.com/capsule2077/edgecrafter/releases/download/edgecrafterv1"
    )

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        # EC-unique: ECViT register token in the backbone. Distinct from
        # D-FINE's HGNetv2 stem and RT-DETR's resnet/dinov2 backbones.
        return "backbone.backbone.register_token" in weights_dict

    @classmethod
    def is_pose_state_dict(cls, weights_dict: dict) -> bool:
        return _POSE_HEAD_KEY in weights_dict

    @classmethod
    def is_seg_state_dict(cls, weights_dict: dict) -> bool:
        return _SEG_HEAD_KEY in weights_dict or any(
            k.startswith("decoder.decoder.segmentation_head") for k in weights_dict
        )

    @classmethod
    def detect_task_from_state_dict(cls, weights_dict: dict) -> Optional[str]:
        if cls.is_pose_state_dict(weights_dict):
            return "pose"
        if cls.is_seg_state_dict(weights_dict):
            return "segment"
        return None

    @classmethod
    def detect_checkpoint_task(cls, weights_dict: dict) -> Optional[str]:
        return cls.detect_task_from_state_dict(weights_dict)

    @classmethod
    def get_download_url(cls, filename: str) -> Optional[str]:
        # All EdgeCrafter weights (detect / pose / segment) are republished on
        # the LibreYOLO HF org with metadata baked in, so the base class default
        # already points where we want.  ``_GH_RELEASE_BASE`` stays as a
        # documented fallback for direct-download scripts.
        return super().get_download_url(filename)

    @classmethod
    def get_download_notice(cls, filename: str, url: str) -> Optional[str]:
        if cls.detect_variant_from_filename(filename) != "obj2coco":
            return None
        return (
            f"{Path(filename).name} contains Objects365-pretrained EdgeCrafter "
            "weights distributed for NON-COMMERCIAL USE ONLY under the "
            "EdgeCrafter License. Commercial use requires a separate upstream "
            "license. See the LICENSE and NOTICE in the weight repository; "
            "these weights are not covered by LibreYOLO's MIT license."
        )

    @staticmethod
    def _detect_pose(model_path) -> bool:
        if not isinstance(model_path, str):
            return False
        try:
            ckpt = load_untrusted_torch_file(
                model_path, map_location="cpu", context="EC task probe"
            )
            if isinstance(ckpt, dict) and isinstance(ckpt.get("task"), str):
                return normalize_task(ckpt["task"]) == "pose"
            state = unwrap_ec_checkpoint(ckpt)
            return _POSE_HEAD_KEY in state
        except Exception:
            return False

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        """Infer size from backbone embedding dim and projector out-dim.

        S: embed=192, proj=192        M: embed=256, proj=256
        L: embed=384, proj=256, enc_exp=0.75 (encoder fpn cv4 weight has fewer fan-in)
        X: embed=384, proj=256, enc_exp=1.5
        """
        reg_key = "backbone.backbone.register_token"
        proj_key = "backbone.projector.0.conv.weight"
        if reg_key not in weights_dict or proj_key not in weights_dict:
            return None
        embed_dim = int(weights_dict[reg_key].shape[-1])
        proj_dim = int(weights_dict[proj_key].shape[0])

        if embed_dim == 192 and proj_dim == 192:
            return "s"
        if embed_dim == 256 and proj_dim == 256:
            return "m"
        if embed_dim == 384 and proj_dim == 256:
            # Distinguish L vs X by encoder fusion-block expansion. With
            # expansion=0.75 (L), Fuse_Block c4=round(0.75*256/2)=96 → cv4
            # in_channels = c3 + 2*c4 = 512+192 = 704; with expansion=1.5 (X),
            # c4=192 → cv4 in_channels = 512+384 = 896.
            cv4_key = "encoder.fpn_blocks.0.cv4.conv.weight"
            if cv4_key in weights_dict:
                fan_in = int(weights_dict[cv4_key].shape[1])
                if fan_in == 704:
                    return "l"
                if fan_in == 896:
                    return "x"
        return None

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> Optional[int]:
        # Pose is person-only by contract; the loader rejects pose
        # checkpoints declaring anything but nc=1.
        if cls.is_pose_state_dict(weights_dict):
            return 1
        key = "decoder.dec_score_head.0.bias"
        if key in weights_dict:
            return int(weights_dict[key].shape[0])
        return None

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
        **kwargs,
    ):
        checkpoint = model_path if isinstance(model_path, dict) else None
        if isinstance(model_path, dict):
            model_path = unwrap_ec_checkpoint(model_path)
        resolved_task = normalize_task(task) if task is not None else None
        if resolved_task == "pose":
            # Pose head outputs 2 class logits (person, bg); user-facing single
            # class is "person" with index 0.
            nb_classes = 1
        self.num_keypoints = self.POSE_NUM_KEYPOINTS
        self.keypoint_dim = self.KEYPOINT_DIM
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=nb_classes,
            device=device,
            task=resolved_task,
            **kwargs,
        )
        if checkpoint is not None:
            self._cache_checkpoint_train_config(checkpoint)
        if self.task == "pose":
            self.names = {0: "person"}
        if isinstance(model_path, str):
            self._load_weights(model_path)

    def _init_model(self) -> nn.Module:
        if self.task == "pose":
            return LibreECPoseModel(
                config=self.size,
                eval_spatial_size=(self.input_size, self.input_size),
            )
        if self.task == "segment":
            return LibreECSegModel(
                config=self.size,
                nb_classes=self.nb_classes,
                eval_spatial_size=(self.input_size, self.input_size),
            )
        return LibreECModel(
            config=self.size,
            nb_classes=self.nb_classes,
            eval_spatial_size=(self.input_size, self.input_size),
        )

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        return {
            "backbone": self.model.backbone,
            "backbone_vit": self.model.backbone.backbone,
            "backbone_projector": self.model.backbone.projector,
            "encoder": self.model.encoder,
            "encoder_fpn": self.model.encoder.fpn_blocks,
            "encoder_pan": self.model.encoder.pan_blocks,
            "decoder": self.model.decoder,
            "decoder_input_proj": self.model.decoder.input_proj,
            "dec_bbox_head": self.model.decoder.dec_bbox_head,
            "dec_score_head": self.model.decoder.dec_score_head,
        }

    def _rebuild_for_new_classes(self, new_nb_classes: int):
        if self.task == "pose":
            return  # pose head has a fixed 2-class output
        super()._rebuild_for_new_classes(new_nb_classes)

    @staticmethod
    def _get_preprocess_numpy():
        from .postprocess import preprocess_numpy

        return preprocess_numpy

    def _preprocess(
        self,
        image: ImageInput,
        color_format: str = "auto",
        input_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Any, Tuple[int, int], float]:
        effective = input_size if input_size is not None else self.input_size
        return preprocess_image(image, input_size=effective, color_format=color_format)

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
        if self.task == "pose":
            return postprocess_pose(
                output,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                original_size=original_size,
                max_det=max_det,
                num_keypoints=self.POSE_NUM_KEYPOINTS,
            )
        if self.task == "segment":
            return postprocess_seg(
                output,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                original_size=original_size,
                max_det=max_det,
            )
        return postprocess(
            output,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            original_size=original_size,
            max_det=max_det,
        )

    def _strict_loading(self) -> bool:
        # EC checkpoints carry anchors/valid_mask buffers regenerated at
        # forward time. Mirror the D-FINE policy.
        return False

    @ddp_aware()
    def train(
        self,
        data: str,
        *,
        epochs: int = 74,
        batch: int = 16,
        imgsz: int = 640,
        lr0: float = 5e-4,
        device: str = "",
        workers: int = 4,
        seed: int = 0,
        project: str = "runs/train",
        name: str = "ec_exp",
        exist_ok: bool = False,
        resume: bool = False,
        amp: bool = True,
        patience: int = 50,
        callbacks: TrainCallbacks = None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Fine-tune EC on a YOLO-format dataset (detect / segment / pose).

        The task is taken from ``self.task`` (set at load time): ``detect`` and
        ``segment`` train through this method (the latter via
        :class:`ECSegTrainer`, adding a point-sampled BCE+Dice mask loss);
        ``pose`` is delegated to :meth:`_train_pose` (a DETRPose-style Hungarian
        matcher + OKS/L1 criterion). Segmentation needs YOLO polygon labels;
        pose needs YOLO keypoint labels with ``kpt_shape`` in the dataset yaml.

        All three follow upstream EdgeCrafter's recipe (AdamW, FlatCosine,
        EMA 0.9999, ImageNet-normalized inputs). Detect/seg add
        MAL+L1+GIoU+FGL+DDF. Loss and one-step training are validated on
        synthetic input. Full-fine-tune convergence, multi-GPU training, the
        stop-augmentation best-reload behavior, and the Objects365-to-COCO
        class remap have not been validated end to end.

        Args:
            callbacks: Optional training callback or iterable of callbacks.
            loggers: Optional built-in experiment loggers: a registered name,
                a configured logger instance, or an iterable mixing both.
        """
        if self.task == "pose":
            return self._train_pose(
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
        from pathlib import Path

        from libreyolo.data import load_data_config

        if self.task == "segment":
            from .seg_trainer import ECSegTrainer as trainer_cls
        else:
            from .trainer import ECTrainer as trainer_cls

        native_imgsz = int(self.input_size)
        if self.task == "segment" and int(imgsz) != native_imgsz:
            raise ValueError(
                "EC segmentation fine-tuning currently requires "
                f"imgsz={native_imgsz}; the ECSeg eval anchor grid is built at "
                "model construction for the native input size."
            )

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

        yaml_nc = data_config.get("nc")
        yaml_names = data_config.get("names")
        if yaml_nc is not None and yaml_nc != self.nb_classes:
            self._rebuild_for_new_classes(yaml_nc)

        if yaml_names is not None:
            if isinstance(yaml_names, list):
                yaml_names = {i: n for i, n in enumerate(yaml_names)}
            self.names = self._sanitize_names(yaml_names, self.nb_classes)

        if seed > 0:
            import random as _r
            import numpy as _np

            _r.seed(seed)
            _np.random.seed(seed)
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

        self.model.to(self.device)
        return results

    def _train_pose(
        self,
        data: str,
        *,
        epochs: int = 74,
        batch: int = 16,
        imgsz: int = 640,
        lr0: float = 5e-4,
        device: str = "",
        workers: int = 4,
        seed: int = 0,
        project: str = "runs/train",
        name: str = "ec_pose_exp",
        exist_ok: bool = False,
        resume: bool = False,
        amp: bool = True,
        patience: int = 50,
        callbacks=None,
        loggers=None,
        **kwargs,
    ) -> dict:
        """Fine-tune EdgeCrafter ECPose on a YOLO-format keypoint dataset.

        ECPose is a DETRPose keypoint transformer; this path follows DETRPose's
        released recipe — Hungarian matcher (class + keypoint
        L1 + OKS), VFL classification keyed on OKS, keypoint L1 + OKS losses,
        GO-LSD union matching, deep supervision over decoder/encoder/pre layers,
        and contrastive keypoint denoising — on a keypoint-aware (RGB +
        ImageNet-normalized) data pipeline. Full-fine-tune convergence has not
        been validated end to end. The dataset ``data.yaml`` must declare
        ``kpt_shape: [num_keypoints, 2|3]``; only the model's native keypoint
        count is supported because the head is fixed at construction.
        """
        from pathlib import Path

        from libreyolo.data import load_data_config
        from .pose_trainer import ECPoseTrainer

        native_imgsz = int(self.input_size)
        if int(imgsz) != native_imgsz:
            raise ValueError(
                "EC pose fine-tuning currently requires "
                f"imgsz={native_imgsz}; the ECPose eval anchor grid is built at "
                "model construction for the native input size."
            )

        flip_idx_override = object()
        explicit_flip_idx = kwargs.pop("flip_idx", flip_idx_override)

        try:
            data_config = load_data_config(data, autodownload=True)
            data = data_config.get("yaml_file", data)
        except ValueError:
            raise
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset config '{data}': {e}") from e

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
        if num_keypoints != self.POSE_NUM_KEYPOINTS:
            raise ValueError(
                f"EC pose fine-tuning supports {self.POSE_NUM_KEYPOINTS} keypoints "
                f"only (dataset declares {num_keypoints}). EC's keypoint head is "
                "fixed at construction; train a model built for that count instead."
            )

        yaml_nc = data_config.get("nc")
        if yaml_nc is not None and int(yaml_nc) != 1:
            raise ValueError(
                "EC pose fine-tuning supports single-class pose datasets only "
                f"(dataset declares nc={yaml_nc})."
            )

        yaml_names = data_config.get("names")
        if yaml_names is not None:
            if len(yaml_names) != 1:
                raise ValueError(
                    "EC pose fine-tuning supports single-class pose datasets only "
                    f"(dataset declares {len(yaml_names)} names)."
                )
            if isinstance(yaml_names, list):
                yaml_names = {i: n for i, n in enumerate(yaml_names)}
            self.names = self._sanitize_names(yaml_names, 1)

        flip_idx = (
            explicit_flip_idx
            if explicit_flip_idx is not flip_idx_override
            else data_config.get("flip_idx")
        )

        if seed > 0:
            import random as _r
            import numpy as _np

            _r.seed(seed)
            _np.random.seed(seed)
            torch.manual_seed(seed)
            if str(device).lower() not in ("cpu", "mps") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        trainer = ECPoseTrainer(
            model=self.model,
            wrapper_model=self,
            size=self.size,
            num_classes=1,
            num_keypoints=num_keypoints,
            keypoint_dim=keypoint_dim,
            flip_idx=flip_idx,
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
                    f"EC weights file not found: {model_path}\n"
                    f"Auto-download failed: {download_error}"
                ) from download_error
            raise FileNotFoundError(f"EC weights file not found: {model_path}")

        try:
            loaded = load_untrusted_torch_file(
                model_path, map_location="cpu", context="EC weights"
            )
            self._cache_checkpoint_train_config(loaded)
            state_dict = unwrap_ec_checkpoint(loaded)
            state_dict = self._strip_ddp_prefix(dict(state_dict))

            ckpt_task = self.detect_task_from_state_dict(state_dict) or "detect"
            if ckpt_task != self.task:
                raise RuntimeError(
                    f"Checkpoint is an EC-{ckpt_task} model but this instance "
                    f"was initialized for task='{self.task}'. Pass the matching "
                    "task or use a different checkpoint."
                )

            if isinstance(loaded, dict):
                ckpt_family = loaded.get("model_family", "")
                own_family = self._get_model_name()
                if ckpt_family and ckpt_family != own_family:
                    raise RuntimeError(
                        f"Checkpoint was trained with model_family='{ckpt_family}' "
                        f"but is being loaded into '{own_family}'."
                    )
                ckpt_nc = loaded.get("nc")
                ckpt_names = loaded.get("names")
                if self.task == "pose":
                    effective_nc = int(ckpt_nc) if ckpt_nc is not None else 1
                    if effective_nc != 1:
                        raise RuntimeError(
                            "EC pose checkpoints must declare nc=1 "
                            f"(got nc={effective_nc})."
                        )
                    if ckpt_names is not None:
                        if len(ckpt_names) != 1:
                            raise RuntimeError(
                                "EC pose checkpoints must carry exactly one class name "
                                f"(got {len(ckpt_names)})."
                            )
                        self.names = self._sanitize_names(ckpt_names, 1)
                else:
                    if ckpt_nc is not None and ckpt_nc != self.nb_classes:
                        self._rebuild_for_new_classes(int(ckpt_nc))
                    effective_nc = int(ckpt_nc) if ckpt_nc is not None else self.nb_classes
                    if ckpt_names is not None:
                        self.names = self._sanitize_names(ckpt_names, effective_nc)

            # Replay LoRA injection for adapter checkpoints. A model trained
            # with lora=True saves its transformer Linears under peft keys
            # (``.base_layer.``/``lora_A``/``lora_B``); rebuild the adapted
            # graph before loading so those keys line up.
            from ...training.lora import (
                apply_lora_to_ec,
                module_has_lora,
                state_dict_has_lora,
            )

            if state_dict_has_lora(state_dict) and not module_has_lora(self.model):
                apply_lora_to_ec(self.model)

            from ...utils.input_channels import restore_channels

            restore_channels(self, loaded)
            missing, unexpected = self.model.load_state_dict(
                state_dict, strict=self._strict_loading()
            )
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys when loading EC weights: {sorted(unexpected)[:10]}"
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
                f"Failed to load EC weights from {model_path}: {e}"
            ) from e
