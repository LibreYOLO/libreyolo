"""DFINEPoseTrainer: training for the D-FINE-seg keypoint (pose) head.

The keypoint losses, matching costs, loss weights and augmentation recipe are
ported from D-FINE-seg (https://github.com/ArgoHA/D-FINE-seg, Apache-2.0,
commit 87169a0): ``dfine_seg/model/configs.py`` (weights),
``dfine_seg/model/dfine_criterion.py`` / ``matcher.py`` (see ``loss.py`` and
``matcher.py`` here) and ``dfine_seg/dl/dataset.py`` (see
``pose_transforms.py``). Copyright (c) 2026 The D-FINE-seg Authors.
All Rights Reserved.

What this trainer adds to :class:`~.trainer.DFINETrainer`:

* data: :class:`~libreyolo.data.YOLOPoseDataset` (``kpt_shape``, ``flip_idx``
  from the data yaml) behind a keypoint mosaic with upstream's settings (see
  ``pose_transforms``) and upstream's per-sample transforms, collated by
  :func:`~libreyolo.data.pose_collate_fn` into a
  padded ``(B, max_labels, 5 + 3K)`` pixel slab;
* targets: ``on_forward`` turns the slab into D-FINE dicts with ``labels``,
  normalized ``cxcywh`` ``boxes`` and normalized ``kpts`` ``[n, K, 3]``,
  which also feed the decoder's keypoint denoising;
* criterion: the detection terms plus ``kpts`` (L1, OKS, presence, visibility
  when the labels carry it, decoder quality) on the main, aux, keypoint-aux and
  keypoint-denoising outputs, and the keypoint matching cost;
* validation: OKS keypoint mAP through :class:`PoseValidator`, which selects
  ``best.pt`` by ``metrics/keypoints_mAP50-95``;
* checkpoints: ``num_keypoints``, ``keypoint_dim`` and ``oks_sigmas``.

OKS sigmas: an explicit ``oks_sigmas`` (train argument or data yaml) is used
everywhere. Otherwise the loss and the matcher follow upstream (COCO sigmas
for 17 points, 0.07 per point else) while validation and the checkpoint use
the LibreYOLO task default (:func:`~libreyolo.data.default_oks_sigmas`), so
keypoint mAP stays comparable with the other pose families. Both agree for 17
points.

The optimizer, LR schedule and EMA stay the D-FINE detection recipe
(:class:`~libreyolo.training.config.DFINEConfig`); upstream's Muon/Adan
optimizers and OneCycle schedule are not ported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Type

import torch

from ...data import (
    YOLOPoseDataset,
    default_oks_sigmas,
    get_img_files,
    img2label_paths,
    load_data_config,
    pose_collate_fn,
)
from ...training.config import DFINEConfig, TrainConfig
from .loss import DFINECriterion
from .matcher import HungarianMatcher, resolve_kpt_sigmas
from .pose_transforms import (
    MAX_LABELS,
    MOSAIC_DEGREES,
    MOSAIC_PROB,
    MOSAIC_SCALE,
    MOSAIC_TRANSLATE,
    DFINEPoseMosaicDataset,
    DFINEPoseTrainTransform,
)
from .trainer import DFINETrainer

logger = logging.getLogger(__name__)

# Upstream base_cfg weights (dfine_seg/model/configs.py, DFINECriterion and matcher).
DETECT_MATCH_COSTS = {"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0}
KPT_MATCH_COSTS = {"cost_kpt_l1": 5.0, "cost_kpt_oks": 2.0}
DETECT_LOSS_WEIGHTS = {
    "loss_vfl": 1.0,
    "loss_bbox": 5.0,
    "loss_giou": 2.0,
    "loss_fgl": 0.15,
    "loss_ddf": 1.5,
}
KPT_LOSS_WEIGHTS = {
    "loss_kpt_l1": 10.0,
    "loss_kpt_oks": 4.0,
    "loss_kpt_presence": 1.0,
    "loss_kpt_visible": 1.0,
    "loss_kpt_nll": 0.0,
    "loss_kpt_quality": 1.0,
}


@dataclass(kw_only=True)
class DFINEPoseConfig(DFINEConfig):
    """D-FINE pose defaults: the detection recipe plus the keypoint layout.

    The augmentation defaults are upstream's ``task=kpts`` values: horizontal
    flip 0.3, mosaic 0.5 with a scale 0.5 to 1.5 and translate 0.2. Upstream's
    2 degree mosaic shear is not reproduced (see ``pose_transforms``), so
    ``shear`` keeps the detection default 0 and is unused. The pose loader has
    no multi-scale collate (upstream's keypoint multi-scale is off by default
    too).
    """

    num_classes: int = 1
    num_keypoints: int = 17
    keypoint_dim: int = 3
    oks_sigmas: Optional[List[float]] = None
    flip_idx: Optional[List[int]] = None

    flip_prob: float = 0.3
    mosaic_prob: float = MOSAIC_PROB
    mosaic_scale: Tuple[float, float] = MOSAIC_SCALE
    translate: float = MOSAIC_TRANSLATE
    degrees: float = MOSAIC_DEGREES
    multi_scale: bool = False


def prepare_pose_training(
    wrapper, data_config: Dict[str, Any], kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """Pose step of ``LibreDFINE.train``: fit the keypoint head to the data yaml.

    Reads ``kpt_shape`` (``[K, 2]`` or ``[K, 3]``), rebuilds the keypoint head
    when ``K`` differs from the model's (the rest of the weights are kept), and
    returns the trainer kwargs with ``num_keypoints`` and ``keypoint_dim`` set.
    An explicit ``flip_idx`` / ``oks_sigmas`` argument wins over the yaml's
    ``flip_idx`` / ``oks_sigmas``.
    """
    kpt_shape = data_config.get("kpt_shape")
    if not kpt_shape:
        raise ValueError(
            "D-FINE pose training requires 'kpt_shape: [num_keypoints, 2|3]' in "
            "the dataset yaml."
        )
    if (
        not isinstance(kpt_shape, (list, tuple))
        or len(kpt_shape) != 2
        or int(kpt_shape[0]) < 1
        or int(kpt_shape[1]) not in (2, 3)
    ):
        raise ValueError(
            f"kpt_shape must be [K, 2] or [K, 3] with K >= 1, got {kpt_shape!r}"
        )
    num_keypoints, keypoint_dim = int(kpt_shape[0]), int(kpt_shape[1])
    for key, value in (
        ("num_keypoints", num_keypoints),
        ("keypoint_dim", keypoint_dim),
    ):
        given = kwargs.get(key)
        if given is not None and int(given) != value:
            raise ValueError(
                f"{key}={given} contradicts kpt_shape {list(kpt_shape)} in the "
                "dataset yaml"
            )

    if num_keypoints != wrapper.num_keypoints:
        logger.info(
            "Rebuilding the D-FINE keypoint head for %d keypoints (was %d); the "
            "keypoint head starts from scratch, the rest keeps its weights.",
            num_keypoints,
            wrapper.num_keypoints,
        )
        wrapper._rebuild_for_num_keypoints(num_keypoints)

    out = dict(kwargs, num_keypoints=num_keypoints, keypoint_dim=keypoint_dim)
    if out.get("flip_idx") is None and data_config.get("flip_idx") is not None:
        out["flip_idx"] = [int(i) for i in data_config["flip_idx"]]
    if out.get("oks_sigmas") is None:
        sigmas = data_config.get("oks_sigmas", data_config.get("sigmas"))
        if sigmas is not None:
            out["oks_sigmas"] = [float(s) for s in sigmas]
    sigmas = out.get("oks_sigmas")
    if sigmas is not None and len(sigmas) != num_keypoints:
        raise ValueError(
            f"oks_sigmas has {len(sigmas)} values but kpt_shape declares "
            f"{num_keypoints} keypoints"
        )
    return out


class DFINEPoseTrainer(DFINETrainer):
    """Trainer for the D-FINE-seg keypoint head (``task='pose'``)."""

    best_metric_key = "metrics/keypoints_mAP50-95"

    @classmethod
    def _config_class(cls) -> Type[TrainConfig]:
        return DFINEPoseConfig

    def get_model_tag(self) -> str:
        return f"DFINE-Pose-{self.config.size}"

    @property
    def num_keypoints(self) -> int:
        return int(self.config.num_keypoints)

    # ------------------------------------------------------------------
    # Keypoint layout
    # ------------------------------------------------------------------

    def _loss_oks_sigmas(self) -> List[float]:
        """Sigmas of the OKS loss and matching cost (upstream resolution)."""
        return resolve_kpt_sigmas(self.num_keypoints, self.config.oks_sigmas)

    def _validation_oks_sigmas(self) -> List[float]:
        """Sigmas of keypoint mAP and the checkpoint (LibreYOLO task default)."""
        sigmas = self.config.oks_sigmas
        if sigmas is not None:
            if len(sigmas) != self.num_keypoints:
                raise ValueError(
                    f"oks_sigmas has {len(sigmas)} entries but the dataset has "
                    f"{self.num_keypoints} keypoints"
                )
            return [float(s) for s in sigmas]
        return default_oks_sigmas(self.num_keypoints)

    def _kpt_aspect(self) -> float:
        h, w = self.input_size
        return float(w) / float(h)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def on_setup(self):
        if getattr(self.config, "lora", False):
            # The keypoint head is new or freshly rebuilt in most runs; LoRA
            # would freeze its base weights.
            raise ValueError(
                "D-FINE pose training does not support lora=True yet. Use "
                "freeze='backbone' for parameter-efficient pose fine-tuning."
            )
        model_k = getattr(self.model, "num_kpts", None)
        if model_k is not None and int(model_k) != self.num_keypoints:
            raise ValueError(
                f"The model's keypoint head has {model_k} keypoints but the "
                f"dataset declares {self.num_keypoints}; train through "
                "LibreDFINE.train(), which rebuilds the head."
            )
        self.criterion = self.build_criterion()

    def build_criterion(self, *, distributed_normalize: bool = True):
        sigmas = self._loss_oks_sigmas()
        aspect = self._kpt_aspect()
        matcher = HungarianMatcher(
            weight_dict={**DETECT_MATCH_COSTS, **KPT_MATCH_COSTS},
            use_focal_loss=True,
            alpha=0.25,
            gamma=2.0,
            kpt_sigmas=sigmas,
            kpt_aspect=aspect,
        )
        return DFINECriterion(
            matcher=matcher,
            weight_dict={**DETECT_LOSS_WEIGHTS, **KPT_LOSS_WEIGHTS},
            losses=["vfl", "boxes", "local", "kpts"],
            alpha=0.75,
            gamma=2.0,
            num_classes=self.config.num_classes,
            reg_max=32,
            distributed_normalize=distributed_normalize,
            kpt_sigmas=sigmas,
            kpt_visibility=int(self.config.keypoint_dim) == 3,
            kpt_aspect=aspect,
        ).to(self.device)

    def create_transforms(self):
        return None, DFINEPoseMosaicDataset

    def _pose_flip_idx(self, data_cfg: Dict[str, Any]) -> Optional[List[int]]:
        flip_idx = self.config.flip_idx
        if flip_idx is None:
            flip_idx = data_cfg.get("flip_idx")
        if flip_idx is None and self.num_keypoints > 1 and self.config.flip_prob > 0:
            logger.warning(
                "D-FINE pose: the dataset yaml has no flip_idx, so horizontal "
                "flips are off (a flip without the left/right slot swap would "
                "corrupt the labels). Add flip_idx to the yaml to enable them."
            )
        return [int(i) for i in flip_idx] if flip_idx is not None else None

    def _setup_data(self):
        from torch.utils.data import DataLoader

        if not self.config.data:
            raise ValueError("D-FINE pose training requires 'data' (a dataset yaml)")
        if self.config.classes is not None:
            raise ValueError(
                "classes= is not supported for D-FINE pose training; filter the "
                "pose labels instead."
            )
        cfg = load_data_config(
            self.config.data,
            allow_scripts=self.config.allow_download_scripts,
            single_cls=self.config.single_cls,
        )
        nc = cfg.get("nc")
        if nc is None and cfg.get("names") is not None:
            nc = len(cfg["names"])
        self.num_classes = int(nc) if nc is not None else int(self.config.num_classes)

        train_imgs = cfg.get("train_img_files")
        train_lbls = cfg.get("train_label_files")
        if not train_imgs:
            if not cfg.get("train"):
                raise FileNotFoundError("Dataset yaml has no 'train' split")
            train_imgs = get_img_files(cfg["train"])
            train_lbls = img2label_paths(train_imgs)
        if not train_imgs:
            raise FileNotFoundError("No training images found for pose training")

        dataset = YOLOPoseDataset(
            img_files=train_imgs,
            num_keypoints=self.num_keypoints,
            label_files=train_lbls,
            img_size=self.input_size,
            preproc=None,
            keypoint_dim=int(self.config.keypoint_dim),
            num_classes=self.num_classes if self.num_classes > 1 else None,
        )
        transform = DFINEPoseTrainTransform(
            self.num_keypoints,
            flip_idx=self._pose_flip_idx(cfg),
            flip_prob=self.config.flip_prob,
            max_labels=MAX_LABELS,
        )
        _, wrapper_cls = self.create_transforms()
        train_ds = wrapper_cls(
            dataset,
            transform,
            mosaic_prob=self.config.mosaic_prob,
            mosaic_scale=self.config.mosaic_scale,
            translate=self.config.translate,
            degrees=self.config.degrees,
        )

        per_rank_batch = max(1, self.config.batch // max(self.world_size, 1))
        train_sampler = None
        if self.is_distributed:
            from torch.utils.data.distributed import DistributedSampler

            train_sampler = DistributedSampler(
                train_ds,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=len(train_ds) >= self.world_size,
            )
        visible = len(train_sampler) if train_sampler is not None else len(train_ds)
        self.train_loader = DataLoader(
            train_ds,
            batch_size=per_rank_batch,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=self.config.workers,
            pin_memory=self.device.type == "cuda",
            drop_last=visible >= per_rank_batch,
            collate_fn=pose_collate_fn,
        )

        val_imgs = cfg.get("val_img_files")
        if not val_imgs and cfg.get("val"):
            try:
                val_imgs = get_img_files(cfg["val"])
            except (FileNotFoundError, ValueError):
                val_imgs = None
        self._has_val_split = bool(val_imgs)
        if not self._has_val_split:
            logger.warning(
                "D-FINE pose: no validation split found; keypoint mAP is not "
                "computed, so no best.pt is written (last.pt holds the weights)."
            )

        logger.info(
            "D-FINE pose data: %d images, %d keypoints, flip_idx %s, mosaic_prob %.2f",
            len(train_ds),
            self.num_keypoints,
            "set" if transform.flip_idx is not None else "missing",
            self.config.mosaic_prob,
        )
        return train_ds

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _build_pose_targets(
        self, targets: torch.Tensor, imgs: torch.Tensor
    ) -> List[dict]:
        """``(B, max_labels, 5 + 3K)`` pixel slab to D-FINE keypoint target dicts."""
        h, w = imgs.shape[-2], imgs.shape[-1]
        k = self.num_keypoints
        scale = torch.tensor([w, h, w, h], device=targets.device, dtype=targets.dtype)
        single_class = int(self.config.num_classes) == 1
        out = []
        for t in targets:
            t = t[(t[:, 3] > 0) & (t[:, 4] > 0)]
            labels = t[:, 0].long()
            if single_class:
                labels = torch.zeros_like(labels)
            kpts = t[:, 5 : 5 + 3 * k].reshape(-1, k, 3).clone()
            kpts[..., 0] /= w
            kpts[..., 1] /= h
            kpts[..., :2] = kpts[..., :2].masked_fill(kpts[..., 2:] <= 0, 0.0)
            out.append(
                {
                    "labels": labels.to(self.device),
                    "boxes": (t[:, 1:5] / scale)
                    .clamp(0.0, 1.0)
                    .float()
                    .to(self.device),
                    "kpts": kpts.float().to(self.device),
                }
            )
        return out

    def on_forward(
        self, imgs: torch.Tensor, targets: torch.Tensor, polygons=None
    ) -> Dict:
        target_list = self._build_pose_targets(targets, imgs)
        outputs = self.model(imgs, targets=target_list)
        losses = self.criterion(outputs, target_list)
        result = {"total_loss": sum(losses.values())}
        result.update(losses)
        return result

    def get_loss_components(self, outputs: Dict) -> Dict[str, float]:
        def _sum_with_prefix(prefix: str) -> float:
            total = 0.0
            for key, value in outputs.items():
                if key == prefix or key.startswith(prefix + "_"):
                    total += (
                        value.item()
                        if isinstance(value, torch.Tensor)
                        else float(value)
                    )
            return total

        components = {
            name: _sum_with_prefix(f"loss_{name}")
            for name in ("vfl", "bbox", "giou", "fgl", "ddf")
        }
        components.update(
            {
                "kpt_l1": _sum_with_prefix("loss_kpt_l1"),
                "kpt_oks": _sum_with_prefix("loss_kpt_oks"),
                "kpt_presence": _sum_with_prefix("loss_kpt_presence"),
                "kpt_quality": _sum_with_prefix("loss_kpt_quality"),
            }
        )
        if int(self.config.keypoint_dim) == 3:
            components["kpt_visible"] = _sum_with_prefix("loss_kpt_visible")
        return components

    # ------------------------------------------------------------------
    # Validation and checkpoints
    # ------------------------------------------------------------------

    def _validate_epoch(self, epoch: int, *, save_plots: bool | None = None):
        from ...training.distributed import barrier, is_main_process, unwrap_model

        if self.is_distributed and not is_main_process():
            barrier()
            return None
        pose_metrics = None
        try:
            if getattr(self, "_has_val_split", False):
                model = (
                    self.ema_model.ema if self.ema_model else unwrap_model(self.model)
                )
                was_training = model.training
                model.eval()
                try:
                    pose_metrics = self._run_pose_metric_validation(
                        model, epoch, save_plots=save_plots
                    )
                finally:
                    if was_training:
                        model.train()
        finally:
            if self.is_distributed:
                barrier()

        if not pose_metrics:
            return None
        metrics = self._scalar_mapping(pose_metrics)
        map50 = metrics.get("metrics/keypoints_mAP50")
        map50_95 = metrics.get("metrics/keypoints_mAP50-95")
        logger.info(
            "Validation - keypoints_mAP50: %.4f, keypoints_mAP50-95: %.4f",
            map50 if map50 is not None else 0.0,
            map50_95 if map50_95 is not None else 0.0,
        )
        return {
            "best_metric": map50_95 if map50_95 is not None else 0.0,
            "best_metric_key": self.best_metric_key,
            "mAP50": map50,
            "mAP50_95": map50_95,
            "metrics": metrics,
        }

    def _run_pose_metric_validation(
        self, eval_model, epoch: int, *, save_plots: bool | None = None
    ):
        if self.wrapper_model is None:
            logger.warning("Skipping pose mAP validation: wrapper_model is missing")
            return None
        try:
            from libreyolo.validation import PoseValidator, ValidationConfig

            val_save_plots = (
                bool(save_plots)
                if save_plots is not None
                else bool(getattr(self.config, "save_plots", False))
                and self._is_final_epoch(epoch)
            )
            val_config = ValidationConfig(
                data=self.config.data,
                split="val",
                batch_size=max(1, self.config.batch // max(self.world_size, 1)),
                imgsz=self.config.imgsz,
                conf_thres=0.001,
                iou_thres=0.65,
                max_det=self.config.max_det,
                eval_max_det=self.config.eval_max_det,
                device=str(self.device),
                half=self.config.amp and self.device.type == "cuda",
                amp_dtype=self.config.amp_dtype,
                verbose=False,
                num_workers=self.config.workers,
                allow_download_scripts=self.config.allow_download_scripts,
                oks_sigmas=self._validation_oks_sigmas(),
                save_plots=val_save_plots,
                save_dir=self._validation_save_dir(),
            )
            original_model = self.wrapper_model.model
            self.wrapper_model.model = eval_model
            try:
                return PoseValidator(model=self.wrapper_model, config=val_config).run()
            finally:
                self.wrapper_model.model = original_model
        except Exception as exc:
            logger.error("Pose mAP validation failed at epoch %d: %s", epoch + 1, exc)
            return None

    def _checkpoint_extra_metadata(self) -> Dict[str, Any]:
        metadata = super()._checkpoint_extra_metadata()
        metadata.update(
            {
                "num_keypoints": self.num_keypoints,
                "keypoint_dim": int(self.config.keypoint_dim),
                "oks_sigmas": self._validation_oks_sigmas(),
            }
        )
        return metadata


__all__ = [
    "DFINEPoseConfig",
    "DFINEPoseTrainer",
    "prepare_pose_training",
]
