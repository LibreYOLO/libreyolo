"""YOLOv9 pose-estimation trainer.

Like the YOLO-NAS pose trainer, this trainer owns its data pipeline: it
builds :class:`~libreyolo.data.YOLOPoseDataset` loaders directly (keypoint
padded ``(B, max_labels, 5 + 3K)`` targets) instead of the detection
mosaic path, and selects best.pt by keypoint OKS-AP. The network forward
and loss reuse the YOLO9 machinery: ``model(imgs, targets)`` runs the pose
loss inside the head (detect box/DFL/class terms + keypoint terms).
"""

from __future__ import annotations

import logging
import random
from typing import Dict, Type

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from ...data import (
    YOLOPoseDataset,
    default_oks_sigmas,
    get_img_files,
    img2label_paths,
    load_data_config,
    pose_collate_fn,
)
from ...training.config import TrainConfig, YOLO9PoseConfig
from ...training.trainer import BaseTrainer
from .trainer import YOLO9Trainer
from .pose_transforms import YOLO9PoseTrainTransform, YOLO9PoseValTransform

logger = logging.getLogger(__name__)


def _pose_worker_init_fn(worker_id: int) -> None:
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    seed = (torch.initial_seed() + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


class YOLO9PoseTrainer(YOLO9Trainer):
    """Trainer for YOLO9 pose (keypoint) models."""

    best_metric_key = "metrics/keypoints_mAP50-95"

    @classmethod
    def _config_class(cls) -> Type[TrainConfig]:
        return YOLO9PoseConfig

    def get_model_tag(self) -> str:
        return f"YOLOv9-Pose-{self.config.size}"

    @property
    def num_keypoints(self) -> int:
        return self.config.num_keypoints

    # create_transforms is abstract on BaseTrainer; the pose trainer overrides
    # _setup_data entirely, so this hook is never exercised.
    def create_transforms(self):
        return None, None

    def _resolve_oks_sigmas(self) -> list[float]:
        sigmas = self.config.oks_sigmas
        if sigmas is not None:
            if len(sigmas) != self.num_keypoints:
                raise ValueError(
                    f"oks_sigmas has {len(sigmas)} entries but the dataset has "
                    f"{self.num_keypoints} keypoints"
                )
            return [float(s) for s in sigmas]
        return default_oks_sigmas(self.num_keypoints)

    def on_setup(self):
        # The pose loss is built lazily inside the head; hand it the dataset's
        # OKS sigmas and drop any cached instance built before setup.
        self.model.head.pose_oks_sigmas = self._resolve_oks_sigmas()
        self.model.head._loss_fn = None
        self.val_loader = None

    def _build_dataset(self, img_files, label_files, preproc) -> YOLOPoseDataset:
        # Single-class pose is class-agnostic by contract (the loss trains
        # class 0 regardless of the label column); class ids are validated
        # only for multi-class pose.
        nc = self.config.num_classes
        return YOLOPoseDataset(
            img_files=img_files,
            num_keypoints=self.num_keypoints,
            label_files=label_files,
            img_size=self.input_size,
            preproc=preproc,
            keypoint_dim=self.config.keypoint_dim,
            num_classes=nc if nc and nc > 1 else None,
        )

    def _setup_data(self):
        if not self.config.data:
            raise ValueError("Pose training requires 'data' (a dataset yaml path)")

        cfg = load_data_config(
            self.config.data, allow_scripts=self.config.allow_download_scripts
        )
        self.num_classes = self.config.num_classes
        flip_idx = cfg.get("flip_idx")

        train_imgs = cfg.get("train_img_files")
        train_lbls = cfg.get("train_label_files")
        if not train_imgs:
            if not cfg.get("train"):
                raise FileNotFoundError("Dataset yaml has no 'train' split")
            train_imgs = get_img_files(cfg["train"])
            train_lbls = img2label_paths(train_imgs)
        if not train_imgs:
            raise FileNotFoundError("No training images found for pose training")

        train_tf = YOLO9PoseTrainTransform(
            self.num_keypoints,
            flip_idx=flip_idx,
            max_labels=getattr(self.config, "max_labels", 300),
            flip_prob=self.config.flip_prob,
            hsv_prob=self.config.hsv_prob,
            brightness_contrast_prob=self.config.brightness_contrast_prob,
            affine_prob=self.config.affine_prob,
            degrees=self.config.degrees,
            translate=self.config.translate,
            scale=self.config.pose_scale,
            affine_interpolation=self.config.affine_interpolation,
            letterbox_pad=self._resolved_letterbox_pad(),
        )
        train_ds = self._build_dataset(train_imgs, train_lbls, train_tf)
        # ``batch`` is the global batch under DDP. Each rank's loader is built
        # with ``batch // world_size`` over a DistributedSampler shard.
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

        visible_samples = len(train_sampler) if train_sampler is not None else len(train_ds)
        drop_last = visible_samples >= per_rank_batch
        loader_kwargs = {}
        if self.config.workers > 0:
            loader_kwargs.update(
                worker_init_fn=_pose_worker_init_fn,
                persistent_workers=self.config.persistent_workers,
                prefetch_factor=self.config.prefetch_factor,
            )
        self.train_loader = DataLoader(
            train_ds,
            batch_size=per_rank_batch,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=self.config.workers,
            pin_memory=self.config.pin_memory,
            drop_last=drop_last,
            collate_fn=pose_collate_fn,
            **loader_kwargs,
        )

        val_imgs = cfg.get("val_img_files")
        val_lbls = cfg.get("val_label_files")
        if not val_imgs and cfg.get("val"):
            try:
                val_imgs = get_img_files(cfg["val"])
                val_lbls = img2label_paths(val_imgs)
            except (FileNotFoundError, ValueError):
                val_imgs = None
        if val_imgs:
            val_ds = self._build_dataset(
                val_imgs,
                val_lbls,
                YOLO9PoseValTransform(
                    self.num_keypoints,
                    max_labels=getattr(self.config, "max_labels", 300),
                    letterbox_pad=self._resolved_letterbox_pad(),
                ),
            )
            self.val_loader = DataLoader(
                val_ds,
                batch_size=per_rank_batch,
                shuffle=False,
                num_workers=self.config.workers,
                pin_memory=self.config.pin_memory,
                drop_last=False,
                collate_fn=pose_collate_fn,
                **loader_kwargs,
            )
            logger.info("Validation dataset: %d images", len(val_ds))
        else:
            self.val_loader = None
            logger.warning(
                "No validation split found — best.pt cannot be selected by "
                "keypoint mAP for this run"
            )

        logger.info("Training dataset: %d images", len(train_ds))
        logger.info(
            "Iterations per epoch: %d (batch_per_rank=%d, world_size=%d)",
            len(self.train_loader),
            per_rank_batch,
            self.world_size,
        )
        return train_ds

    def get_loss_components(self, outputs: Dict) -> Dict[str, float]:
        keys = ("box", "cls", "dfl", "pose_reg", "pose_vis")
        return {k: outputs.get(k, 0.0) for k in keys}

    def _checkpoint_extra_metadata(self) -> Dict:
        extra = super()._checkpoint_extra_metadata()
        extra.update(
            {
                "num_keypoints": self.num_keypoints,
                "keypoint_dim": self.config.keypoint_dim,
                "oks_sigmas": self._resolve_oks_sigmas(),
            }
        )
        return extra

    def on_forward(self, imgs: torch.Tensor, targets: torch.Tensor, polygons=None) -> Dict:
        # The pose loss lives in the head (detect terms + keypoint terms).
        return self.model(imgs, targets=targets)

    def _validate_epoch(self, epoch: int, *, save_plots: bool | None = None):
        from ...training.distributed import barrier, is_main_process, unwrap_model

        if getattr(self, "val_loader", None) is None:
            if self.is_distributed:
                barrier()
            return None

        model = self.ema_model.ema if self.ema_model else unwrap_model(self.model)
        was_training = model.training
        model.eval()

        total_loss, num_batches = 0.0, 0
        pose_metrics = None
        try:
            # The val-loss pass runs on EVERY rank: the pose loss all-reduces
            # its normalizers (collectives), so a rank-0-only pass would pair
            # rank 0's all_reduce with the other ranks' barrier and deadlock.
            with torch.no_grad():
                for batch in self.val_loader:
                    imgs = batch[0].to(self.device, non_blocking=True)
                    targets = batch[1].to(self.device, non_blocking=True)
                    losses = model(imgs, targets=targets)
                    total_loss += float(losses["total_loss"].item())
                    num_batches += 1

            # Only rank 0 runs the file-writing pose mAP validator.
            if not self.is_distributed or is_main_process():
                pose_metrics = self._run_pose_metric_validation(
                    model, epoch, save_plots=save_plots
                )
        finally:
            if was_training:
                model.train()
            if self.is_distributed:
                barrier()

        if self.is_distributed and not is_main_process():
            return None

        avg_loss = total_loss / max(num_batches, 1)
        metrics = {"loss/val": avg_loss}
        if pose_metrics:
            metrics.update(self._scalar_mapping(pose_metrics))
            mAP50 = metrics.get("metrics/keypoints_mAP50")
            mAP50_95 = metrics.get("metrics/keypoints_mAP50-95")
            logger.info(
                "Validation - loss/val: %.4f, keypoints_mAP50: %.4f, "
                "keypoints_mAP50-95: %.4f",
                avg_loss,
                mAP50 if mAP50 is not None else 0.0,
                mAP50_95 if mAP50_95 is not None else 0.0,
            )
            return {
                "best_metric": mAP50_95 if mAP50_95 is not None else 0.0,
                "best_metric_key": self.best_metric_key,
                "mAP50": mAP50,
                "mAP50_95": mAP50_95,
                "metrics": metrics,
            }

        logger.info("Validation - loss/val: %.4f", avg_loss)
        return {
            "best_metric": -avg_loss,  # higher-is-better convention; lower loss wins
            "best_metric_key": "loss/val",
            "mAP50": None,
            "mAP50_95": None,
            "metrics": metrics,
        }

    def _run_pose_metric_validation(
        self,
        eval_model: torch.nn.Module,
        epoch: int,
        *,
        save_plots: bool | None = None,
    ) -> Dict[str, float] | None:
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
                oks_sigmas=self._resolve_oks_sigmas(),
                save_plots=val_save_plots,
                save_dir=str(self.save_dir / "val"),
            )

            original_model = self.wrapper_model.model
            self.wrapper_model.model = eval_model
            try:
                validator = PoseValidator(model=self.wrapper_model, config=val_config)
                return validator.run()
            finally:
                self.wrapper_model.model = original_model
        except Exception as exc:
            logger.error("Pose mAP validation failed at epoch %d: %s", epoch + 1, exc)
            return None
