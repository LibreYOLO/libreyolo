"""LibreYOLO26 trainers for the five tasks."""

from __future__ import annotations

import logging

import torch

from ...training.classification import classification_loss
from ...training.distributed import barrier, is_main_process, unwrap_model
from ...training.optim import build_optimizer
from ...training.scheduler import CosineAnnealingScheduler
from ...training.trainer import BaseTrainer
from ..base.classify_validation_loss import ClassifyValidationLossMixin
from ..yolonas.pose_trainer import YOLONASPoseTrainer
from .config import CONFIGS
from .loss import DetectionLoss, SegmentationLoss, Targets
from .obb_loss import OBBLoss
from .optim import MuAdamW, parameter_groups
from .pose_loss import PoseLoss, PoseTargets
from .transforms import ColorTransform, Mosaic, OBBDataset, OBBTransform

logger = logging.getLogger(__name__)


class LibreYOLO26Trainer(BaseTrainer):
    """Detection, and what all tasks share."""

    artifact_model_families = ("libreyolo26",)
    task = "detect"
    losses: tuple[str, ...] = ("box", "cls", "l1")

    @classmethod
    def _config_class(cls):
        return CONFIGS[cls.task]

    def get_model_family(self) -> str:
        return "libreyolo26"

    def get_model_tag(self) -> str:
        return f"LibreYOLO26{self.config.size}-{self.task}"

    def create_transforms(self):
        transform = ColorTransform(
            max_labels=self.config.max_labels,
            flip_prob=self.config.flip_prob,
            hsv_prob=self.config.hsv_prob,
            flipud=self.config.flipud,
            letterbox_pad="center",
            mask_downsample_ratio=2,
        )
        return transform, Mosaic

    def create_scheduler(self, iters_per_epoch: int):
        if self.config.scheduler not in ("cos", "yoloxwarmcos"):
            logger.warning("LibreYOLO26 trains with a cosine schedule and ignores scheduler=%r.", self.config.scheduler)
        if self.config.ema_tau is None:
            self.config.ema_tau = min(2000, max(50, round(0.15 * iters_per_epoch * self.config.epochs)))
        return CosineAnnealingScheduler(
            lr=self.effective_lr,
            iters_per_epoch=iters_per_epoch,
            total_epochs=self.config.epochs,
            warmup_epochs=self.config.warmup_epochs,
            warmup_lr_start=self.config.warmup_lr_start,
            min_lr_ratio=self.config.min_lr_ratio,
        )

    def get_freeze_groups(self):
        model = self.model
        return [(name, getattr(model, name)) for name in ("backbone", "neck", "head") if hasattr(model, name)]

    def _dataloader_options(self):
        # Starting workers takes seconds on Windows and macOS, so they stay between epochs
        return {"persistent_workers": True}

    def _setup_optimizer(self):
        # Here and not earlier, because a new number of classes may have replaced the model
        backbone = getattr(self.model.backbone, "net", self.model.backbone)
        backbone.set_drop_path(self.config.drop_path)
        factors = {"backbone.": self.config.backbone_lr_mult, "neck.": self.config.neck_lr_mult}
        name = self.config.optimizer
        if name not in ("muadamw", "adamw", "sgd", "adam"):
            raise ValueError(f"Unknown optimizer: {name}")
        groups = parameter_groups(
            self.model, self.effective_lr, self.config.weight_decay, factors, muon=name == "muadamw"
        )
        if not groups:
            raise ValueError("No trainable parameters remain after layer freezing; reduce the freeze value.")
        if name == "sgd":
            sgd = {"momentum": self.config.momentum, "nesterov": self.config.nesterov}
            return build_optimizer(torch.optim.SGD, groups, lr=self.effective_lr, **sgd)
        if name == "adam":
            return build_optimizer(torch.optim.Adam, groups, lr=self.effective_lr)
        return MuAdamW(groups, lr=self.effective_lr)

    def _scale_lr(self, base_lr: float, param_group: dict) -> float:
        return base_lr * param_group.get("lr_mult", 1.0)

    def on_setup(self):
        self.loss_fn = self.build_loss()

    def build_loss(self):
        return DetectionLoss(self.model.head.strides)

    def validate_validation_loss_config(self) -> None:
        if self.config.val_loss and self.wrapper_model.task != "detect":
            raise ValueError("val_loss=True currently supports libreyolo26 detection only, and classification")

    def build_validation_loss_adapter(self, model):
        from .validation_loss import DetectionValidationLoss

        return DetectionValidationLoss(model.head.strides, self.config.num_classes, self.config.max_labels)

    def compute_loss(self, raw, imgs, targets, masks) -> dict:
        return self.loss_fn(raw, Targets.from_batch(targets, *imgs.shape[-2:]))

    def on_forward(self, imgs, targets, polygons=None) -> dict:
        parts = self.compute_loss(self.model(imgs), imgs, targets, polygons)
        return {"total_loss": sum(parts.values()), **{name: part.detach() for name, part in parts.items()}}

    def get_loss_components(self, outputs) -> dict[str, float]:
        values = torch.stack([outputs[name].float() for name in self.losses]).tolist()
        return dict(zip(self.losses, values))


class LibreYOLO26SegmentTrainer(LibreYOLO26Trainer):
    task = "segment"
    losses = ("box", "cls", "l1", "mask", "quality", "semantic")
    best_metric_key = "metrics/mAP50-95(M)"

    def build_loss(self):
        return SegmentationLoss(self.model.head.strides)

    def compute_loss(self, raw, imgs, targets, masks):
        height, width = imgs.shape[-2:]
        if not isinstance(masks, torch.Tensor):
            masks = imgs.new_zeros((len(imgs), 1, height // 2, width // 2), dtype=torch.uint8)
        return self.loss_fn(raw, Targets.from_batch(targets, height, width), masks.to(imgs.device, non_blocking=True))


class LibreYOLO26OBBTrainer(LibreYOLO26Trainer):
    task = "obb"
    losses = ("box", "cls", "quality")
    best_metric_key = "metrics/mAP50-95(OBB)"

    def create_transforms(self):
        config = self.config
        transform = OBBTransform(
            max_labels=config.max_labels,
            flip_prob=config.flip_prob,
            flipud=config.flipud,
            hsv_prob=config.hsv_prob,
            degrees=config.degrees,
            translate=config.translate,
            scale=config.mosaic_scale,
        )
        return transform, OBBDataset

    def build_loss(self):
        return OBBLoss(self.model.head.strides)

    def compute_loss(self, raw, imgs, targets, masks):
        return self.loss_fn(raw, targets)


class LibreYOLO26PoseTrainer(LibreYOLO26Trainer, YOLONASPoseTrainer):
    """Uses the shared keypoint data and validation of the YOLO-NAS trainer."""

    task = "pose"
    losses = ("box", "cls", "l1", "pose", "visible", "quality", "heatmap")
    best_metric_key = "metrics/keypoints_mAP50-95"

    def build_loss(self):
        self.val_loader = None
        return PoseLoss(self.model.head.strides, self._resolve_oks_sigmas()).to(self.device)

    def compute_loss(self, raw, imgs, targets, masks):
        head = getattr(self.model, "module", self.model).head
        return self.loss_fn(raw, PoseTargets.from_batch(targets), head.dcc)

    def on_forward(self, imgs, targets, polygons=None):
        # The shared keypoint data comes as BGR
        return super().on_forward(imgs.flip(1), targets)

    def _setup_data(self):
        return YOLONASPoseTrainer._setup_data(self)

    def _validate_epoch(self, epoch: int, *, save_plots: bool | None = None):
        metrics = None
        if is_main_process():
            model = self.ema_model.ema if self.ema_model else unwrap_model(self.model).eval()
            metrics = self._run_pose_metric_validation(model, epoch, save_plots=save_plots)
            self.model.train()
        barrier()
        if not metrics:
            return None
        score = metrics.get(self.best_metric_key, 0.0)
        return {
            "best_metric": score,
            "best_metric_key": self.best_metric_key,
            "mAP50": metrics.get("metrics/keypoints_mAP50"),
            "mAP50_95": score,
            "metrics": self._scalar_mapping(metrics),
        }


class LibreYOLO26ClassifyTrainer(ClassifyValidationLossMixin, LibreYOLO26Trainer):
    task = "classify"
    supports_class_weights = True
    losses = ("ce",)
    best_metric_key = "metrics/accuracy_top1"

    def create_transforms(self):
        return None, None

    def build_loss(self):
        return None

    def compute_loss(self, raw, imgs, targets, masks):
        return {"ce": classification_loss(raw, targets, getattr(self, "class_weights", None))}


TRAINERS = {
    trainer.task: trainer
    for trainer in (
        LibreYOLO26Trainer,
        LibreYOLO26SegmentTrainer,
        LibreYOLO26PoseTrainer,
        LibreYOLO26OBBTrainer,
        LibreYOLO26ClassifyTrainer,
    )
}
