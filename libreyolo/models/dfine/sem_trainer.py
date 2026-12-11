"""D-FINE-seg semantic training through the shared semantic BaseTrainer path.

Recipe of ArgoHA/D-FINE-seg (Apache-2.0, commit 87169a0) for ``task:
sem_seg``, from ``dfine_seg/config/default.yaml``, ``dfine_seg/dl/train.py``,
``dfine_seg/model/dfine.py`` and ``dfine_seg/dl/dataset.py``:

- Loss: CE + soft Dice + 0.4 x aux CE, in float32 (``sem_loss.py``).
- Optimizer, ``optimizer="auto"``: upstream's default Muon path. The 2D
  attention and MLP matrices of the encoder train with Muon at 10x the base
  LR, every other group with Adan (betas 0.98, 0.92, 0.99) at 5x; sizes l and
  x keep the backbone on AdamW at its own LR. ``optimizer="adamw"`` is
  upstream's ``use_muon: False`` path. Weight decay 1.25e-4, none on norms and
  on encoder/decoder biases.
- Schedule: OneCycle to a peak of twice the group LR, 10% warmup, cosine
  anneal, stepped after every optimizer step.
- Base LR per size (n 8e-4, s 2.5e-4, m 1.5e-4, l 1.6e-4, x 2e-4), backbone
  LR for l (1e-5) and x (2e-6); EMA 0.9998 with a 2000-step ramp; gradient
  clipping at 0.1; bfloat16 AMP; 55 epochs; AutoBatch (``batch=-1``).
- Augmentation: the image is stretched to the canvas (``keep_ratio: False``),
  horizontal flip p=0.3, rotation up to 10 degrees with p=0.05.

Deviations, each forced by the LibreYOLO training stack or by provenance:

- Mosaic is not ported: its affine warp (``dfine_seg/dl/utils.py``
  ``get_transform_matrix``) descends from YOLOv5's ``random_perspective``.
  Upstream's own "mosaic alternative" (``dataset.py``, ``scale_jitter``)
  replaces it: random rescale, pad at a random position, random crop. It runs
  at the mosaic's scale range (0.5 to 1.5) and probability (0.5) and stops
  for the last ``no_aug_epochs`` (5) epochs, as the mosaic does.
- The rare photometric augmentations (brightness, gamma, blur, noise and
  grayscale at p 0.01 to 0.02) are not ported. ``hsv_prob`` maps upstream's
  ``augs.photometric`` HSV jitter (YOLO gains), off by default in both.
- The backbone stem trains (upstream ``freeze_at: -1``); LibreYOLO's D-FINE
  configs freeze it for detection.
"""

from __future__ import annotations

import contextlib
import logging
import math
import random
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ...data.augment.color import augment_hsv
from ...data.semantic_dataset import _PAD_COLOR, SemanticDataset
from ...training.config import DFINEConfig, TrainConfig
from ...training.distributed import is_main_process, unwrap_model
from ...training.optim import build_optimizer
from ...training.scheduler import BaseScheduler, FlatCosineScheduler
from ...training.trainer import BaseTrainer
from ...utils.image_size import imgsz_to_hw
from ...utils.serialization import load_untrusted_torch_file
from ..base.semantic_validation_loss import SemanticValidationLossMixin
from .sem_loss import IGNORE_INDEX, DFINESemLoss

logger = logging.getLogger(__name__)

# Upstream ``train.lrs``: (backbone_lr, base_lr) per size.
SEM_LRS: dict[str, tuple[float, float]] = {
    "n": (4e-4, 8e-4),
    "s": (6e-5, 2.5e-4),
    "m": (2e-5, 1.5e-4),
    "l": (1e-5, 1.6e-4),
    "x": (2e-6, 2e-4),
}
# Upstream ``respect_backbone_lr``: only these sizes keep the backbone LR. On
# the others the scheduler gives the backbone groups the base peak.
RESPECT_BACKBONE_LR_SIZES = ("l", "x")

ADAMW_BETAS = (0.9, 0.999)
ADAN_BETAS = (0.98, 0.92, 0.99)
ADAN_LR_MULT = 5.0  # train.adan_lr_mult
MUON_LR_MULT = 10.0  # muon_lr = base_lr * 10
MUON_MOMENTUM = 0.95
# Encoder/decoder weight matrices routed to Muon (upstream MUON_TOKENS).
MUON_TOKENS = ("self_attn", "cross_attn", "linear1", "linear2", "gateway.gate")

# OneCycleLR: max_lr = 2 * group LR, pct_start 0.1, torch's div factors.
PEAK_LR_MULT = 2.0
ONECYCLE_PCT_START = 0.1
ONECYCLE_DIV_FACTOR = 25.0
ONECYCLE_FINAL_DIV_FACTOR = 1e4

ROTATION_PROB = 0.05  # train.augs.rotation_p
SCALE_JITTER = (0.5, 1.5)  # train.mosaic_augs.mosaic_scale
SCALE_JITTER_PROB = 0.5  # sem_seg mosaic_prob

SCHEDULERS = ("onecycle", "flat_cosine")
OPTIMIZERS = ("auto", "adamw")


@dataclass(kw_only=True)
class DFINESemConfig(DFINEConfig):
    """D-FINE-seg semantic recipe. ``None`` fields resolve per size."""

    optimizer: str = "auto"
    lr0: float | None = None
    # None keeps upstream's behavior: l and x train the backbone at
    # backbone_lr / base_lr, the other sizes at the base LR. A value applies
    # to every size and keeps the backbone on AdamW, as upstream does on l/x.
    backbone_lr_mult: float | None = None
    weight_decay: float = 1.25e-4
    scheduler: str = "onecycle"
    # onecycle: the warmup fraction is warmup_epochs / epochs (default 0.1);
    # warmup_lr_start sets the start LR (default peak / 25) and min_lr_ratio
    # the final LR over the peak (default 1 / (25 * 1e4)). flat_cosine uses
    # them as in DFINEConfig (defaults 2, 1e-6, 0.05).
    warmup_epochs: float | None = None
    warmup_lr_start: float | None = None
    min_lr_ratio: float | None = None
    epochs: int = 55
    batch: int = -1
    # The training input; train_semantic passes the whole model canvas
    # unless imgsz is set. An int trains square crops at native scale.
    imgsz: int = 1024
    no_aug_epochs: int = 5
    flip_prob: float = 0.3
    degrees: float = 10.0
    hsv_prob: float = 0.0
    mosaic_prob: float = 0.0
    mixup_prob: float = 0.0
    multi_scale: bool = False
    ema: bool = True
    ema_decay: float = 0.9998
    clip_max_norm: float = 0.1
    amp: bool = True
    amp_dtype: str = "bfloat16"
    eval_interval: int = 1
    name: str = "dfine_sem_exp"

    def __post_init__(self):
        super().__post_init__()
        if self.size not in SEM_LRS:
            raise ValueError(f"Unknown D-FINE size: {self.size!r}")
        self.optimizer = str(self.optimizer).lower()
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(
                "D-FINE semantic training supports optimizer='auto' (upstream "
                f"Muon + Adan) or 'adamw', got {self.optimizer!r}"
            )
        if self.scheduler not in SCHEDULERS:
            raise ValueError(
                "D-FINE semantic training supports scheduler='onecycle' "
                f"(upstream) or 'flat_cosine', got {self.scheduler!r}"
            )
        if self.mosaic_prob or self.mixup_prob:
            raise ValueError(
                "D-FINE semantic training has no mosaic or mixup; upstream's "
                "scale jitter and crop replace the mosaic (see sem_trainer.py)"
            )
        if self.multi_scale:
            raise ValueError(
                "D-FINE semantic training has no multi-scale batches; upstream "
                "ignores multiscale for sem_seg too"
            )
        sides = self.imgsz if isinstance(self.imgsz, tuple) else (self.imgsz,)
        if any(int(side) < 64 or int(side) % 32 for side in sides):
            raise ValueError(
                "D-FINE semantic training imgsz is the training crop and must "
                f"be a multiple of 32 and at least 64, got {self.imgsz!r}"
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.no_aug_epochs < 0:
            raise ValueError(f"no_aug_epochs must be >= 0, got {self.no_aug_epochs}")
        if self.warmup_epochs is not None:
            # OneCycle's warmup is a fraction of the run; flat_cosine's
            # scheduler already caps a warmup longer than the run.
            upper = self.epochs if self.scheduler == "onecycle" else math.inf
            if not 0 <= float(self.warmup_epochs) <= upper:
                raise ValueError(
                    f"warmup_epochs must be in [0, {upper}] for scheduler="
                    f"{self.scheduler!r}, got {self.warmup_epochs}"
                )
        backbone_lr, base_lr = SEM_LRS[self.size]
        if self.lr0 is None:
            self.lr0 = base_lr
        if float(self.lr0) <= 0:
            raise ValueError(f"lr0 must be positive, got {self.lr0}")
        if self.backbone_lr_mult is None and self.size in RESPECT_BACKBONE_LR_SIZES:
            self.backbone_lr_mult = backbone_lr / base_lr
        if self.backbone_lr_mult is not None and float(self.backbone_lr_mult) < 0:
            raise ValueError(
                f"backbone_lr_mult must be >= 0, got {self.backbone_lr_mult}"
            )


# ---------------------------------------------------------------------------
# Muon with an auxiliary Adan / AdamW path
# ---------------------------------------------------------------------------
# Port of ``MuonWithAuxAdam`` from D-FINE-seg ``dfine_seg/model/muon.py``
# (Apache-2.0, commit 87169a0). Upstream adapts Muon from Keller Jordan's
# modded-nanogpt single-device reference (MIT, Copyright (c) 2024 Keller
# Jordan) and Adan from the sail-sg single-tensor reference (Apache-2.0,
# Copyright 2022 Garena Online Private Limited). See THIRD_PARTY_NOTICES.txt.


def _zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration: approximate orthogonalization, in bf16."""
    assert grad.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * gram @ gram
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x.to(grad.dtype)


def _muon_update(grad, momentum, beta=MUON_MOMENTUM, ns_steps=5):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta)  # Nesterov
    update = _zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, grad.size(0) / grad.size(1)) ** 0.5  # RMS to fan shape
    return update


def _adamw_update(grad, exp_avg, exp_avg_sq, step, betas, eps):
    exp_avg.lerp_(grad, 1 - betas[0])
    exp_avg_sq.lerp_(grad.square(), 1 - betas[1])
    bias1 = 1 - betas[0] ** step
    bias2 = 1 - betas[1] ** step
    return (exp_avg / bias1) / ((exp_avg_sq / bias2).sqrt() + eps)


def _adan_update(param, grad, state, betas, eps, lr, weight_decay):
    """Adan (Xie et al., arXiv:2208.06677) step on ``param``, in place.

    ``m`` is the gradient momentum, ``v`` the momentum of gradient differences
    and ``n`` the second moment of ``grad + b2 * diff``; weight decay is the
    decoupled proximal form. No global gradient clipping or restarts.
    """
    b1, b2, b3 = betas
    step = state["step"]
    m, v = state["exp_avg"], state["exp_avg_diff"]
    n, neg = state["exp_avg_sq"], state["neg_pre_grad"]
    neg.add_(grad)  # held -prev_grad, now grad - prev_grad (0 on step 1)
    m.mul_(b1).add_(grad, alpha=1 - b1)
    v.mul_(b2).add_(neg, alpha=1 - b2)
    neg.mul_(b2).add_(grad)  # grad + b2 * diff
    n.mul_(b3).addcmul_(neg, neg, value=1 - b3)
    denom = (n.sqrt() / (1 - b3**step) ** 0.5).add_(eps)
    param.addcdiv_(m, denom, value=-lr / (1 - b1**step))
    param.addcdiv_(v, denom, value=-lr * b2 / (1 - b2**step))
    param.div_(1 + lr * weight_decay)
    neg.zero_().add_(grad, alpha=-1.0)  # -grad for the next step


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Per group: ``use_muon`` runs Muon, ``aux_optimizer="adan"`` Adan, else AdamW.

    One optimizer drives every path, so the trainer's step, gradient clipping,
    AMP and LR scheduling stay unchanged. Groups may carry extra keys (such as
    ``lr_mult``); only ``lr``, ``weight_decay``, ``momentum``, ``betas`` and
    ``eps`` are read.
    """

    def __init__(self, param_groups):
        for group in param_groups:
            if group.get("use_muon"):
                group.setdefault("momentum", MUON_MOMENTUM)
            else:
                group.setdefault("betas", ADAMW_BETAS)
                group.setdefault("eps", 1e-8)
            group.setdefault("weight_decay", 0.0)
        super().__init__(param_groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, weight_decay = group["lr"], group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if group.get("use_muon"):
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(param)
                    update = _muon_update(
                        param.grad, state["momentum_buffer"], beta=group["momentum"]
                    )
                    param.mul_(1 - lr * weight_decay)
                    param.add_(update.reshape(param.shape), alpha=-lr)
                elif group.get("aux_optimizer") == "adan":
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)
                        state["exp_avg_diff"] = torch.zeros_like(param)
                        state["neg_pre_grad"] = -param.grad.clone()
                    state["step"] += 1
                    _adan_update(
                        param,
                        param.grad,
                        state,
                        group["betas"],
                        group["eps"],
                        lr,
                        weight_decay,
                    )
                else:
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)
                    state["step"] += 1
                    update = _adamw_update(
                        param.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        state["step"],
                        group["betas"],
                        group["eps"],
                    )
                    param.mul_(1 - lr * weight_decay)
                    param.add_(update, alpha=-lr)
        return loss


def _is_muon_param(name: str, param: torch.nn.Parameter) -> bool:
    return (
        param.ndim == 2
        and ("encoder" in name or "decoder" in name)
        and "mask" not in name
        and any(token in name for token in MUON_TOKENS)
    )


def param_group_name(name: str, param: torch.nn.Parameter, use_muon: bool) -> str:
    """Upstream ``build_optimizer`` grouping, by substring of the parameter name."""
    if "backbone" in name:
        return "backbone_norm" if ("norm" in name or "bn" in name) else "backbone"
    if ("encoder" in name or "decoder" in name) and (
        "norm" in name or "bn" in name or "bias" in name
    ):
        return "encdec_norm_bias"
    if use_muon and _is_muon_param(name, param):
        return "muon"
    return "rest"


_GROUP_ORDER = ("backbone", "backbone_norm", "encdec_norm_bias", "rest", "muon")
_NO_DECAY_GROUPS = ("backbone_norm", "encdec_norm_bias")


class OneCycleScheduler(BaseScheduler):
    """``torch.optim.lr_scheduler.OneCycleLR`` in closed form.

    Two phases with cosine annealing and no momentum cycling, as upstream
    builds it (``cycle_momentum=False``): from ``initial_lr`` up to ``lr`` over
    the first ``pct_start`` of the steps, then down to ``min_lr``. ``lr`` is
    the peak for groups with ``lr_mult`` 1; the trainer scales the rest.
    Steps past the end hold the last LR (torch raises there instead).
    """

    def __init__(
        self,
        lr: float,
        iters_per_epoch: int,
        total_epochs: int,
        pct_start: float = ONECYCLE_PCT_START,
        initial_lr: float | None = None,
        min_lr: float | None = None,
    ):
        super().__init__(lr, iters_per_epoch, total_epochs)
        self.initial_lr = lr / ONECYCLE_DIV_FACTOR if initial_lr is None else initial_lr
        self.min_lr = (
            self.initial_lr / ONECYCLE_FINAL_DIV_FACTOR if min_lr is None else min_lr
        )
        self.phases = (
            (float(pct_start * self.total_iters) - 1, self.initial_lr, self.lr),
            (float(self.total_iters) - 1, self.lr, self.min_lr),
        )

    def update_lr(self, iters: int) -> float:
        step = min(int(iters), self.total_iters)
        start_step = 0.0
        for index, (end_step, start_lr, end_lr) in enumerate(self.phases):
            if step <= end_step or index == len(self.phases) - 1:
                span = end_step - start_step
                # torch divides by zero here (pct_start * steps == 1).
                pct = (step - start_step) / span if span else 1.0
                cos_out = math.cos(math.pi * pct) + 1
                return end_lr + (start_lr - end_lr) / 2.0 * cos_out
            start_step = end_step
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------
# Training sampler
# ---------------------------------------------------------------------------


def _resize_pair(img: np.ndarray, mask: np.ndarray, height: int, width: int):
    """OpenCV linear image and nearest mask resize.

    Upstream's albumentations pipeline resizes with OpenCV, and so does the
    D-FINE-seg predict path (``LibreDFINE.CV2_RESIZE_TASKS``).
    """
    if img.shape[:2] == (height, width):
        return img, mask
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(
        mask.astype(np.int32), (width, height), interpolation=cv2.INTER_NEAREST
    ).astype(np.int64)
    return img, mask


def _rotate_pair(img: np.ndarray, mask: np.ndarray, angle: float, ignore_index: int):
    """Rotate about the center at the same size (``A.Rotate``), corners grey/ignore."""
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1.0)
    img = cv2.warpAffine(
        img,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(_PAD_COLOR,) * 3,
    )
    mask = cv2.warpAffine(
        mask.astype(np.int32),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(ignore_index),
    ).astype(np.int64)
    return img, mask


def _pad_and_random_crop(
    img: np.ndarray, mask: np.ndarray, crop_h: int, crop_w: int, ignore_index: int
):
    """Pad to the crop at a random position (grey / ignore), then random-crop it.

    Upstream's ``PadIfNeeded(position="random")`` + ``RandomCrop``.
    """
    height, width = img.shape[:2]
    pad_h, pad_w = max(0, crop_h - height), max(0, crop_w - width)
    if pad_h or pad_w:
        top, left = random.randint(0, pad_h), random.randint(0, pad_w)
        pads = ((top, pad_h - top), (left, pad_w - left))
        img = np.pad(img, pads + ((0, 0),), constant_values=_PAD_COLOR)
        mask = np.pad(mask, pads, constant_values=ignore_index)
        height, width = img.shape[:2]
    top = random.randint(0, height - crop_h)
    left = random.randint(0, width - crop_w)
    return (
        img[top : top + crop_h, left : left + crop_w],
        mask[top : top + crop_h, left : left + crop_w],
    )


class DFINESemTrainDataset(SemanticDataset):
    """Training samples of the D-FINE-seg sem_seg recipe.

    Per sample, in upstream's order: optional photometric jitter, horizontal
    and vertical flips and the rare rotation at source resolution; the stretch
    to the canvas (``resize_hw``); with probability ``jitter_prob`` a random
    rescale in ``scale_jitter``; then a pad at a random position and a random
    ``imgsz`` crop. A crop equal to the canvas without rescale is the whole
    stretched frame, upstream's plain training sample.
    """

    def __init__(
        self,
        data_config: dict,
        *,
        imgsz,
        resize_hw: tuple[int, int],
        scale_jitter: tuple[float, float] = SCALE_JITTER,
        jitter_prob: float = SCALE_JITTER_PROB,
        flip_prob: float = 0.3,
        flipud_prob: float = 0.0,
        degrees: float = 10.0,
        rotation_prob: float = ROTATION_PROB,
        hsv_prob: float = 0.0,
        photometric=None,
    ):
        super().__init__(
            data_config,
            split="train",
            imgsz=imgsz,
            augment=True,
            resize_mode="stretch",
            scale_jitter=tuple(scale_jitter),
            hsv_prob=hsv_prob,
            photometric=photometric,
        )
        self.resize_h, self.resize_w = (int(v) for v in resize_hw)
        self.jitter_prob = float(jitter_prob)
        self.flip_prob = float(flip_prob)
        self.flipud_prob = float(flipud_prob)
        self.degrees = float(degrees)
        self.rotation_prob = float(rotation_prob)

    def close_strong_aug(self) -> None:
        """Stop the scale jitter for the final epochs, as upstream closes mosaic."""
        self.jitter_prob = 0.0

    def __getitem__(self, index: int):
        img_path = self.img_files[index]
        with Image.open(img_path) as img_pil:
            img = np.array(img_pil.convert("RGB"))
        orig_shape = img.shape[:2]
        mask = self._load_target_mask(index, orig_shape)

        if self.photometric is not None:
            img = np.ascontiguousarray(self.photometric(img))
        elif self.hsv_prob and random.random() < self.hsv_prob:
            # augment_hsv takes BGR; the mask is never passed in.
            img_bgr = np.ascontiguousarray(img[..., ::-1])
            augment_hsv(img_bgr)
            img = np.ascontiguousarray(img_bgr[..., ::-1])
        if self.flip_prob and random.random() < self.flip_prob:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if self.flipud_prob and random.random() < self.flipud_prob:
            img = np.ascontiguousarray(img[::-1])
            mask = np.ascontiguousarray(mask[::-1])
        if self.degrees and random.random() < self.rotation_prob:
            angle = random.uniform(-self.degrees, self.degrees)
            img, mask = _rotate_pair(img, mask, angle, self.ignore_index)

        img, mask = _resize_pair(img, mask, self.resize_h, self.resize_w)
        scale = 1.0
        if self.jitter_prob and random.random() < self.jitter_prob:
            scale = random.uniform(*self.scale_jitter)
            img, mask = _resize_pair(
                img,
                mask,
                max(1, int(self.resize_h * scale)),
                max(1, int(self.resize_w * scale)),
            )
        img, mask = _pad_and_random_crop(
            img, mask, self.canvas_h, self.canvas_w, self.ignore_index
        )

        img_tensor = (
            torch.from_numpy(np.ascontiguousarray(img))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
        )
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).long()
        img_info = {
            "orig_shape": (int(orig_shape[0]), int(orig_shape[1])),
            "ratio": float(scale),
            "pad": (0, 0),
            "resize_mode": self.resize_mode,
            "img_path": str(img_path),
        }
        return img_tensor, mask_tensor, img_info, index


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def default_train_imgsz(canvas) -> int | tuple[int, int]:
    """The training input upstream uses: the whole canvas."""
    height, width = imgsz_to_hw(canvas)
    return height if height == width else (height, width)


class DFINESemTrainer(SemanticValidationLossMixin, BaseTrainer):
    best_metric_key: str = "metrics/mIoU"

    @classmethod
    def _config_class(cls) -> type[TrainConfig]:
        return DFINESemConfig

    def get_model_family(self) -> str:
        return "dfine"

    def get_model_tag(self) -> str:
        return f"DFINE-{self.config.size}-sem"

    @property
    def effective_lr(self) -> float:
        # Upstream LRs are absolute, not scaled with the batch.
        return float(self.config.lr0)

    def _canvas_hw(self) -> tuple[int, int]:
        canvas = getattr(self.wrapper_model, "semantic_val_imgsz", None)
        return imgsz_to_hw(canvas if canvas else self.config.imgsz)

    def _use_muon(self) -> bool:
        return self.config.optimizer == "auto"

    # -- data -------------------------------------------------------------

    def create_transforms(self):
        raise NotImplementedError(
            "D-FINE semantic training builds its dataset in _setup_semantic_data."
        )

    def _setup_semantic_data(self):
        """Build the recipe's train loader (shared loader, family sampler)."""
        from torch.utils.data import DataLoader

        from ...data.semantic_dataset import (
            resolve_semantic_data,
            semantic_collate_fn,
        )

        if not self.config.data:
            raise ValueError("Semantic training requires data= (a dataset YAML).")
        data_config = resolve_semantic_data(
            self.config.data, allow_scripts=self.config.allow_download_scripts
        )
        wrapper = self.wrapper_model
        divisor = int(getattr(wrapper, "semantic_imgsz_divisor", None) or 32)
        crop = imgsz_to_hw(self.config.imgsz)
        canvas = self._canvas_hw()
        if any(side % divisor for side in crop + canvas):
            raise ValueError(
                f"D-FINE semantic training crop {crop} and canvas {canvas} "
                f"must be divisible by {divisor}."
            )
        scale_jitter = getattr(wrapper, "semantic_scale_jitter", None) or SCALE_JITTER
        train_dataset = DFINESemTrainDataset(
            data_config,
            imgsz=self.config.imgsz,
            resize_hw=canvas,
            scale_jitter=tuple(scale_jitter),
            jitter_prob=SCALE_JITTER_PROB,
            flip_prob=self.config.flip_prob,
            flipud_prob=self.config.flipud,
            degrees=self.config.degrees,
            rotation_prob=ROTATION_PROB,
            hsv_prob=self.config.hsv_prob,
            photometric=getattr(wrapper, "semantic_photometric", None),
        )
        self.ignore_index = train_dataset.ignore_index
        self._criterion = DFINESemLoss(ignore_index=self.ignore_index)

        num_classes = train_dataset.nc
        self.num_classes = num_classes
        self.config.num_classes = num_classes
        if wrapper is not None:
            if getattr(wrapper, "nb_classes", None) != num_classes and hasattr(
                wrapper, "_rebuild_for_new_classes"
            ):
                wrapper._rebuild_for_new_classes(num_classes)
                self.model = wrapper.model.to(self.device)
            wrapper.nb_classes = num_classes
            wrapper.names = dict(train_dataset.names)
        # After any class rebuild (it re-freezes the stem) and before the
        # freeze= config, which still applies on top.
        self._unfreeze_stem()

        per_rank_batch = max(1, self.config.batch // max(self.world_size, 1))
        sampler = None
        if self.is_distributed:
            from torch.utils.data.distributed import DistributedSampler

            sampler = DistributedSampler(
                train_dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=len(train_dataset) >= self.world_size,
            )
        visible_samples = len(sampler) if sampler is not None else len(train_dataset)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=per_rank_batch,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.config.workers,
            pin_memory=self.device.type == "cuda",
            collate_fn=semantic_collate_fn,
            drop_last=visible_samples >= per_rank_batch,
        )
        if is_main_process():
            logger.info(
                "Semantic dataset: %d images, %d classes; crop %s of the %s canvas",
                len(train_dataset),
                num_classes,
                crop,
                canvas,
            )
            logger.info(
                "Iterations per epoch: %d (batch_per_rank=%d, world_size=%d)",
                len(self.train_loader),
                per_rank_batch,
                self.world_size,
            )
        return train_dataset

    def _unfreeze_stem(self) -> None:
        """Train the backbone stem, as upstream's ``freeze_at: -1`` does."""
        for name, param in unwrap_model(self.model).named_parameters():
            if name.startswith("backbone.stem."):
                param.requires_grad_(True)

    # -- optimization ---------------------------------------------------------

    def _setup_optimizer(self) -> torch.optim.Optimizer:
        use_muon = self._use_muon()
        backbone_mult = self.config.backbone_lr_mult
        weight_decay = float(self.config.weight_decay)
        buckets: dict[str, list] = {key: [] for key in _GROUP_ORDER}
        for name, param in unwrap_model(self.model).named_parameters():
            if param.requires_grad:
                buckets[param_group_name(name, param, use_muon)].append(param)

        groups = []
        for key in _GROUP_ORDER:
            if not buckets[key]:
                continue
            group = {
                "params": buckets[key],
                "name": key,
                "weight_decay": 0.0 if key in _NO_DECAY_GROUPS else weight_decay,
            }
            own_backbone_lr = key.startswith("backbone") and backbone_mult is not None
            if not use_muon:
                group["lr_mult"] = float(backbone_mult) if own_backbone_lr else 1.0
            elif key == "muon":
                group.update(
                    use_muon=True, momentum=MUON_MOMENTUM, lr_mult=MUON_LR_MULT
                )
            elif own_backbone_lr:
                group.update(
                    use_muon=False,
                    betas=ADAMW_BETAS,
                    eps=1e-8,
                    lr_mult=float(backbone_mult),
                )
            else:
                group.update(
                    use_muon=False,
                    aux_optimizer="adan",
                    betas=ADAN_BETAS,
                    eps=1e-8,
                    lr_mult=ADAN_LR_MULT,
                )
            # The scheduler sets the real LR before the first step.
            group["lr"] = self.effective_lr * group["lr_mult"]
            groups.append(group)
        if not groups:
            raise ValueError("No trainable parameters remain for the D-FINE optimizer")
        if use_muon:
            return MuonWithAuxAdam(groups)
        return build_optimizer(torch.optim.AdamW, groups, betas=ADAMW_BETAS)

    def _scale_lr(self, base_lr: float, param_group: dict) -> float:
        return base_lr * float(param_group.get("lr_mult", 1.0))

    def create_scheduler(self, iters_per_epoch: int):
        config = self.config
        if config.scheduler == "flat_cosine":
            return FlatCosineScheduler(
                lr=self.effective_lr,
                iters_per_epoch=iters_per_epoch,
                total_epochs=config.epochs,
                warmup_epochs=2
                if config.warmup_epochs is None
                else config.warmup_epochs,
                warmup_lr_start=(
                    1e-6 if config.warmup_lr_start is None else config.warmup_lr_start
                ),
                no_aug_epochs=config.no_aug_epochs,
                min_lr_ratio=0.05
                if config.min_lr_ratio is None
                else config.min_lr_ratio,
            )
        peak = PEAK_LR_MULT * self.effective_lr
        pct_start = (
            ONECYCLE_PCT_START
            if config.warmup_epochs is None
            else float(config.warmup_epochs) / config.epochs
        )
        return OneCycleScheduler(
            peak,
            iters_per_epoch,
            config.epochs,
            pct_start=pct_start,
            initial_lr=config.warmup_lr_start,
            min_lr=None if config.min_lr_ratio is None else peak * config.min_lr_ratio,
        )

    # -- forward and loss --------------------------------------------------------

    @property
    def criterion(self) -> DFINESemLoss:
        cached = getattr(self, "_criterion", None)
        if cached is None:
            cached = self._criterion = DFINESemLoss(
                ignore_index=getattr(self, "ignore_index", IGNORE_INDEX)
            )
        return cached

    def _loss(self, outputs, targets) -> dict[str, torch.Tensor]:
        # Upstream scores the loss outside autocast (train.py training_forward).
        no_autocast = (
            torch.autocast(device_type="cuda", enabled=False)
            if targets.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with no_autocast:
            return self.criterion(outputs, targets)

    def on_forward(self, imgs, targets, polygons=None) -> dict:
        del polygons
        # self.model is the trainer-owned module (DDP-wrapped under multi-GPU).
        return self._loss(self.model(imgs), targets)

    def get_loss_components(self, outputs: dict) -> dict[str, float]:
        return {
            key: float(value.detach()) if torch.is_tensor(value) else float(value)
            for key, value in outputs.items()
            if key != "total_loss"
        }

    def validation_pixel_loss(self):
        return self.criterion.pixel_loss

    def autobatch_probe(self) -> dict:
        def step(images: torch.Tensor) -> torch.Tensor:
            target = torch.randint(
                0,
                max(1, int(self.config.num_classes)),
                (images.shape[0], images.shape[2], images.shape[3]),
                device=images.device,
            )
            return self._loss(self.model(images), target)["total_loss"]

        return {"imgsz": self.config.imgsz, "step": step}

    # -- checkpoints -----------------------------------------------------------

    def _checkpoint_extra_metadata(self) -> dict:
        # Semantic checkpoints keep the whole-frame canvas in imgsz / imgsz_h /
        # imgsz_w and the training crop in train_imgsz_h / train_imgsz_w.
        extra = dict(super()._checkpoint_extra_metadata())
        canvas_h, canvas_w = self._canvas_hw()
        train_h, train_w = imgsz_to_hw(self.config.imgsz)
        extra.update(
            imgsz=max(canvas_h, canvas_w),
            imgsz_h=canvas_h,
            imgsz_w=canvas_w,
            train_imgsz_h=train_h,
            train_imgsz_w=train_w,
        )
        return extra


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# Accepted besides the config fields: TrainConfig.from_kwargs reads ``val``.
_EXTRA_TRAIN_KEYS = frozenset({"val"})


def _restore_resume_canvas(model, checkpoint_path: str) -> None:
    """Validate a resumed run on the canvas it was trained on."""
    checkpoint = load_untrusted_torch_file(
        checkpoint_path, map_location="cpu", context="D-FINE semantic resume canvas"
    )
    if isinstance(checkpoint, dict):
        model._restore_checkpoint_input_size(checkpoint)


def train_semantic(
    model, *, data=None, resume=False, callbacks=None, loggers=None, **kwargs
):
    """Train a D-FINE semantic model on a dense-mask dataset YAML.

    ``None`` arguments take the recipe defaults (see ``DFINESemConfig``);
    ``imgsz`` defaults to the whole model canvas (``model.input_size``), as
    upstream trains. ``model.train(resume=...)`` restores the saved
    arguments before calling this (``RESUME_RESTORES_TRAIN_ARGS``).
    """
    # pretrained=False never gets here: the public train() wrapper rebuilds
    # the network from scratch and consumes it. True (the CLI default)
    # fine-tunes the loaded weights.
    pretrained = kwargs.pop("pretrained", None)
    if pretrained is not None and pretrained is not True:
        raise ValueError(
            "D-FINE semantic train() takes pretrained=True (fine-tune the loaded "
            f"weights) or pretrained=False (train from scratch), got {pretrained!r}. "
            "To start from other weights, load them as the model instead."
        )
    if not data:
        raise ValueError("D-FINE semantic training requires data= (a dataset YAML)")
    valid = {field.name for field in fields(DFINESemConfig)} | _EXTRA_TRAIN_KEYS
    unknown = sorted(
        key for key, value in kwargs.items() if key not in valid and value is not None
    )
    if unknown:
        raise TypeError(f"Unsupported D-FINE semantic training arguments: {unknown}")
    settings = {key: value for key, value in kwargs.items() if value is not None}
    if settings.get("device") == "":
        settings.pop("device")

    resume_path = model._resume_checkpoint(resume) if resume else None
    if resume_path:
        if not Path(resume_path).is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        _restore_resume_canvas(model, resume_path)
    if settings.get("imgsz") is None:
        settings["imgsz"] = default_train_imgsz(model.semantic_val_imgsz)

    # BaseTrainer seeds distributed runs only. Seed here, as the detection
    # path does, before the trainer rebuilds the head for the dataset.
    settings.setdefault("seed", DFINESemConfig.seed)
    model._seed_scratch_initialization(settings["seed"])
    trainer = DFINESemTrainer(
        model=model.model,
        wrapper_model=model,
        data=data,
        size=model.size,
        num_classes=model.nb_classes,
        resume=bool(resume_path),
        callbacks=callbacks,
        loggers=loggers,
        **settings,
    )
    if resume_path:
        trainer.setup()
        trainer.resume(resume_path)
    result = trainer.train()
    for key in ("best_checkpoint", "last_checkpoint"):
        path = result.get(key)
        if path and Path(path).exists():
            model.model_path = str(path)
            model._load_weights(str(path))
            break
    model.model.to(model.device).eval()
    return result


__all__ = [
    "DFINESemConfig",
    "DFINESemTrainDataset",
    "DFINESemTrainer",
    "MuonWithAuxAdam",
    "OneCycleScheduler",
    "default_train_imgsz",
    "train_semantic",
]
