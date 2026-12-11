"""Top-level LibreDFINE model and per-size configuration table.

The size configs here are read directly from D-FINE's shipped YAMLs:
``configs/dfine/dfine_hgnetv2_{n,s,m,l,x}_coco.yml`` + the base include
``configs/dfine/include/dfine_hgnetv2.yml``.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from .backbone import HGNetv2
from .decoder import DFINETransformer, SemSegDecoder
from .encoder import HybridEncoder


# Per-size parameters. Fields map directly to D-FINE YAML knobs.
SIZE_CONFIGS: Dict[str, Dict] = {
    "n": {
        "backbone": "B0",
        "use_lab": True,
        "return_idx": (2, 3),
        "freeze_stem_only": True,
        "freeze_at": 0,
        "freeze_norm": False,
        # encoder
        "enc_in_channels": (512, 1024),
        "enc_feat_strides": (16, 32),
        "enc_hidden_dim": 128,
        "enc_dim_feedforward": 512,
        "enc_expansion": 0.34,
        "enc_depth_mult": 0.5,
        "enc_use_encoder_idx": (1,),
        # decoder
        "dec_feat_channels": (128, 128),
        "dec_feat_strides": (16, 32),
        "dec_hidden_dim": 128,
        "dec_dim_feedforward": 512,
        "dec_num_levels": 2,
        "dec_num_layers": 3,
        "dec_num_points": (6, 6),
        "dec_eval_idx": -1,
        "reg_scale": 4.0,
        "mask_dim": 128,
    },
    "s": {
        "backbone": "B0",
        "use_lab": True,
        "return_idx": (1, 2, 3),
        "freeze_stem_only": True,
        "freeze_at": 0,
        "freeze_norm": False,
        "enc_in_channels": (256, 512, 1024),
        "enc_feat_strides": (8, 16, 32),
        "enc_hidden_dim": 256,
        "enc_dim_feedforward": 1024,
        "enc_expansion": 0.5,
        "enc_depth_mult": 0.34,
        "enc_use_encoder_idx": (2,),
        "dec_feat_channels": (256, 256, 256),
        "dec_feat_strides": (8, 16, 32),
        "dec_hidden_dim": 256,
        "dec_dim_feedforward": 1024,
        "dec_num_levels": 3,
        "dec_num_layers": 3,
        "dec_num_points": (3, 6, 3),
        "dec_eval_idx": -1,
        "reg_scale": 4.0,
        "mask_dim": 256,
    },
    "m": {
        "backbone": "B2",
        "use_lab": True,
        "return_idx": (1, 2, 3),
        "freeze_stem_only": True,
        "freeze_at": 0,
        "freeze_norm": False,
        "enc_in_channels": (384, 768, 1536),
        "enc_feat_strides": (8, 16, 32),
        "enc_hidden_dim": 256,
        "enc_dim_feedforward": 1024,
        "enc_expansion": 1.0,
        "enc_depth_mult": 0.67,
        "enc_use_encoder_idx": (2,),
        "dec_feat_channels": (256, 256, 256),
        "dec_feat_strides": (8, 16, 32),
        "dec_hidden_dim": 256,
        "dec_dim_feedforward": 1024,
        "dec_num_levels": 3,
        "dec_num_layers": 4,
        "dec_num_points": (3, 6, 3),
        "dec_eval_idx": -1,
        "reg_scale": 4.0,
        "mask_dim": 256,
    },
    "l": {
        "backbone": "B4",
        "use_lab": False,
        "return_idx": (1, 2, 3),
        "freeze_stem_only": True,
        "freeze_at": 0,
        "freeze_norm": True,
        "enc_in_channels": (512, 1024, 2048),
        "enc_feat_strides": (8, 16, 32),
        "enc_hidden_dim": 256,
        "enc_dim_feedforward": 1024,
        "enc_expansion": 1.0,
        "enc_depth_mult": 1.0,
        "enc_use_encoder_idx": (2,),
        "dec_feat_channels": (256, 256, 256),
        "dec_feat_strides": (8, 16, 32),
        "dec_hidden_dim": 256,
        "dec_dim_feedforward": 1024,
        "dec_num_levels": 3,
        "dec_num_layers": 6,
        "dec_num_points": (3, 6, 3),
        "dec_eval_idx": -1,
        "reg_scale": 4.0,
        "mask_dim": 256,
    },
    "x": {
        "backbone": "B5",
        "use_lab": False,
        "return_idx": (1, 2, 3),
        "freeze_stem_only": True,
        "freeze_at": 0,
        "freeze_norm": True,
        "enc_in_channels": (512, 1024, 2048),
        "enc_feat_strides": (8, 16, 32),
        "enc_hidden_dim": 384,
        "enc_dim_feedforward": 2048,
        "enc_expansion": 1.0,
        "enc_depth_mult": 1.0,
        "enc_use_encoder_idx": (2,),
        # X overrides encoder hidden_dim to 384 while inheriting the decoder
        # hidden_dim=256 default from include/dfine_hgnetv2.yml. The decoder's
        # input_proj thus has 384->256 convs (unique to X).
        "dec_feat_channels": (384, 384, 384),
        "dec_feat_strides": (8, 16, 32),
        "dec_hidden_dim": 256,
        "dec_dim_feedforward": 1024,
        "dec_num_levels": 3,
        "dec_num_layers": 6,
        "dec_num_points": (3, 6, 3),
        "dec_eval_idx": -1,
        "reg_scale": 8.0,
        "mask_dim": 256,
    },
}


# D-FINE-seg keypoint head settings, identical for every size
# (dfine_seg/model/configs.py at commit 87169a0). ``kpt_dn_noise`` and
# ``kpt_dn_groups`` only act in training; ``kpt_rescore`` only in eval.
KPT_DECODER_DEFAULTS: Dict[str, float] = {
    "num_kpt_layers": 2,
    "num_kpt_queries": 50,
    "kpt_dn_noise": 0.1,
    "kpt_dn_groups": 1,
    "kpt_rescore": 0.5,
    "kpt_ref_scale": 0.25,
}


class LibreDFINEModel(nn.Module):
    """Backbone + hybrid encoder + D-FINE decoder, wired for inference.

    ``enable_mask_head`` adds the D-FINE-seg instance mask head,
    ``semantic=True`` replaces the DETR decoder with the dense D-FINE-seg
    ``SemSegDecoder`` and ``num_kpts > 0`` adds the D-FINE-seg keypoint head
    (``kpt_config`` overrides ``KPT_DECODER_DEFAULTS``). The semantic and
    keypoint variants use the row-major encoder position embedding they were
    trained with.
    """

    # Semantic label value excluded from losses and metrics (Cityscapes 255).
    IGNORE_INDEX = 255

    def __init__(
        self,
        config: str,
        nb_classes: int = 80,
        eval_spatial_size: tuple[int, int] | None = (640, 640),
        activation: str = "relu",
        enable_mask_head: bool = False,
        train_from_scratch: bool = False,
        semantic: bool = False,
        num_kpts: int = 0,
        kpt_config: Dict | None = None,
    ):
        super().__init__()
        if config not in SIZE_CONFIGS:
            raise ValueError(f"Unknown D-FINE size: {config!r}")
        if sum((bool(enable_mask_head), bool(semantic), int(num_kpts) > 0)) > 1:
            raise ValueError(
                "LibreDFINEModel takes one head: enable_mask_head, semantic or num_kpts"
            )
        cfg = SIZE_CONFIGS[config]
        self.config = config
        self.semantic = bool(semantic)
        self.num_kpts = int(num_kpts)

        return_idx = tuple(cfg["return_idx"])
        mask_low_level_ch = None
        if (enable_mask_head or semantic) and 8 not in cfg["enc_feat_strides"]:
            if 1 not in return_idx:
                return_idx = (1, *return_idx)
            mask_low_level_ch = HGNetv2.arch_configs[cfg["backbone"]]["stage_config"][
                "stage2"
            ][2]

        self.backbone = HGNetv2(
            name=cfg["backbone"],
            use_lab=cfg["use_lab"],
            return_idx=return_idx,
            freeze_stem_only=False if train_from_scratch else cfg["freeze_stem_only"],
            freeze_at=-1 if train_from_scratch else cfg["freeze_at"],
            freeze_norm=False if train_from_scratch else cfg["freeze_norm"],
            pretrained=False,
        )
        self.encoder = HybridEncoder(
            in_channels=cfg["enc_in_channels"],
            feat_strides=cfg["enc_feat_strides"],
            hidden_dim=cfg["enc_hidden_dim"],
            dim_feedforward=cfg["enc_dim_feedforward"],
            expansion=cfg["enc_expansion"],
            depth_mult=cfg["enc_depth_mult"],
            use_encoder_idx=cfg["enc_use_encoder_idx"],
            eval_spatial_size=eval_spatial_size,
            row_major_pos_embed=self.semantic or self.num_kpts > 0,
        )
        if self.semantic:
            self.decoder = SemSegDecoder(
                num_classes=nb_classes,
                feat_channels=cfg["dec_feat_channels"],
                mask_dim=cfg["mask_dim"],
                mask_low_level_ch=mask_low_level_ch,
            )
            return
        kpt_kwargs = {}
        if self.num_kpts:
            kpt_kwargs = {**KPT_DECODER_DEFAULTS, **(kpt_config or {}), "num_kpts": self.num_kpts}
        self.decoder = DFINETransformer(
            num_classes=nb_classes,
            hidden_dim=cfg["dec_hidden_dim"],
            feat_channels=cfg["dec_feat_channels"],
            feat_strides=cfg["dec_feat_strides"],
            num_levels=cfg["dec_num_levels"],
            num_points=cfg["dec_num_points"],
            num_layers=cfg["dec_num_layers"],
            dim_feedforward=cfg["dec_dim_feedforward"],
            eval_spatial_size=eval_spatial_size,
            eval_idx=cfg["dec_eval_idx"],
            reg_scale=cfg["reg_scale"],
            activation=activation,
            enable_mask_head=enable_mask_head,
            mask_dim=cfg["mask_dim"],
            mask_low_level_ch=mask_low_level_ch,
            **kpt_kwargs,
        )

    def forward(self, x: torch.Tensor, targets: List[dict] | None = None):
        feats = self.backbone(x)
        low_level_feat = None
        if len(feats) > len(self.encoder.in_channels):
            low_level_feat = feats[0]
            feats = feats[1:]
        feats = self.encoder(feats)
        return self.decoder(feats, targets=targets, low_level_feat=low_level_feat)

    def deploy(self):
        """Fuse BN into conv + strip non-eval decoder layers for export."""
        self.eval()
        for m in self.modules():
            if hasattr(m, "convert_to_deploy") and m is not self:
                m.convert_to_deploy()
        return self


class DFINEExportWrapper(nn.Module):
    """Tracing-friendly wrapper for ONNX/TorchScript export.

    The raw ``LibreDFINEModel`` returns a dict ``{"pred_logits", "pred_boxes"}``
    which `torch.onnx.export` cannot trace cleanly with named outputs. This
    wrapper deploys the model (BN fusion + prune non-eval layers) once and
    flattens the output to a tuple in declaration order.
    """

    def __init__(self, model: LibreDFINEModel):
        super().__init__()
        self.model = model
        # Idempotent if deploy() has already been called.
        self.model.deploy()

    def forward(self, x):
        out = self.model(x)
        if "semantic_logits" in out:
            return out["semantic_logits"]
        if "pred_masks" in out:
            return out["pred_logits"], out["pred_boxes"], out["pred_masks"]
        if "pred_kpts" in out:
            return out["pred_logits"], out["pred_boxes"], out["pred_kpts"]
        return out["pred_logits"], out["pred_boxes"]
