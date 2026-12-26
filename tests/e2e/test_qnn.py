"""Real Qualcomm QNN AOT compilation, QnnBackend reload, and multi-task parity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from PIL import Image

from libreyolo import LibreYOLO
from libreyolo.backends.qnn import QnnBackend, is_qnn_onnx_model

from .conftest import (
    match_detections,
    require_test_weights,
    requires_qnn,
)

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.export_backend,
    pytest.mark.extended_backend,
    pytest.mark.qnn,
]

# Parity coverage of tests that check several families in one function (not
# driven by a pytest.param list). Keys are (family, task); values are the
# (precision, target) pairs exercised. tests/unit/test_qnn_validation_coverage.py
# reads this together with every _FP16_* / _W8A16_* list below, and fails when
# libreyolo/export/support.py claims a validated QNN pair with no parity test.
_QNN_COMBINED_COVERAGE = {
    # test_qnn_fp16_point_edge_embed_gaze_parity
    ("fomo", "point"): {("fp16", "79"), ("w8a16", "79"), ("w8a16", "qcs6490")},
    ("teed", "edge"): {("fp16", "79"), ("w8a16", "79"), ("w8a16", "qcs6490")},
    # + test_qnn_w8a16_dexined_edge_parity
    ("dexined", "edge"): {("fp16", "79"), ("w8a16", "79")},
    ("dinov2", "embed"): {("fp16", "79"), ("w8a16", "79")},
    ("l2cs", "gaze"): {("fp16", "79"), ("w8a16", "79"), ("w8a16", "qcs6490")},
    # test_qnn_fp16_additional_dense_families_parity
    ("dinov2", "semantic"): {("fp16", "79")},
    ("eomt", "semantic"): {("fp16", "79")},
    ("lingbotvision", "semantic"): {("fp16", "79")},
    ("moge2", "normal"): {("fp16", "79")},
    ("depth_anything3", "depth"): {("fp16", "79")},
    # test_qnn_fp16_hrnet_crop_pose_parity / test_qnn_w8a16_hrnet_crop_pose_parity
    ("hrnet", "pose"): {("fp16", "79"), ("w8a16", "79"), ("w8a16", "qcs6490")},
    # test_qnn_w8a16_dinov2_classify_and_embed_parity
    ("dinov2", "classify"): {("w8a16", "79")},
}

_FP16_DETECTORS = [
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", 0.8, marks=pytest.mark.yolo9),
    pytest.param("yolo9_e2e", "t", "LibreYOLO9E2Et.pt", 0.8, marks=pytest.mark.yolo9_e2e),
    pytest.param("rfdetr", "n", "LibreRFDETRn.pt", 0.8, marks=pytest.mark.rfdetr),
    pytest.param("ec", "s", "LibreECs.pt", 0.8, marks=pytest.mark.ec),
    pytest.param("yolonas", "s", "LibreYOLONASs.pt", 0.8, marks=pytest.mark.yolonas),
    pytest.param("yolox", "n", "LibreYOLOXn.pt", 0.8, marks=pytest.mark.yolox),
    pytest.param("picodet", "s", "LibrePICODETs.pt", 0.8, marks=pytest.mark.picodet),
    pytest.param("deimv2", "pico", "LibreDEIMv2pico.pt", 0.8, marks=pytest.mark.deimv2),
    pytest.param("dfine", "n", "LibreDFINEn.pt", 0.8, marks=pytest.mark.dfine),
    pytest.param("ppyoloe", "s", "LibrePPYOLOEs.pt", 0.8, marks=pytest.mark.ppyoloe),
    pytest.param("rtmdet", "t", "LibreRTMDett.pt", 0.8, marks=pytest.mark.rtmdet),
    pytest.param("deim", "n", "LibreDEIMn.pt", 0.8, marks=pytest.mark.deim),
    pytest.param("rtdetr", "r18", "LibreRTDETRr18.pt", 0.8, marks=pytest.mark.rtdetr),
    pytest.param("rtdetrv2", "r18", "LibreRTDETRv2r18.pt", 0.8, marks=pytest.mark.rtdetrv2),
    pytest.param("rtdetrv4", "s", "LibreRTDETRv4s.pt", 0.8, marks=pytest.mark.rtdetrv4),
    pytest.param("lwdetr", "t", "LibreLWDETRt.pt", 0.8, marks=pytest.mark.lwdetr),
    pytest.param("efficientdet", "d0", "LibreEfficientDetd0.pt", 0.8, marks=pytest.mark.efficientdet),
    pytest.param("centernet", "resdcn18", "LibreCenterNetresdcn18.pt", 0.8, marks=pytest.mark.centernet),
    pytest.param("tinyformer", "s", "LibreTinyFormers.pt", 0.8, marks=pytest.mark.tinyformer),
    pytest.param("detr", "r50", "LibreDETRr50.pt", 0.8, marks=pytest.mark.detr),
    pytest.param("deformable_detr", "r50ss", "LibreDeformableDETRr50ss.pt", 0.8, marks=pytest.mark.deformable_detr),
    pytest.param("yolo7", "b", "LibreYOLO7b.pt", 0.75, marks=pytest.mark.yolo7),
    pytest.param("yolo2", "t", "LibreYOLO2t.pt", 0.8),
    pytest.param("yolo3", "t", "LibreYOLO3t.pt", 0.8),
    pytest.param("yolo4", "t", "LibreYOLO4t.pt", 0.8),
    pytest.param("yolo1", "b", "LibreYOLO1b.pt", 0.8),
    pytest.param("yolo9_p2", "s", "LibreYOLO9P2s-visdrone.pt", 0.8),
    pytest.param("ssd", "300", "LibreSSD300.pt", 0.8, marks=pytest.mark.ssd),
    pytest.param("retinanet", "r50", "LibreRetinaNetr50.pt", 0.8, marks=pytest.mark.retinanet),
    pytest.param("fcos", "r50", "LibreFCOSr50.pt", 0.8, marks=pytest.mark.fcos),
    pytest.param("loopdvr", "s", "LibreLoopDVRs.pt", 0.8, marks=pytest.mark.loopdvr),
    pytest.param("gtr", "s", "LibreGTRs.pt", 0.8, marks=pytest.mark.gtr),
]

_W8A16_DETECTORS = [
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", "79", 0.8, marks=pytest.mark.yolo9),
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", "qcs6490", 0.8, marks=pytest.mark.yolo9),
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", "68", 0.8, marks=pytest.mark.yolo9),
    pytest.param("yolo9_e2e", "t", "LibreYOLO9E2Et.pt", "79", 0.8, marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "t", "LibreYOLO9E2Et.pt", "qcs6490", 0.8, marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_p2", "s", "LibreYOLO9P2s-visdrone.pt", "79", 0.8),
    pytest.param("yolo9_p2", "s", "LibreYOLO9P2s-visdrone.pt", "qcs6490", 0.8),
    pytest.param("ppyoloe", "s", "LibrePPYOLOEs.pt", "79", 0.8, marks=pytest.mark.ppyoloe),
    pytest.param("ppyoloe", "s", "LibrePPYOLOEs.pt", "qcs6490", 0.8, marks=pytest.mark.ppyoloe),
    pytest.param("yolonas", "s", "LibreYOLONASs.pt", "79", 0.8, marks=pytest.mark.yolonas),
    pytest.param("yolonas", "s", "LibreYOLONASs.pt", "qcs6490", 0.8, marks=pytest.mark.yolonas),
    pytest.param("picodet", "s", "LibrePICODETs.pt", "79", 0.8, marks=pytest.mark.picodet),
    pytest.param("picodet", "s", "LibrePICODETs.pt", "qcs6490", 0.8, marks=pytest.mark.picodet),
    pytest.param("yolox", "n", "LibreYOLOXn.pt", "79", 0.8, marks=pytest.mark.yolox),
    # dog.jpg has 3 high-conf objects (all 3 match, IoU 0.96-0.99) plus 2 low-conf
    # duplicate detections (0.27/0.38) that drop below 0.25 under v68 W8A16.
    pytest.param("yolox", "n", "LibreYOLOXn.pt", "qcs6490", 0.6, marks=pytest.mark.yolox),
    pytest.param("yolo4", "t", "LibreYOLO4t.pt", "79", 0.8),
    pytest.param("yolo4", "t", "LibreYOLO4t.pt", "qcs6490", 0.8),
    pytest.param("yolo7", "b", "LibreYOLO7b.pt", "79", 0.75, marks=pytest.mark.yolo7),
    pytest.param("yolo7", "b", "LibreYOLO7b.pt", "qcs6490", 0.75, marks=pytest.mark.yolo7),
    pytest.param("ssd", "300", "LibreSSD300.pt", "79", 0.8, marks=pytest.mark.ssd),
    pytest.param("ssd", "300", "LibreSSD300.pt", "qcs6490", 0.8, marks=pytest.mark.ssd),
    pytest.param("centernet", "resdcn18", "LibreCenterNetresdcn18.pt", "79", 0.8, marks=pytest.mark.centernet),
    pytest.param("centernet", "resdcn18", "LibreCenterNetresdcn18.pt", "qcs6490", 0.8, marks=pytest.mark.centernet),
    pytest.param("lwdetr", "t", "LibreLWDETRt.pt", "79", 0.8, marks=pytest.mark.lwdetr),
    pytest.param("lwdetr", "t", "LibreLWDETRt.pt", "qcs6490", 0.8, marks=pytest.mark.lwdetr),
    pytest.param("retinanet", "r50", "LibreRetinaNetr50.pt", "79", 0.8, marks=pytest.mark.retinanet),
    pytest.param("retinanet", "r50", "LibreRetinaNetr50.pt", "qcs6490", 0.8, marks=pytest.mark.retinanet),
    pytest.param("fcos", "r50", "LibreFCOSr50.pt", "79", 0.8, marks=pytest.mark.fcos),
    pytest.param("fcos", "r50", "LibreFCOSr50.pt", "qcs6490", 0.8, marks=pytest.mark.fcos),
    # DETR-style families. RF-DETR relies on shared Concat qparams for its
    # layout chains. Pairs with no qcs6490 row are W8A16 on HTP v69+ only.
    pytest.param("rfdetr", "n", "LibreRFDETRn.pt", "79", 0.8, marks=pytest.mark.rfdetr),
    pytest.param("rtdetrv4", "s", "LibreRTDETRv4s.pt", "79", 0.8, marks=pytest.mark.rtdetrv4),
    pytest.param("rtdetrv2", "r18", "LibreRTDETRv2r18.pt", "79", 0.8, marks=pytest.mark.rtdetrv2),
    pytest.param("rtdetr", "r18", "LibreRTDETRr18.pt", "79", 0.8, marks=pytest.mark.rtdetr),
    pytest.param("dfine", "n", "LibreDFINEn.pt", "79", 0.8, marks=pytest.mark.dfine),
    pytest.param("deim", "n", "LibreDEIMn.pt", "79", 0.8, marks=pytest.mark.deim),
    pytest.param("deimv2", "pico", "LibreDEIMv2pico.pt", "79", 0.8, marks=pytest.mark.deimv2),
    pytest.param("ec", "s", "LibreECs.pt", "79", 0.8, marks=pytest.mark.ec),
    pytest.param("ec", "s", "LibreECs.pt", "qcs6490", 0.8, marks=pytest.mark.ec),
    pytest.param("tinyformer", "s", "LibreTinyFormers.pt", "79", 0.8, marks=pytest.mark.tinyformer),
    pytest.param("loopdvr", "s", "LibreLoopDVRs.pt", "79", 0.8, marks=pytest.mark.loopdvr),
    pytest.param("detr", "r50", "LibreDETRr50.pt", "79", 0.8, marks=pytest.mark.detr),
    pytest.param("detr", "r50", "LibreDETRr50.pt", "qcs6490", 0.8, marks=pytest.mark.detr),
    pytest.param("deformable_detr", "r50ss", "LibreDeformableDETRr50ss.pt", "79", 0.8, marks=pytest.mark.deformable_detr),
    pytest.param("deformable_detr", "r50ss", "LibreDeformableDETRr50ss.pt", "qcs6490", 0.8, marks=pytest.mark.deformable_detr),
    pytest.param("yolo1", "b", "LibreYOLO1b.pt", "qcs6490", 0.8),
    # Darknet tiny stride-1 max-pools pad with finfo.min; that sentinel is
    # folded into MaxPool pads before quantization. YOLOv2-tiny on dog.jpg: the
    # 3 confident objects (0.64-0.74) all match; native also scores a person
    # at 0.245 and a car at 0.230, which W8A16 lifts just over conf=0.25.
    pytest.param("yolo2", "t", "LibreYOLO2t.pt", "79", 0.6),
    pytest.param("yolo2", "t", "LibreYOLO2t.pt", "qcs6490", 0.6),
    pytest.param("yolo3", "t", "LibreYOLO3t.pt", "79", 0.8),
    pytest.param("yolo3", "t", "LibreYOLO3t.pt", "qcs6490", 0.8),
    pytest.param("efficientdet", "d0", "LibreEfficientDetd0.pt", "79", 0.8, marks=pytest.mark.efficientdet),
    pytest.param("efficientdet", "d0", "LibreEfficientDetd0.pt", "qcs6490", 0.8, marks=pytest.mark.efficientdet),
    pytest.param("yolo1", "b", "LibreYOLO1b.pt", "79", 0.8),
    pytest.param("rfdetr", "n", "LibreRFDETRn.pt", "qcs6490", 0.8, marks=pytest.mark.rfdetr),
    pytest.param("rtdetrv4", "s", "LibreRTDETRv4s.pt", "qcs6490", 0.8, marks=pytest.mark.rtdetrv4),
    pytest.param("rtdetrv2", "r18", "LibreRTDETRv2r18.pt", "qcs6490", 0.8, marks=pytest.mark.rtdetrv2),
    pytest.param("rtdetr", "r18", "LibreRTDETRr18.pt", "qcs6490", 0.8, marks=pytest.mark.rtdetr),
    pytest.param("dfine", "n", "LibreDFINEn.pt", "qcs6490", 0.8, marks=pytest.mark.dfine),
    pytest.param("deim", "n", "LibreDEIMn.pt", "qcs6490", 0.8, marks=pytest.mark.deim),
    pytest.param("deimv2", "pico", "LibreDEIMv2pico.pt", "qcs6490", 0.8, marks=pytest.mark.deimv2),
    pytest.param("tinyformer", "s", "LibreTinyFormers.pt", "qcs6490", 0.8, marks=pytest.mark.tinyformer),
    pytest.param("loopdvr", "s", "LibreLoopDVRs.pt", "qcs6490", 0.8, marks=pytest.mark.loopdvr),
]

_W8A16_SEG_MODELS = [
    pytest.param("ec", "s", "LibreECs-seg.pt", "79", marks=pytest.mark.ec),
    pytest.param("ec", "s", "LibreECs-seg.pt", "qcs6490", marks=pytest.mark.ec),
    pytest.param("dfine", "n", "LibreDFINEn-seg.pt", "79", marks=pytest.mark.dfine),
    pytest.param("rfdetr", "n", "LibreRFDETRn-seg.pt", "79", marks=pytest.mark.rfdetr),
    pytest.param("loopdvr", "s", "LibreLoopDVRs-seg.pt", "79", marks=pytest.mark.loopdvr),
    pytest.param("dfine", "n", "LibreDFINEn-seg.pt", "qcs6490", marks=pytest.mark.dfine),
    pytest.param("rfdetr", "n", "LibreRFDETRn-seg.pt", "qcs6490", marks=pytest.mark.rfdetr),
    pytest.param("loopdvr", "s", "LibreLoopDVRs-seg.pt", "qcs6490", marks=pytest.mark.loopdvr),
]

_W8A16_CLASSIFY_MODELS = [
    pytest.param("vit", "ti", "LibreViTti-cls.pt", "79", True, 0.99, marks=pytest.mark.vit),
    pytest.param("vit", "ti", "LibreViTti-cls.pt", "qcs6490", True, 0.94, marks=pytest.mark.vit),
    pytest.param("convnextv2", "atto", "LibreConvNeXtV2atto-cls.pt", "79", True, 0.99, marks=pytest.mark.convnextv2),
    pytest.param("convnextv2", "atto", "LibreConvNeXtV2atto-cls.pt", "qcs6490", True, 0.99, marks=pytest.mark.convnextv2),
    pytest.param("deit", "t", "LibreDeiTt-cls.pt", "79", True, 0.99, marks=pytest.mark.deit),
    pytest.param("deit", "t", "LibreDeiTt-cls.pt", "qcs6490", True, 0.99, marks=pytest.mark.deit),
    pytest.param("resnet", "18", "LibreResNet18-cls.pt", "79", True, 0.95),
    pytest.param("resnet", "18", "LibreResNet18-cls.pt", "qcs6490", True, 0.95),
    pytest.param("efficientnetv2", "b0", "LibreEfficientNetV2b0-cls.pt", "79", True, 0.98),
    pytest.param("efficientnetv2", "b0", "LibreEfficientNetV2b0-cls.pt", "qcs6490", False, 0.98),
    pytest.param("convnext", "t", "LibreConvNeXtt-cls.pt", "79", True, 0.99),
    pytest.param("convnext", "t", "LibreConvNeXtt-cls.pt", "qcs6490", True, 0.99),
    pytest.param("alexnet", "b", "LibreAlexNetb-cls.pt", "79", True, 0.99, marks=pytest.mark.alexnet),
    pytest.param("alexnet", "b", "LibreAlexNetb-cls.pt", "qcs6490", True, 0.99, marks=pytest.mark.alexnet),
    pytest.param("vgg", "16", "LibreVGG16-cls.pt", "79", True, 0.99, marks=pytest.mark.vgg),
    pytest.param("vgg", "16", "LibreVGG16-cls.pt", "qcs6490", True, 0.99, marks=pytest.mark.vgg),
    pytest.param("swin", "t", "LibreSwint-cls.pt", "79", True, 0.99, marks=pytest.mark.swin),
    pytest.param("swin", "t", "LibreSwint-cls.pt", "qcs6490", True, 0.99, marks=pytest.mark.swin),
]

_W8A16_POSE_MODELS = [
    pytest.param("dekr", "w32", "LibreDEKRw32-pose.pt", "79", 3.0, marks=pytest.mark.dekr),
    pytest.param("dekr", "w32", "LibreDEKRw32-pose.pt", "qcs6490", 3.0, marks=pytest.mark.dekr),
    pytest.param("yolonas", "s", "LibreYOLONASs-pose.pt", "79", 3.0, marks=pytest.mark.yolonas),
    # YOLO-NAS pose W8A16 is v69+ only: HTP v68 reaches 3.05 px (gate 3.0 px).
    pytest.param("loopdvr", "s", "LibreLoopDVRs-pose.pt", "79", 3.0, marks=pytest.mark.loopdvr),
    pytest.param("loopdvr", "s", "LibreLoopDVRs-pose.pt", "qcs6490", 3.0, marks=pytest.mark.loopdvr),
]

_W8A16_SEMANTIC_MODELS = [
    pytest.param("ppliteseg", "t50", "LibrePPLiteSegt50-sem.pt", "79", 0.90, marks=pytest.mark.ppliteseg),
    pytest.param("ppliteseg", "t50", "LibrePPLiteSegt50-sem.pt", "qcs6490", 0.90, marks=pytest.mark.ppliteseg),
    pytest.param("pidnet", "s", "LibrePIDNets-sem.pt", "79", 0.90),
    pytest.param("pidnet", "s", "LibrePIDNets-sem.pt", "qcs6490", 0.90),
    pytest.param("ddrnet", "s", "LibreDDRNets-sem.pt", "79", 0.90, marks=pytest.mark.ddrnet),
    pytest.param("ddrnet", "s", "LibreDDRNets-sem.pt", "qcs6490", 0.90, marks=pytest.mark.ddrnet),
    pytest.param("fcn", "r50", "LibreFCNr50.pt", "79", 0.90, marks=pytest.mark.fcn),
    pytest.param("fcn", "r50", "LibreFCNr50.pt", "qcs6490", 0.90, marks=pytest.mark.fcn),
    # deeplabv3 and segformer require HTP v69+ VTCM capacity for W8A16.
    pytest.param("deeplabv3", "mv3", "LibreDeepLabv3mv3-sem.pt", "79", 0.90, marks=pytest.mark.deeplabv3),
    pytest.param("segformer", "b0", "LibreSegformerb0-sem.pt", "79", 0.90),
]

# Export canvas overrides for semantic models whose default canvas is large.
_W8A16_SEMANTIC_IMGSZ = {"unet": 512}

_W8A16_DEPTH_MODELS = [
    pytest.param("zipdepth", "b", "LibreZipDepthb-depth.pt", "79"),
    pytest.param("zipdepth", "b", "LibreZipDepthb-depth.pt", "qcs6490"),
    pytest.param("depth_anything", "s", "LibreDepthAnythingV2s-depth.pt", "79"),
    pytest.param("depth_anything", "s", "LibreDepthAnythingV2s-depth.pt", "qcs6490"),
    pytest.param("midas", "s", "LibreMiDaSs-depth.pt", "79", marks=pytest.mark.midas),
    pytest.param("midas", "s", "LibreMiDaSs-depth.pt", "qcs6490", marks=pytest.mark.midas),
]

_W8A16_RESTORE_MODELS = [
    pytest.param("quicksrnet", "m2", "LibreQuickSRNetm2-restore.pt", "79", 30.0, marks=pytest.mark.quicksrnet),
    pytest.param("quicksrnet", "m2", "LibreQuickSRNetm2-restore.pt", "qcs6490", 30.0, marks=pytest.mark.quicksrnet),
    pytest.param("realesrgan", "x4t", "LibreRealESRGANx4t-restore.pt", "79", 30.0),
    pytest.param("realesrgan", "x4t", "LibreRealESRGANx4t-restore.pt", "qcs6490", 30.0),
    pytest.param("nafnet", "l", "LibreNAFNetl-restore-sidd.pt", "79", 25.0),
    pytest.param("nafnet", "l", "LibreNAFNetl-restore-sidd.pt", "qcs6490", 25.0),
    pytest.param("swinir", "s", "LibreSwinIRs-restore.pt", "79", 30.0),
    pytest.param("swinir", "s", "LibreSwinIRs-restore.pt", "qcs6490", 30.0),
]

_FP16_SEG_MODELS = [
    pytest.param("ec", "s", "LibreECs-seg.pt", marks=pytest.mark.ec),
    pytest.param("dfine", "n", "LibreDFINEn-seg.pt", marks=pytest.mark.dfine),
    pytest.param("rfdetr", "n", "LibreRFDETRn-seg.pt", marks=pytest.mark.rfdetr),
    pytest.param("loopdvr", "s", "LibreLoopDVRs-seg.pt", marks=pytest.mark.loopdvr),
]

_FP16_POSE_MODELS = [
    pytest.param("dfine", "s", "LibreDFINEs-pose.pt", marks=pytest.mark.dfine),
    pytest.param("yolonas", "s", "LibreYOLONASs-pose.pt", marks=pytest.mark.yolonas),
    pytest.param("dekr", "w32", "LibreDEKRw32-pose.pt", marks=pytest.mark.dekr),
    pytest.param("ec", "s", "LibreECs-pose.pt", marks=pytest.mark.ec),
    pytest.param("loopdvr", "s", "LibreLoopDVRs-pose.pt", marks=pytest.mark.loopdvr),
    pytest.param("gtr", "s", "LibreGTRs-pose.pt", marks=pytest.mark.gtr),
]

_W8A16_OBB_MODELS = [
    pytest.param("rfdetr", "n", "LibreRFDETRn-obb.pt", "79", marks=pytest.mark.rfdetr),
    pytest.param("rfdetr", "n", "LibreRFDETRn-obb.pt", "qcs6490", marks=pytest.mark.rfdetr),
    pytest.param("yolonas", "s", "LibreYOLONASs-obb.pt", "79", marks=pytest.mark.yolonas),
    pytest.param("yolonas", "s", "LibreYOLONASs-obb.pt", "qcs6490", marks=pytest.mark.yolonas),
]

_FP16_OBB_MODELS = [
    pytest.param("rfdetr", "n", "LibreRFDETRn-obb.pt", marks=pytest.mark.rfdetr),
    pytest.param("yolonas", "s", "LibreYOLONASs-obb.pt", marks=pytest.mark.yolonas),
    pytest.param("rtdetrv2", "n", "LibreRTDETRv2n-obb.pt", marks=pytest.mark.rtdetrv2),
    pytest.param("riodetrv2", "n", "LibreRiODETRv2n-obb.pt", marks=pytest.mark.riodetrv2),
]

_FP16_CLASSIFY_MODELS = [
    pytest.param("mobilenetv4", "s", "LibreMobileNetV4s-cls.pt"),
    pytest.param("vit", "ti", "LibreViTti-cls.pt", marks=pytest.mark.vit),
    pytest.param("convnextv2", "atto", "LibreConvNeXtV2atto-cls.pt", marks=pytest.mark.convnextv2),
    pytest.param("deit", "t", "LibreDeiTt-cls.pt", marks=pytest.mark.deit),
    pytest.param("resnet", "18", "LibreResNet18-cls.pt"),
    pytest.param("efficientnetv2", "b0", "LibreEfficientNetV2b0-cls.pt"),
    pytest.param("convnext", "t", "LibreConvNeXtt-cls.pt"),
    pytest.param("swin", "t", "LibreSwint-cls.pt", marks=pytest.mark.swin),
    pytest.param("alexnet", "b", "LibreAlexNetb-cls.pt", marks=pytest.mark.alexnet),
    pytest.param("vgg", "16", "LibreVGG16-cls.pt", marks=pytest.mark.vgg),
    pytest.param("dinov2", "s", None),
]

_FP16_ZERO_SHOT_MODELS = [
    pytest.param("clip", "b32", "LibreCLIPb32-cls.pt", marks=pytest.mark.clip),
    pytest.param("siglip2", "b16", "LibreSigLIP2b16-cls.pt", marks=pytest.mark.siglip2),
    pytest.param("pe", "t16", "LibrePEt16-cls.pt"),
]

# Frozen zero-shot classifiers and image towers at W8A16. Only CLIP also
# passes on HTP v68 (qcs6490); SigLIP2 and PE need HTP v69+.
_W8A16_ZERO_SHOT_MODELS = [
    pytest.param("clip", "b32", "LibreCLIPb32-cls.pt", "79", marks=pytest.mark.clip),
    pytest.param("siglip2", "b16", "LibreSigLIP2b16-cls.pt", "79", marks=pytest.mark.siglip2),
    pytest.param("pe", "t16", "LibrePEt16-cls.pt", "79"),
    pytest.param("clip", "b32", "LibreCLIPb32-cls.pt", "qcs6490", marks=pytest.mark.clip),
]

# Families whose decoded output needs domain images (scenes for normals,
# portraits for mattes); parity is checked on the raw graph outputs instead.
_W8A16_RAW_OUTPUT_MODELS = [
    pytest.param("moge3", "normal", "l", "LibreMoGe3l-normal.pt", 420, "79"),
    pytest.param("ben2", "matte", "b", "LibreBEN2b-matte.pt", 1024, "79"),
]

_FP16_RAW_OUTPUT_MODELS = [
    pytest.param("moge3", "normal", "l", "LibreMoGe3l-normal.pt", 420),
    pytest.param("ben2", "matte", "b", "LibreBEN2b-matte.pt", 1024),
]

_FP16_SEMANTIC_MODELS = [
    pytest.param("dfine", "n", "LibreDFINEn-sem.pt", None, marks=pytest.mark.dfine),
    pytest.param("deeplabv3", "mv3", "LibreDeepLabv3mv3-sem.pt", None, marks=pytest.mark.deeplabv3),
    pytest.param("ppliteseg", "t50", "LibrePPLiteSegt50-sem.pt", None, marks=pytest.mark.ppliteseg),
    pytest.param("segformer", "b0", "LibreSegformerb0-sem.pt", None),
    pytest.param("pidnet", "s", "LibrePIDNets-sem.pt", None),
    pytest.param("ddrnet", "s", "LibreDDRNets-sem.pt", None, marks=pytest.mark.ddrnet),
    pytest.param("fcn", "r50", "LibreFCNr50.pt", None, marks=pytest.mark.fcn),
    pytest.param("unet", "s", "LibreUNets-sem.pt", 512, marks=pytest.mark.unet),
    pytest.param("gtr", "s", "LibreGTRs-sem.pt", 512, marks=pytest.mark.gtr),
]

_FP16_DEPTH_MODELS = [
    pytest.param("depth_anything", "s", "LibreDepthAnythingV2s-depth.pt"),
    pytest.param("midas", "s", "LibreMiDaSs-depth.pt", marks=pytest.mark.midas),
    pytest.param("zipdepth", "b", "LibreZipDepthb-depth.pt"),
    pytest.param("gtr", "s", "LibreGTRs-depth.pt", marks=pytest.mark.gtr),
]

_FP16_RESTORE_MODELS = [
    pytest.param("quicksrnet", "m2", "LibreQuickSRNetm2-restore.pt", 40.0, marks=pytest.mark.quicksrnet),
    pytest.param("realesrgan", "x4t", "LibreRealESRGANx4t-restore.pt", 40.0),
    pytest.param("nafnet", "l", "LibreNAFNetl-restore-sidd.pt", 25.0),
    pytest.param("swinir", "s", "LibreSwinIRs-restore.pt", 30.0),
]


def _to_np(x) -> np.ndarray:
    if hasattr(x, "data") and not isinstance(x, (torch.Tensor, np.ndarray)):
        x = x.data
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _raw_output_cosines(nat_tensors, qnn_tensors) -> list[float]:
    """Cosine of every runtime output against its same-shape native tensor.

    Fails when any runtime output has no native counterpart, so a head whose
    shape breaks cannot be skipped silently.
    """
    assert qnn_tensors, "QNN artifact returned no outputs"
    cosines = []
    for i, qt in enumerate(qnn_tensors):
        candidates = [nt for nt in nat_tensors if nt.shape == qt.shape]
        assert candidates, (
            f"QNN output {i} has shape {qt.shape}, which matches no native output "
            f"({[nt.shape for nt in nat_tensors]})"
        )
        cosines.append(max(_cosine(nt, qt) for nt in candidates))
    return cosines


def _read_metadata(path: str | Path) -> dict[str, str]:
    model = onnx.load(str(path), load_external_data=False)
    return {prop.key: prop.value for prop in model.metadata_props}


def _read_output_names(path: str | Path) -> list[str]:
    model = onnx.load(str(path), load_external_data=False)
    return [out.name for out in model.graph.output]


def _make_calib_yaml(sample_image: str | Path, tmp_path: Path) -> str:
    calib_root = tmp_path / "calib_ds"
    val_dir = calib_root / "images" / "val"
    val_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path(sample_image),
        repo_root / "tests" / "fixtures" / "dog.jpg",
        repo_root / "tests" / "data" / "parkour.jpg",
        repo_root / "libreyolo" / "assets" / "guggenheim-bilbao.jpg",
    ]
    sources: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve()
        if p.exists() and rp not in seen:
            seen.add(rp)
            sources.append(p)
        if len(sources) == 3:
            break

    idx = 0
    for src in sources:
        im = Image.open(src).convert("RGB")
        im.save(val_dir / f"img_{idx:02d}.jpg")
        idx += 1
        im.transpose(Image.FLIP_LEFT_RIGHT).save(val_dir / f"img_{idx:02d}.jpg")
        idx += 1
        w, h = im.size
        im.crop((w // 8, h // 8, w * 7 // 8, h * 7 // 8)).save(val_dir / f"img_{idx:02d}.jpg")
        idx += 1

    calib_yaml = calib_root / "calib.yaml"
    calib_yaml.write_text(
        f"path: {calib_root}\ntrain: images/val\nval: images/val\nnames:\n  0: object\n",
        encoding="utf-8",
    )
    return str(calib_yaml)


def _detect_image(sample_image: str) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    dog = repo_root / "tests" / "fixtures" / "dog.jpg"
    return str(dog) if dog.exists() else sample_image


# Torchvision-style dense detectors keep the image aspect ratio and scale the
# shorter side to imgsz natively, but a static QNN graph fits the whole image
# into one imgsz square (the same fixed-canvas contract as Axelera). Native
# predict therefore runs at a different resolution than any static artifact,
# so for these families the parity reference is the FP32 graph on CPU fed the
# exact fixed-canvas blob QnnBackend builds. That isolates what QNN adds
# (compilation plus HTP numerics) from the documented canvas difference.
_FIXED_CANVAS_REFERENCE_FAMILIES = {"fcos", "retinanet"}


def _detection_reference(model, family, artifact, img, tmp_path, native):
    if family not in _FIXED_CANVAS_REFERENCE_FAMILIES:
        return native
    import onnxruntime as ort

    plain = model.export(
        format="onnx", output_path=str(tmp_path / f"{family}_fp32_reference.onnx")
    )
    cpu = ort.InferenceSession(plain, providers=["CPUExecutionProvider"])
    cpu_input = cpu.get_inputs()[0].name

    class _CpuGraph:
        def __init__(self, real):
            self._real = real

        def run(self, output_names, feed):
            blob = next(iter(feed.values()))
            if blob.ndim == 4 and blob.shape[-1] == 3:
                blob = blob.transpose(0, 3, 1, 2)
            return cpu.run(None, {cpu_input: np.ascontiguousarray(blob, np.float32)})

        def __getattr__(self, name):
            return getattr(self._real, name)

    backend = LibreYOLO(str(artifact))
    backend.session = _CpuGraph(backend.session)
    return backend.predict(img, conf=0.25)


def _pose_image(sample_image: str) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    parkour = repo_root / "tests" / "data" / "parkour.jpg"
    return str(parkour) if parkour.exists() else _detect_image(sample_image)


def _flatten_tensors(obj) -> list[np.ndarray]:
    if isinstance(obj, torch.Tensor):
        return [_to_np(obj)]
    if isinstance(obj, dict):
        out: list[np.ndarray] = []
        for v in obj.values():
            out.extend(_flatten_tensors(v))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            out.extend(_flatten_tensors(v))
        return out
    if hasattr(obj, "logits") and isinstance(obj.logits, torch.Tensor):
        return [_to_np(obj.logits)]
    return []


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "min_match"), _FP16_DETECTORS)
def test_qnn_fp16_export_runtime_and_detection_parity(
    family, size, weight_name, min_match, sample_image, tmp_path
):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native_results = model.predict(img, conf=0.25)

    out_path = tmp_path / f"{family}_{size}_fp16_qnn.onnx"
    exported_path = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        dynamic=False,
        output_path=str(out_path),
    )

    artifact = Path(exported_path)
    assert artifact.is_file() and artifact.stat().st_size > 0
    assert is_qnn_onnx_model(artifact)

    metadata = _read_metadata(artifact)
    assert metadata["model_family"] == family
    assert metadata["size"] == size
    assert metadata["task"] == "detect"
    assert metadata["format"] == "qnn"
    assert metadata["qnn_target"] == "79"
    assert metadata["qnn_precision"] == "fp16"
    assert metadata["input_layout"] == "nhwc"

    if family == "rfdetr":
        out_names = _read_output_names(artifact)
        assert len(out_names) >= 2
        assert "dets" in out_names and "labels" in out_names

    reloaded = LibreYOLO(str(artifact))
    assert isinstance(reloaded, QnnBackend)
    runtime_results = reloaded.predict(img, conf=0.25)

    assert len(native_results) > 0
    reference = _detection_reference(
        model, family, artifact, img, tmp_path, native_results
    )
    match_rate, matched, total = match_detections(reference, runtime_results)
    assert match_rate >= min_match, f"matched={matched}/{total}, rate={match_rate:.2%}"


@requires_qnn
@pytest.mark.external_data
@pytest.mark.yolo9
@pytest.mark.parametrize(
    "target",
    [
        "69",
        "73",
        "75",
        "79",
        "81",
        "85",
        "sc8380xp",
        "sc8480xp",
        "iq-8275",
        "iq-9075",
        "sa8775p",
    ],
)
def test_qnn_target_catalog_fp16_roundtrip(target, sample_image, tmp_path):
    img = _detect_image(sample_image)
    weight = require_test_weights("LibreYOLO9t.pt")
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)

    out_path = tmp_path / f"LibreYOLO9t_{target}_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="fp16",
        output_path=str(out_path),
    )
    assert Path(exported).is_file()
    metadata = _read_metadata(exported)
    assert metadata["qnn_target"] == target
    assert metadata["qnn_precision"] == "fp16"

    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)
    match_rate, matched, total = match_detections(native, runtime)
    assert match_rate >= 0.8, f"matched={matched}/{total}, rate={match_rate:.2%}"


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target", "min_match"),
    _W8A16_DETECTORS,
)
def test_qnn_w8a16_default_export_parity(
    family, size, weight_name, target, min_match, sample_image, tmp_path
):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)
    calib_yaml = _make_calib_yaml(img, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
    )
    assert Path(exported).is_file()
    metadata = _read_metadata(exported)
    assert metadata["qnn_target"] == target
    assert metadata["qnn_precision"] == "w8a16"
    assert metadata["input_layout"] == "nhwc"

    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)
    reference = _detection_reference(model, family, exported, img, tmp_path, native)
    match_rate, matched, total = match_detections(reference, runtime)
    assert match_rate >= min_match, f"matched={matched}/{total}, rate={match_rate:.2%}"


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_SEG_MODELS)
def test_qnn_fp16_segment_parity(family, size, weight_name, sample_image, tmp_path):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)

    out_path = tmp_path / f"{family}_{size}_seg_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)

    match_rate, matched, total = match_detections(native, runtime)
    assert match_rate >= 0.8, f"matched={matched}/{total}, rate={match_rate:.2%}"

    rm = _to_np(native.masks.data)
    cm = _to_np(runtime.masks.data)
    assert len(rm) > 0 and len(cm) > 0
    best_ious = []
    for i in range(len(rm)):
        rbin = rm[i] > 0.5
        best = 0.0
        for j in range(len(cm)):
            if cm[j].shape != rbin.shape:
                continue
            cbin = cm[j] > 0.5
            union = float(np.logical_or(rbin, cbin).sum())
            if union > 0:
                best = max(best, float(np.logical_and(rbin, cbin).sum()) / union)
        best_ious.append(best)
    assert float(np.mean(best_ious)) >= 0.9


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_POSE_MODELS)
def test_qnn_fp16_pose_parity(family, size, weight_name, sample_image, tmp_path):
    img = _pose_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)

    out_path = tmp_path / f"{family}_{size}_pose_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)

    match_rate, matched, total = match_detections(native, runtime)
    assert match_rate >= 0.8, f"matched={matched}/{total}, rate={match_rate:.2%}"
    rk = _to_np(native.keypoints.xy)
    ck = _to_np(runtime.keypoints.xy)
    assert len(rk) > 0 and len(ck) > 0
    errs = [
        min(float(np.linalg.norm(rk[i] - ck[j], axis=-1).mean()) for j in range(len(ck)))
        for i in range(len(rk))
    ]
    assert float(np.mean(errs)) <= 2.5


@requires_qnn
@pytest.mark.external_data
@pytest.mark.hrnet
def test_qnn_fp16_hrnet_crop_pose_parity(sample_image, tmp_path):
    img = _pose_image(sample_image)
    weight = require_test_weights("LibreHRNetw32-pose.pt")
    model = LibreYOLO(weight, device="cpu")

    out_path = tmp_path / "hrnet_w32_pose_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)

    crop = np.array(Image.open(img).convert("RGB").crop((100, 50, 350, 400)))
    prep, _ = model._get_preprocess_numpy()(crop, model._get_input_size())
    blob = np.ascontiguousarray(prep[None], dtype=np.float32)
    with torch.no_grad():
        nat_raw = _to_np(model.model(torch.from_numpy(blob)))
    qnn_raw = reloaded._run_inference(blob)[0]
    assert _cosine(nat_raw, qnn_raw) >= 0.999
    res = reloaded.predict(crop, color_format="rgb")
    assert res.keypoints is not None and len(res.keypoints) == 1


@requires_qnn
@pytest.mark.external_data
@pytest.mark.gtr
def test_qnn_gtr_obb_available_roundtrip(tmp_path, sample_image):
    """GTR OBB is available. Its box predictions miss the FP16 parity gate."""
    model = LibreYOLO(require_test_weights("LibreGTRs-obb.pt"), device="cpu")
    artifact = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(tmp_path / "gtr_obb_qnn.onnx"),
    )
    backend = LibreYOLO(artifact)
    assert isinstance(backend, QnnBackend) and backend.task == "obb"
    tensor, *_ = backend._preprocess(_detect_image(sample_image), backend.imgsz, "rgb")
    logits, boxes = backend._run_inference(_to_np(tensor))
    assert logits.shape == (1, 300, 15) and boxes.shape == (1, 300, 5)
    assert np.isfinite(logits).all() and np.isfinite(boxes).all()


def _check_obb_outputs(family, native, outputs, threshold):
    """Match queries once, then check every head with that same permutation."""
    if family == "yolonas":
        # Fixed anchor order. A cosine over ~400k mostly near-zero sigmoid
        # scores is unstable, so bound the error of every probability instead.
        boxes, scores = outputs
        ref_boxes, ref_scores = _flatten_tensors(native)[:2]
        assert boxes.shape == ref_boxes.shape and scores.shape == ref_scores.shape
        assert _cosine(boxes, ref_boxes) >= threshold
        np.testing.assert_allclose(scores, ref_scores, atol=0.01, rtol=0)
        return

    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    # DETR top-k can reorder the same queries. Require one-to-one matches
    # across boxes and logits rather than accepting a matching head in isolation.
    ref_boxes = _to_np(native["pred_boxes"])
    ref_logits = _to_np(native["pred_logits"])
    if family == "rfdetr":
        boxes, logits, angles = outputs
        ref_angles = _to_np(native["pred_angles"])
        assert angles.shape == ref_angles.shape
    else:
        logits, boxes = outputs
    assert ref_boxes.shape == boxes.shape and ref_logits.shape == logits.shape
    cost = cdist(ref_boxes[0], boxes[0]) + cdist(ref_logits[0], logits[0], "cosine")
    if family == "rfdetr":
        # RF-DETR returns a separate angle tensor in radians.
        cost += cdist(ref_angles[0], angles[0]) / np.pi
    _, order = linear_sum_assignment(cost)
    cosines = [
        _cosine(ref_boxes, boxes[:, order]),
        _cosine(ref_logits, logits[:, order]),
    ]
    if family == "rfdetr":
        cosines.append(_cosine(ref_angles, angles[:, order]))
    assert all(c >= threshold for c in cosines), cosines


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_OBB_MODELS)
def test_qnn_fp16_obb_parity(family, size, weight_name, sample_image, tmp_path):
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")

    out_path = tmp_path / f"{family}_{size}_obb_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)

    tensor, *_ = reloaded._preprocess(_detect_image(sample_image), reloaded.imgsz, "rgb")
    blob = _to_np(tensor)
    model.model.eval()
    with torch.no_grad():
        native = model.model(torch.from_numpy(blob))
    _check_obb_outputs(family, native, reloaded._run_inference(blob), 0.99)


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_CLASSIFY_MODELS)
def test_qnn_fp16_classify_parity(family, size, weight_name, sample_image, tmp_path):
    if weight_name is None:
        from libreyolo import LibreDINOv2

        torch.manual_seed(0)
        model = LibreDINOv2(size=size, task="classify", nb_classes=10, device="cpu")
        model.model.eval()
    else:
        weight = require_test_weights(weight_name)
        model = LibreYOLO(weight, device="cpu")
    native = model.predict(sample_image)

    out_path = tmp_path / f"{family}_{size}_cls_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(sample_image)

    assert int(native.probs.top1) == int(runtime.probs.top1)
    assert _cosine(_to_np(native.probs.data), _to_np(runtime.probs.data)) >= 0.995


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_ZERO_SHOT_MODELS)
def test_qnn_fp16_zero_shot_classify_and_embed_parity(
    family, size, weight_name, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)

    # Zero-shot frozen-class classifier parity (unambiguous plain nouns for prompt templates)
    cls_model = LibreYOLO(weight, device="cpu")
    cls_model.set_classes(["architecture", "dog", "cat", "pizza"])
    native_cls = cls_model.predict(sample_image)
    cls_out = cls_model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(tmp_path / f"{family}_{size}_cls_fp16_qnn.onnx"),
    )
    cls_qnn = LibreYOLO(cls_out)
    assert isinstance(cls_qnn, QnnBackend)
    runtime_cls = cls_qnn.predict(sample_image)
    assert int(native_cls.probs.top1) == int(runtime_cls.probs.top1)
    assert _cosine(_to_np(native_cls.probs.data), _to_np(runtime_cls.probs.data)) >= 0.995

    # Normalized image-tower embedding parity
    emb_model = LibreYOLO(weight, task="embed", device="cpu")
    native_emb = emb_model.predict(sample_image)
    emb_out = emb_model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(tmp_path / f"{family}_{size}_embed_fp16_qnn.onnx"),
    )
    emb_qnn = LibreYOLO(emb_out)
    assert isinstance(emb_qnn, QnnBackend)
    runtime_emb = emb_qnn.predict(sample_image)
    assert (
        _cosine(_to_np(native_emb.embeddings.data), _to_np(runtime_emb.embeddings.data))
        >= 0.995
    )


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "imgsz"), _FP16_SEMANTIC_MODELS
)
def test_qnn_fp16_semantic_parity(
    family, size, weight_name, imgsz, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = (
        model.predict(sample_image, imgsz=imgsz)
        if imgsz is not None
        else model.predict(sample_image)
    )

    out_path = tmp_path / f"{family}_{size}_sem_fp16_qnn.onnx"
    export_kwargs = {
        "format": "qnn",
        "name": "79",
        "quantize": "fp16",
        "output_path": str(out_path),
    }
    if imgsz is not None:
        export_kwargs["imgsz"] = imgsz
    exported = model.export(**export_kwargs)
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(sample_image)

    rm = _to_np(native.semantic_mask)
    cm = _to_np(runtime.semantic_mask)
    assert rm.shape == cm.shape
    if family == "dfine":
        assert float((rm == cm).mean()) >= 0.99
        return
    inp_hw = reloaded._fixed_input_hw or (512, 512)
    blob = np.random.default_rng(0).standard_normal((1, 3, inp_hw[0], inp_hw[1])).astype(np.float32)
    with torch.no_grad():
        nat_out = model.model(torch.from_numpy(blob))
        if isinstance(nat_out, dict):
            nat_out = nat_out.get("out", next(iter(nat_out.values())))
        elif isinstance(nat_out, (list, tuple)):
            nat_out = nat_out[0]
        elif hasattr(nat_out, "logits"):
            nat_out = nat_out.logits
        nat_t = _to_np(nat_out)
    qnn_t = reloaded._run_inference(blob)[0]
    assert _cosine(nat_t, qnn_t) >= 0.99


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name"), _FP16_DEPTH_MODELS)
def test_qnn_fp16_depth_parity(family, size, weight_name, sample_image, tmp_path):
    # Native depth preserves aspect ratio while fixed-shape exported runtimes
    # stretch-resize to the square canvas (ADR 0006). Use a square input so
    # both paths see identical preprocessing geometry.
    im = Image.open(sample_image).convert("RGB")
    side = min(im.size)
    square_img = tmp_path / "square_depth.jpg"
    im.crop((0, 0, side, side)).save(square_img)

    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(str(square_img))

    out_path = tmp_path / f"{family}_{size}_depth_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(str(square_img))

    rd = _to_np(native.depth_map).astype(np.float64)
    cd = _to_np(runtime.depth_map).astype(np.float64)
    assert rd.shape == cd.shape
    assert _cosine(rd, cd) >= 0.99


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "min_psnr"), _FP16_RESTORE_MODELS)
def test_qnn_fp16_restore_parity(family, size, weight_name, min_psnr, sample_image, tmp_path):
    crop64 = tmp_path / "crop64.png"
    Image.open(sample_image).convert("RGB").resize((64, 64)).save(crop64)

    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(str(crop64))

    out_path = tmp_path / f"{family}_{size}_restore_fp16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name="79",
        quantize="fp16",
        imgsz=64,
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(str(crop64))

    rr = _to_np(native.restored).astype(np.float64)
    cr = _to_np(runtime.restored).astype(np.float64)
    max_val = 255.0 if rr.max() > 1.5 else 1.0
    mse = float(np.mean((rr - cr) ** 2))
    psnr = float(10.0 * np.log10((max_val * max_val) / max(mse, 1e-12)))
    assert psnr >= min_psnr, f"PSNR {psnr:.2f} dB < {min_psnr} dB"


@requires_qnn
def test_qnn_fp16_point_edge_embed_gaze_parity(sample_image, tmp_path):
    from libreyolo import LibreDexiNed, LibreDINOv2, LibreL2CS, LibreTEED
    from libreyolo.models.fomo import LibreFOMO

    torch.manual_seed(0)

    # Point (FOMO)
    fomo = LibreFOMO(size="s", nb_classes=3, device="cpu")
    fomo.model.eval()
    fomo_out = fomo.export(
        format="qnn", name="79", quantize="fp16", imgsz=160,
        output_path=str(tmp_path / "fomo_qnn.onnx"),
    )
    fomo_qnn = LibreYOLO(fomo_out)
    blob = np.random.default_rng(0).uniform(0, 1, (1, 3, 160, 160)).astype(np.float32)
    with torch.no_grad():
        f_nat = _to_np(fomo.model(torch.from_numpy(blob)))
    assert _cosine(f_nat, fomo_qnn._run_inference(blob)[0]) >= 0.999

    # Edge (TEED + DexiNed)
    teed = LibreTEED(None, device="cpu")
    teed.model.eval()
    teed_out = teed.export(
        format="qnn", name="79", quantize="fp16", imgsz=256,
        output_path=str(tmp_path / "teed_qnn.onnx"),
    )
    teed_qnn = LibreYOLO(teed_out)
    t_ref = teed.predict(sample_image)
    t_cand = teed_qnn.predict(sample_image)
    assert _cosine(_to_np(t_ref.edges.data), _to_np(t_cand.edges.data)) >= 0.99

    dexined = LibreDexiNed(None, device="cpu")
    dexined.model.eval()
    dex_out = dexined.export(
        format="qnn", name="79", quantize="fp16", imgsz=256,
        output_path=str(tmp_path / "dexined_qnn.onnx"),
    )
    dex_qnn = LibreYOLO(dex_out)
    dx_ref = dexined.predict(sample_image)
    dx_cand = dex_qnn.predict(sample_image)
    assert _cosine(_to_np(dx_ref.edges.data), _to_np(dx_cand.edges.data)) >= 0.90

    # Embed (DINOv2)
    dino = LibreDINOv2(None, size="n", task="embed", device="cpu")
    dino.model.eval()
    dino_out = dino.export(
        format="qnn", name="79", quantize="fp16", imgsz=224,
        output_path=str(tmp_path / "dinov2_embed_qnn.onnx"),
    )
    dino_qnn = LibreYOLO(dino_out)
    d_ref = dino.predict(sample_image)
    d_cand = dino_qnn.predict(sample_image)
    assert _cosine(_to_np(d_ref.embeddings.data), _to_np(d_cand.embeddings.data)) >= 0.999

    # Gaze (L2CS)
    l2cs = LibreL2CS(None, size="r18", device="cpu")
    l2cs.model.eval()
    l2cs_out = l2cs.export(
        format="qnn", name="79", quantize="fp16",
        output_path=str(tmp_path / "l2cs_gaze_qnn.onnx"),
    )
    l2cs_qnn = LibreYOLO(l2cs_out)
    g_blob = np.random.default_rng(0).standard_normal((1, 3, 448, 448)).astype(np.float32)
    with torch.no_grad():
        g_nat = [_to_np(t) for t in l2cs.model(torch.from_numpy(g_blob))]
    g_qnn = l2cs_qnn._run_inference(g_blob)
    assert all(_cosine(a, b) >= 0.999 for a, b in zip(g_nat, g_qnn))


_W8A16_DENSE_MODELS = [
    pytest.param("eomt", "semantic", None, "79"),
    pytest.param("eomt", "semantic", None, "qcs6490"),
    pytest.param("moge2", "normal", 224, "79"),
    pytest.param("moge2", "normal", 224, "qcs6490"),
    pytest.param("depth_anything3", "depth", 140, "79"),
    pytest.param("depth_anything3", "depth", 140, "qcs6490"),
]


def _build_random_dense_model(family: str):
    torch.manual_seed(0)
    if family == "dinov2":
        from libreyolo import LibreDINOv2

        return LibreDINOv2(None, size="n", task="semantic", nb_classes=21, device="cpu")
    if family == "eomt":
        from libreyolo.models.eomt import LibreEoMT

        return LibreEoMT(None, size="s", task="semantic", nb_classes=19, device="cpu")
    if family == "lingbotvision":
        from libreyolo.models.lingbotvision import LibreLingBotVision

        return LibreLingBotVision(None, size="s", task="semantic", nb_classes=19, device="cpu")
    if family == "moge2":
        from libreyolo.models.moge2 import LibreMoGe2

        return LibreMoGe2(None, size="s", task="normal", device="cpu")
    if family == "depth_anything3":
        from libreyolo.models.depth_anything3 import LibreDepthAnything3

        return LibreDepthAnything3(None, size="l", device="cpu")
    raise AssertionError(f"Unknown family {family}")


@requires_qnn
@pytest.mark.parametrize(("family", "task", "imgsz", "target"), _W8A16_DENSE_MODELS)
def test_qnn_w8a16_additional_dense_families_parity(
    family, task, imgsz, target, sample_image, tmp_path
):
    model = _build_random_dense_model(family)
    model.model.eval()
    export_kwargs = {
        "format": "qnn",
        "name": target,
        "quantize": "w8a16",
        "data": _make_calib_yaml(sample_image, tmp_path),
        "output_path": str(tmp_path / f"{family}_{task}_{target}_w8a16_qnn.onnx"),
    }
    if imgsz is not None:
        export_kwargs["imgsz"] = imgsz
    reloaded = LibreYOLO(model.export(**export_kwargs))
    assert isinstance(reloaded, QnnBackend)

    hw = reloaded._fixed_input_hw
    assert hw is not None
    blob = np.random.default_rng(0).standard_normal((1, 3, hw[0], hw[1])).astype(np.float32)
    with torch.no_grad():
        if family == "depth_anything3":
            nat = _flatten_tensors(model.model.forward_network(torch.from_numpy(blob)))
        else:
            nat = _flatten_tensors(model.model(torch.from_numpy(blob)))
    got = reloaded._run_inference(blob)
    assert len(got) >= 1 and len(nat) >= len(got)
    assert all(_cosine(a, b) >= 0.98 for a, b in zip(nat, got))


@requires_qnn
@pytest.mark.parametrize(
    ("family", "task", "imgsz"),
    [
        ("dinov2", "semantic", None),
        ("eomt", "semantic", None),
        ("lingbotvision", "semantic", None),
        ("moge2", "normal", 224),
        ("depth_anything3", "depth", 140),
    ],
)
def test_qnn_fp16_additional_dense_families_parity(
    family, task, imgsz, sample_image, tmp_path
):
    torch.manual_seed(0)
    if family == "dinov2":
        from libreyolo import LibreDINOv2

        model = LibreDINOv2(None, size="n", task="semantic", nb_classes=21, device="cpu")
    elif family == "eomt":
        from libreyolo.models.eomt import LibreEoMT

        model = LibreEoMT(None, size="s", task="semantic", nb_classes=19, device="cpu")
    elif family == "lingbotvision":
        from libreyolo.models.lingbotvision import LibreLingBotVision

        model = LibreLingBotVision(
            None, size="s", task="semantic", nb_classes=19, device="cpu"
        )
    elif family == "moge2":
        from libreyolo.models.moge2 import LibreMoGe2

        model = LibreMoGe2(None, size="s", task="normal", device="cpu")
    elif family == "depth_anything3":
        from libreyolo.models.depth_anything3 import LibreDepthAnything3

        model = LibreDepthAnything3(None, size="l", device="cpu")
    else:  # pragma: no cover
        raise AssertionError(f"Unknown family {family}")

    model.model.eval()
    export_kwargs = {
        "format": "qnn",
        "name": "79",
        "quantize": "fp16",
        "output_path": str(tmp_path / f"{family}_{task}_fp16_qnn.onnx"),
    }
    if imgsz is not None:
        export_kwargs["imgsz"] = imgsz
    exported = model.export(**export_kwargs)
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)

    hw = reloaded._fixed_input_hw
    assert hw is not None
    blob = np.random.default_rng(0).standard_normal((1, 3, hw[0], hw[1])).astype(np.float32)
    with torch.no_grad():
        if family == "depth_anything3":
            nat_tensors = _flatten_tensors(
                model.model.forward_network(torch.from_numpy(blob))
            )
        else:
            nat_tensors = _flatten_tensors(model.model(torch.from_numpy(blob)))
    qnn_tensors = reloaded._run_inference(blob)
    assert len(qnn_tensors) >= 1 and len(nat_tensors) >= len(qnn_tensors)
    assert all(_cosine(a, b) >= 0.99 for a, b in zip(nat_tensors, qnn_tensors))
    if family == "depth_anything3":
        im = Image.open(sample_image).convert("RGB")
        side = min(im.size)
        square_img = tmp_path / "square_da3.jpg"
        im.crop((0, 0, side, side)).save(square_img)
        nat_res = model.predict(str(square_img), imgsz=imgsz)
        qnn_res = reloaded.predict(str(square_img))
        assert nat_res.depth_map is not None and qnn_res.depth_map is not None
        assert (
            _cosine(
                _to_np(nat_res.depth_map).astype(np.float64),
                _to_np(qnn_res.depth_map).astype(np.float64),
            )
            >= 0.99
        )


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target", "check_top1", "min_cos"),
    _W8A16_CLASSIFY_MODELS,
)
def test_qnn_w8a16_classify_parity(
    family, size, weight_name, target, check_top1, min_cos, sample_image, tmp_path
):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img)
    calib_yaml = _make_calib_yaml(img, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_cls_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
    )
    metadata = _read_metadata(exported)
    assert metadata["qnn_target"] == target
    assert metadata["qnn_precision"] == "w8a16"

    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img)

    if check_top1:
        assert int(native.probs.top1) == int(runtime.probs.top1)
    assert _cosine(_to_np(native.probs.data), _to_np(runtime.probs.data)) >= min_cos


@requires_qnn
@pytest.mark.external_data
@pytest.mark.hrnet
@pytest.mark.parametrize("target", ["79", "qcs6490"])
def test_qnn_w8a16_hrnet_crop_pose_parity(target, sample_image, tmp_path):
    img = _pose_image(sample_image)
    weight = require_test_weights("LibreHRNetw32-pose.pt")
    model = LibreYOLO(weight, device="cpu")
    calib_yaml = _make_calib_yaml(img, tmp_path)

    out_path = tmp_path / f"hrnet_w32_pose_{target}_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)

    crop = np.array(Image.open(img).convert("RGB").crop((100, 50, 350, 400)))
    prep, _ = model._get_preprocess_numpy()(crop, model._get_input_size())
    blob = np.ascontiguousarray(prep[None], dtype=np.float32)
    with torch.no_grad():
        nat_raw = _to_np(model.model(torch.from_numpy(blob)))
    qnn_raw = reloaded._run_inference(blob)[0]
    assert _cosine(nat_raw, qnn_raw) >= 0.98
    res = reloaded.predict(crop, color_format="rgb")
    assert res.keypoints is not None and len(res.keypoints) == 1


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target", "max_kp_l2"),
    _W8A16_POSE_MODELS,
)
def test_qnn_w8a16_pose_parity(
    family, size, weight_name, target, max_kp_l2, sample_image, tmp_path
):
    img = _pose_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)
    calib_yaml = _make_calib_yaml(img, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_pose_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
    )
    metadata = _read_metadata(exported)
    assert metadata["qnn_target"] == target
    assert metadata["qnn_precision"] == "w8a16"

    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)

    match_rate, matched, total = match_detections(native, runtime)
    assert match_rate >= 0.8, f"matched={matched}/{total}, rate={match_rate:.2%}"
    rk = _to_np(native.keypoints.xy)
    ck = _to_np(runtime.keypoints.xy)
    assert len(rk) > 0 and len(ck) > 0
    errs = [
        min(float(np.linalg.norm(rk[i] - ck[j], axis=-1).mean()) for j in range(len(ck)))
        for i in range(len(rk))
    ]
    assert float(np.mean(errs)) <= max_kp_l2


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target", "min_agree"),
    _W8A16_SEMANTIC_MODELS,
)
def test_qnn_w8a16_semantic_parity(
    family, size, weight_name, target, min_agree, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(sample_image)
    calib_yaml = _make_calib_yaml(sample_image, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_sem_w8a16_qnn.onnx"
    extra = {}
    if family in _W8A16_SEMANTIC_IMGSZ:
        extra["imgsz"] = _W8A16_SEMANTIC_IMGSZ[family]
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
        **extra,
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(sample_image)

    rm = _to_np(native.semantic_mask)
    cm = _to_np(runtime.semantic_mask)
    assert rm.shape == cm.shape
    agree = float((rm == cm).mean())
    assert agree >= min_agree, f"pixel agreement {agree:.2%} < {min_agree:.2%}"


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "target"), _W8A16_DEPTH_MODELS)
def test_qnn_w8a16_depth_parity(family, size, weight_name, target, sample_image, tmp_path):
    im = Image.open(sample_image).convert("RGB")
    side = min(im.size)
    square_img = tmp_path / "square_depth.jpg"
    im.crop((0, 0, side, side)).save(square_img)

    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(str(square_img))
    calib_yaml = _make_calib_yaml(square_img, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_depth_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(str(square_img))

    rd = _to_np(native.depth_map).astype(np.float64)
    cd = _to_np(runtime.depth_map).astype(np.float64)
    assert rd.shape == cd.shape
    assert _cosine(rd, cd) >= 0.98


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target", "min_psnr"),
    _W8A16_RESTORE_MODELS,
)
def test_qnn_w8a16_restore_parity(
    family, size, weight_name, target, min_psnr, sample_image, tmp_path
):
    crop64 = tmp_path / "crop64.png"
    Image.open(sample_image).convert("RGB").resize((64, 64)).save(crop64)

    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(str(crop64))
    calib_yaml = _make_calib_yaml(crop64, tmp_path)

    out_path = tmp_path / f"{family}_{size}_{target}_restore_w8a16_qnn.onnx"
    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        imgsz=64,
        data=calib_yaml,
        output_path=str(out_path),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(str(crop64))

    rr = _to_np(native.restored).astype(np.float64)
    cr = _to_np(runtime.restored).astype(np.float64)
    max_val = 255.0 if rr.max() > 1.5 else 1.0
    mse = float(np.mean((rr - cr) ** 2))
    psnr = float(10.0 * np.log10((max_val * max_val) / max(mse, 1e-12)))
    assert psnr >= min_psnr, f"PSNR {psnr:.2f} dB < {min_psnr} dB"

    # An image smaller than the compiled 64x64 canvas is padded in and cropped
    # back out, keeping the native upscale factor.
    crop48 = tmp_path / "crop48.png"
    Image.open(sample_image).convert("RGB").resize((48, 48)).save(crop48)
    small_native = _to_np(model.predict(str(crop48)).restored)
    small_runtime = _to_np(reloaded.predict(str(crop48)).restored)
    assert small_runtime.shape == small_native.shape


@requires_qnn
@pytest.mark.parametrize("target", ["79", "qcs6490"])
def test_qnn_w8a16_point_edge_gaze_parity(target, sample_image, tmp_path):
    from libreyolo import LibreL2CS, LibreTEED
    from libreyolo.models.fomo import LibreFOMO

    torch.manual_seed(0)
    calib_yaml = _make_calib_yaml(sample_image, tmp_path)

    # Point (FOMO)
    fomo = LibreFOMO(size="s", nb_classes=3, device="cpu")
    fomo.model.eval()
    fomo_out = fomo.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        imgsz=160,
        data=calib_yaml,
        output_path=str(tmp_path / f"fomo_{target}_w8a16_qnn.onnx"),
    )
    fomo_qnn = LibreYOLO(fomo_out)
    blob = np.random.default_rng(0).uniform(0, 1, (1, 3, 160, 160)).astype(np.float32)
    with torch.no_grad():
        f_nat = _to_np(fomo.model(torch.from_numpy(blob)))
    assert _cosine(f_nat, fomo_qnn._run_inference(blob)[0]) >= 0.99

    # Edge (TEED)
    teed = LibreTEED(None, device="cpu")
    teed.model.eval()
    teed_out = teed.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        imgsz=256,
        data=calib_yaml,
        output_path=str(tmp_path / f"teed_{target}_w8a16_qnn.onnx"),
    )
    teed_qnn = LibreYOLO(teed_out)
    t_ref = teed.predict(sample_image)
    t_cand = teed_qnn.predict(sample_image)
    assert _cosine(_to_np(t_ref.edges.data), _to_np(t_cand.edges.data)) >= 0.99

    # Gaze (L2CS)
    l2cs = LibreL2CS(None, size="r18", device="cpu")
    l2cs.model.eval()
    l2cs_out = l2cs.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / f"l2cs_{target}_w8a16_qnn.onnx"),
    )
    l2cs_qnn = LibreYOLO(l2cs_out)
    g_blob = np.random.default_rng(0).standard_normal((1, 3, 448, 448)).astype(np.float32)
    with torch.no_grad():
        g_nat = [_to_np(t) for t in l2cs.model(torch.from_numpy(g_blob))]
    g_qnn = l2cs_qnn._run_inference(g_blob)
    assert all(_cosine(a, b) >= 0.95 for a, b in zip(g_nat, g_qnn))


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "size", "weight_name", "target"), _W8A16_ZERO_SHOT_MODELS
)
def test_qnn_w8a16_zero_shot_classify_and_embed_parity(
    family, size, weight_name, target, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)
    calib_yaml = _make_calib_yaml(sample_image, tmp_path)

    cls_model = LibreYOLO(weight, device="cpu")
    cls_model.set_classes(["architecture", "dog", "cat", "pizza"])
    native_cls = cls_model.predict(sample_image)
    cls_out = cls_model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / f"{family}_{size}_cls_w8a16_qnn.onnx"),
    )
    assert _read_metadata(cls_out)["qnn_precision"] == "w8a16"
    cls_qnn = LibreYOLO(cls_out)
    assert isinstance(cls_qnn, QnnBackend)
    runtime_cls = cls_qnn.predict(sample_image)
    assert int(native_cls.probs.top1) == int(runtime_cls.probs.top1)
    assert _cosine(_to_np(native_cls.probs.data), _to_np(runtime_cls.probs.data)) >= 0.98

    emb_model = LibreYOLO(weight, task="embed", device="cpu")
    native_emb = emb_model.predict(sample_image)
    emb_out = emb_model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / f"{family}_{size}_embed_w8a16_qnn.onnx"),
    )
    emb_qnn = LibreYOLO(emb_out)
    assert isinstance(emb_qnn, QnnBackend)
    runtime_emb = emb_qnn.predict(sample_image)
    assert (
        _cosine(_to_np(native_emb.embeddings.data), _to_np(runtime_emb.embeddings.data))
        >= 0.98
    )


@requires_qnn
def test_qnn_w8a16_dinov2_classify_and_embed_parity(sample_image, tmp_path):
    from libreyolo import LibreDINOv2

    torch.manual_seed(0)
    calib_yaml = _make_calib_yaml(sample_image, tmp_path)

    cls_model = LibreDINOv2(size="s", task="classify", nb_classes=10, device="cpu")
    cls_model.model.eval()
    native_cls = cls_model.predict(sample_image)
    cls_out = cls_model.export(
        format="qnn",
        name="79",
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / "dinov2_cls_w8a16_qnn.onnx"),
    )
    runtime_cls = LibreYOLO(cls_out).predict(sample_image)
    assert _cosine(_to_np(native_cls.probs.data), _to_np(runtime_cls.probs.data)) >= 0.98

    emb_model = LibreDINOv2(None, size="n", task="embed", device="cpu")
    emb_model.model.eval()
    emb_out = emb_model.export(
        format="qnn",
        name="79",
        quantize="w8a16",
        data=calib_yaml,
        imgsz=224,
        output_path=str(tmp_path / "dinov2_embed_w8a16_qnn.onnx"),
    )
    d_ref = emb_model.predict(sample_image)
    d_cand = LibreYOLO(emb_out).predict(sample_image)
    assert _cosine(_to_np(d_ref.embeddings.data), _to_np(d_cand.embeddings.data)) >= 0.98


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "task", "size", "weight_name", "imgsz"), _FP16_RAW_OUTPUT_MODELS
)
def test_qnn_fp16_raw_output_parity(
    family, task, size, weight_name, imgsz, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    model.model.eval()
    export_kwargs = {
        "format": "qnn",
        "name": "79",
        "quantize": "fp16",
        "output_path": str(tmp_path / f"{family}_{size}_raw_fp16_qnn.onnx"),
    }
    if imgsz is not None:
        export_kwargs["imgsz"] = imgsz
    reloaded = LibreYOLO(model.export(**export_kwargs))
    assert isinstance(reloaded, QnnBackend)

    hw = reloaded._fixed_input_hw
    assert hw is not None
    im = Image.open(_detect_image(sample_image)).convert("RGB").resize((hw[1], hw[0]))
    blob = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    with torch.no_grad():
        nat_tensors = _flatten_tensors(model.model(torch.from_numpy(blob)))
    qnn_tensors = reloaded._run_inference(blob)
    cosines = [
        max(_cosine(nt, qt) for nt in nat_tensors if nt.shape == qt.shape)
        for qt in qnn_tensors
        if any(nt.shape == qt.shape for nt in nat_tensors)
    ]
    assert cosines and min(cosines) >= 0.99


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "target"), _W8A16_SEG_MODELS)
def test_qnn_w8a16_segment_parity(
    family, size, weight_name, target, sample_image, tmp_path
):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    native = model.predict(img, conf=0.25)
    calib_yaml = "coco8.yaml" if family == "dfine" else _make_calib_yaml(img, tmp_path)

    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / f"{family}_{size}_{target}_seg_w8a16_qnn.onnx"),
    )
    assert _read_metadata(exported)["qnn_precision"] == "w8a16"
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    runtime = reloaded.predict(img, conf=0.25)

    match_rate, matched, total = match_detections(native, runtime)
    assert match_rate >= 0.8, f"matched={matched}/{total}, rate={match_rate:.2%}"

    rm = _to_np(native.masks.data) > 0.5
    cm = _to_np(runtime.masks.data) > 0.5
    assert len(rm) > 0 and len(cm) > 0
    # Per-instance: each native mask must find its own QNN mask, so a runtime
    # that repeats one merged outline for every object cannot pass.
    best_ious = []
    for rbin in rm:
        best = 0.0
        for cbin in cm:
            if cbin.shape != rbin.shape:
                continue
            union = float(np.logical_or(rbin, cbin).sum())
            if union > 0:
                best = max(best, float(np.logical_and(rbin, cbin).sum()) / union)
        best_ious.append(best)
    assert float(np.mean(best_ious)) >= 0.9, f"mean mask IoU {np.mean(best_ious):.3f}"


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "target"), _W8A16_OBB_MODELS)
def test_qnn_w8a16_obb_parity(family, size, weight_name, target, sample_image, tmp_path):
    img = _detect_image(sample_image)
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    model.model.eval()
    calib_yaml = "coco8.yaml" if family == "rfdetr" else _make_calib_yaml(img, tmp_path)

    exported = model.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        data=calib_yaml,
        output_path=str(tmp_path / f"{family}_{size}_{target}_obb_w8a16_qnn.onnx"),
    )
    assert _read_metadata(exported)["qnn_precision"] == "w8a16"
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)

    if family == "rfdetr":
        tensor, *_ = reloaded._preprocess(img, reloaded.imgsz, "rgb")
        blob = _to_np(tensor)
        with torch.no_grad():
            native = model.model(torch.from_numpy(blob))
        _check_obb_outputs(family, native, reloaded._run_inference(blob), 0.99)
        return

    hw = reloaded._fixed_input_hw or (640, 640)
    im = Image.open(img).convert("RGB").resize((hw[1], hw[0]))
    blob = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    with torch.no_grad():
        nat_tensors = _flatten_tensors(model.model(torch.from_numpy(blob)))
    qnn_tensors = reloaded._run_inference(blob)
    cosines = _raw_output_cosines(nat_tensors, qnn_tensors)
    assert min(cosines) >= 0.98, cosines


@requires_qnn
# W8A16 DexiNed is claimed on HTP v69+ only: an earlier v68 (qcs6490) run
# measured edge-map cosine 0.80, so v68 is not part of the validated surface.
@pytest.mark.parametrize("target", ["79"])
def test_qnn_w8a16_dexined_edge_parity(target, sample_image, tmp_path):
    from libreyolo import LibreDexiNed

    calib_yaml = _make_calib_yaml(sample_image, tmp_path)
    dexined = LibreDexiNed(None, device="cpu")
    dexined.model.eval()
    exported = dexined.export(
        format="qnn",
        name=target,
        quantize="w8a16",
        imgsz=256,
        data=calib_yaml,
        output_path=str(tmp_path / f"dexined_{target}_w8a16_qnn.onnx"),
    )
    reloaded = LibreYOLO(exported)
    assert isinstance(reloaded, QnnBackend)
    ref = dexined.predict(sample_image)
    cand = reloaded.predict(sample_image)
    assert _cosine(_to_np(ref.edges.data), _to_np(cand.edges.data)) >= 0.90


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(
    ("family", "task", "size", "weight_name", "imgsz", "target"), _W8A16_RAW_OUTPUT_MODELS
)
def test_qnn_w8a16_raw_output_parity(
    family, task, size, weight_name, imgsz, target, sample_image, tmp_path
):
    weight = require_test_weights(weight_name)
    model = LibreYOLO(weight, device="cpu")
    model.model.eval()
    img = _detect_image(sample_image)
    export_kwargs = {
        "format": "qnn",
        "name": target,
        "quantize": "w8a16",
        "data": _make_calib_yaml(img, tmp_path),
        "output_path": str(tmp_path / f"{family}_{size}_{target}_raw_w8a16_qnn.onnx"),
    }
    if imgsz is not None:
        export_kwargs["imgsz"] = imgsz
    reloaded = LibreYOLO(model.export(**export_kwargs))
    assert isinstance(reloaded, QnnBackend)

    hw = reloaded._fixed_input_hw
    assert hw is not None
    im = Image.open(img).convert("RGB").resize((hw[1], hw[0]))
    blob = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
    with torch.no_grad():
        nat_tensors = _flatten_tensors(model.model(torch.from_numpy(blob)))
    qnn_tensors = reloaded._run_inference(blob)
    cosines = _raw_output_cosines(nat_tensors, qnn_tensors)
    assert min(cosines) >= 0.98, cosines


@requires_qnn
@pytest.mark.parametrize(
    "weight_name",
    [
        pytest.param("LibreYOLO9t.pt", marks=pytest.mark.yolo9),
        pytest.param("LibreRFDETRn.pt", marks=pytest.mark.rfdetr),
        pytest.param("LibreYOLONASs.pt", marks=pytest.mark.yolonas),
    ],
)
@pytest.mark.parametrize("precision", ["fp16", "w8a16"])
def test_qnn_verified_detector_export(weight_name, precision, tmp_path):
    """Exercise the public defaults on an image outside the COCO8 calibration set."""
    image = Path(__file__).resolve().parents[1] / "fixtures" / "dog.jpg"
    model = LibreYOLO(require_test_weights(weight_name), device="cpu")
    options = {"data": "coco8.yaml"} if precision == "w8a16" else {}
    output = model.export(
        format="qnn",
        name="Snapdragon 8 Elite",
        verify=True,
        verify_input=str(image),
        output_path=str(tmp_path / "verified_qnn.onnx"),
        **options,
    )
    metadata = _read_metadata(output)
    assert metadata["qnn_precision"] == precision
    assert metadata["qnn_target"] == "79"

    bundle, inputs = LibreYOLO(output).prepare_aihub(image, output_dir=tmp_path)
    wrapper = onnx.load(Path(bundle) / "model.onnx", load_external_data=False)
    onnx.checker.check_model(wrapper)
    (value,) = inputs[wrapper.graph.input[0].name]
    assert value.dtype == (np.uint16 if precision == "w8a16" else np.float32)
    assert (Path(bundle) / "model.bin").read_bytes() == next(
        attr.s
        for node in onnx.load(output).graph.node
        if node.op_type == "EPContext"
        for attr in node.attribute
        if attr.name == "ep_cache_context"
    )


_W8A8_DETECTORS = [
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", "79", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "t", "LibreYOLO9t.pt", "qcs6490", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "s", "LibreYOLO9s.pt", "79", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "s", "LibreYOLO9s.pt", "qcs6490", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "m", "LibreYOLO9m.pt", "79", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "m", "LibreYOLO9m.pt", "qcs6490", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "c", "LibreYOLO9c.pt", "79", marks=pytest.mark.yolo9),
    pytest.param("yolo9", "c", "LibreYOLO9c.pt", "qcs6490", marks=pytest.mark.yolo9),
    pytest.param("yolo9_e2e", "t", "LibreYOLO9E2Et.pt", "79", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "t", "LibreYOLO9E2Et.pt", "qcs6490", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "s", "LibreYOLO9E2Es.pt", "79", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "s", "LibreYOLO9E2Es.pt", "qcs6490", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "m", "LibreYOLO9E2Em.pt", "79", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "m", "LibreYOLO9E2Em.pt", "qcs6490", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "c", "LibreYOLO9E2Ec.pt", "79", marks=pytest.mark.yolo9_e2e),
    pytest.param("yolo9_e2e", "c", "LibreYOLO9E2Ec.pt", "qcs6490", marks=pytest.mark.yolo9_e2e),
    pytest.param("ppyoloe", "s", "LibrePPYOLOEs.pt", "79", marks=pytest.mark.ppyoloe),
    pytest.param("ppyoloe", "s", "LibrePPYOLOEs.pt", "qcs6490", marks=pytest.mark.ppyoloe),
    pytest.param("picodet", "l", "LibrePICODETl.pt", "79", marks=pytest.mark.picodet),
    pytest.param("picodet", "l", "LibrePICODETl.pt", "qcs6490", marks=pytest.mark.picodet),
    pytest.param("yolonas", "s", "LibreYOLONASs.pt", "79", marks=pytest.mark.yolonas),
    pytest.param(
        "yolonas", "s", "LibreYOLONASs.pt", "qcs6490", marks=pytest.mark.yolonas
    ),
    pytest.param("rfdetr", "n", "LibreRFDETRn.pt", "79", marks=pytest.mark.rfdetr),
]


@requires_qnn
@pytest.mark.external_data
@pytest.mark.parametrize(("family", "size", "weight_name", "target"), _W8A8_DETECTORS)
def test_qnn_w8a8_detector_export(family, size, weight_name, target, tmp_path):
    """Compile and reload on the HTP simulator with a held-out verification image."""
    image = Path(__file__).resolve().parents[1] / "fixtures" / "dog.jpg"
    model = LibreYOLO(require_test_weights(weight_name), device="cpu")
    # On v68 the four-image fallback put a YOLO-NASs score on either
    # side of 0.25 across export hosts. Keep dog.jpg outside calibration.
    data = "coco128.yaml" if (family, target) == ("yolonas", "qcs6490") else "coco8.yaml"
    artifact = model.export(
        format="qnn",
        name=target,
        quantize="w8a8",
        data=data,
        verify=True,
        verify_input=str(image),
        output_path=str(tmp_path / "renamed.onnx"),
    )
    runtime = LibreYOLO(artifact)
    assert isinstance(runtime, QnnBackend)
    assert runtime.qnn_precision == "w8a8" and runtime.qnn_target == target
    assert runtime.model_family == family and runtime.model_size == size
    meta = _read_metadata(artifact)
    if family == "rfdetr":
        assert "output_layout" not in meta
        # Plain W8A8 moved the dog box to IoU 0.88 on the v79 simulator. With
        # the 16-bit residual stream, decoder and heads, the confident native
        # boxes stay at IoU 0.98 or more.
        native = model.predict(str(image), conf=0.5)
        _, matched, _ = match_detections(
            native, runtime.predict(str(image), conf=0.25), iou_threshold=0.93
        )
        assert matched == len(native) >= 3
    else:
        layout_family = "yolo9" if family == "yolo9_e2e" else family
        assert meta["output_layout"] == f"{layout_family}_raw_heads_v1"
    bundle, feed = runtime.prepare_aihub(image, output_dir=tmp_path)
    assert (Path(bundle) / "model.bin").stat().st_size > 0
    assert next(iter(feed.values()))[0].dtype == np.uint8
