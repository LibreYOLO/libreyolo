"""Libre YOLO — open source YOLO library with MIT license."""

from importlib.metadata import version, PackageNotFoundError
from pathlib import Path as _Path

# Core API — resolved lazily through ``__getattr__`` so that ``import
# libreyolo`` does not pull torch. The ONNX inference path (backends/onnx.py +
# BaseBackend._build_result) is numpy-native, which lets a ``pip install
# --no-deps libreyolo`` deployment run inference without the torch wheel.
# See https://github.com/LibreYOLO/libreyolo/discussions/711.
#
# Laziness lives ONLY at this level. ``models/__init__.py`` stays eager and
# atomic: it builds the can_load() registry as an import side effect and its
# import ORDER is load-bearing (first match wins, so e.g. LibreYOLO9P2 must
# register before LibreYOLO9). Touching any model name here imports that whole
# module in one go, so the registry is never observed half-populated. Do not
# make the per-family imports in models/__init__.py lazy.
_MODEL_EXPORTS = (
    "LibreYOLO",
    "LibreYOLOX",
    "LibreYOLO9",
    "LibreYOLO9E2E",
    "LibreYOLO9P2",
    "LibreYOLO26",
    "LibreYOLONAS",
    "LibreDFINE",
    "LibreDOMEDETR",
    "LibreDEIM",
    "LibreDEIMv2",
    "LibreTinyFormer",
    "LibreDETR",
    "LibreDeformableDETR",
    "LibreDINODETR",
    "LibreLWDETR",
    "LibreMaskRCNN",
    "LibreFCOS",
    "LibreFasterRCNN",
    "LibreRetinaNet",
    "LibreSSD",
    "LibreCenterNet",
    "LibreEfficientDet",
    "LibreEC",
    "LibreLoopDVR",
    "LibreGTR",
    "LibrePICODET",
    "LibrePPYOLOE",
    "LibrePPDocLayoutV3",
    "LibreRTDETR",
    "LibreRTDETRv2",
    "LibreRiODETRv2",
    "LibreRTDETRv4",
    "LibreRTMDet",
    "LibreYOLO3",
    "LibreYOLO4",
    "LibreYOLO2",
    "LibreYOLO1",
    "LibreYOLO7",
    "LibreHRNet",
    "LibreDEKR",
    "LibreL2CS",
    "LibreInstantHMR",
    "LibreFOMO",
    "LibreFlowSeek",
    "LibreMiDaS",
    "LibreDepthAnythingV2",
    "LibreZipDepth",
    "LibreMoGe2",
    "LibreMoGe3",
    "LibreMarigoldV2",
    "LibreMEMFOF",
    "LibreTEED",
    "LibreDexiNed",
    "LibreDepthAnything3",
    "LibreVideoDepthAnything",
    "LibreDepthPro2",
    "LibreSEARAFT",
    "LibreUniMatch",
    "LibreDPFlow",
    "LibreNAFNet",
    "LibreNeuFlowv2",
    "LibreDDColor",
    "LibreHVICIDNet",
    "LibreLaMa",
    "LibreBiRefNet",
    "LibreFeyNobg",
    "LibreBEN2",
    "LibreViTMatte",
    "LibreRealESRGAN",
    "LibreQuickSRNet",
    "LibreSwinIR",
    "LibreFCN",
    "LibreEoMT",
    "LibreDeepLabv3",
    "LibrePIDNet",
    "LibreRAFT",
    "LibrePPLiteSeg",
    "LibreUNet",
    "LibreDDRNet",
    "LibreSegformer",
    "LibreLingBotVision",
    "LibreViT",
    "LibreMobileNetV4",
    "LibreConvNeXt",
    "LibreConvNeXtV2",
    "LibreDeiT",
    "LibreSwin",
    "LibreEfficientNetV2",
    "LibreVGG",
    "LibreResNet",
    "LibreAlexNet",
    "LibreCLIP",
    "LibreSigLIP2",
    "LibrePE",
    "LibrePPOCR",
    "LibreVJEPA2",
    "LibreLeVJEPA",
    "LibreWAFT",
)
_RESULTS_EXPORTS = (
    "Results",
    "Boxes",
    "Boxes3D",
    "Actions",
    "Masks",
    "Keypoints",
    "Points",
    "Probs",
    "OBB",
    "Gaze",
    "SemanticMask",
    "PanopticSegmentation",
    "DepthMap",
    "FlowField",
    "AlbedoMap",
    "EdgeMap",
    "NormalMap",
    "RestoredImage",
    "GeneratedImage",
    "Gaussians",
    "Matte",
    "Meshes",
    "OCRRegions",
    "Embeddings",
    "Identities",
)

SAMPLE_IMAGE = str(_Path(__file__).parent / "assets" / "guggenheim-bilbao.jpg")

try:
    __version__ = version("libreyolo")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"


# Old class names that were renamed for nomenclature consistency. Resolved
# via __getattr__ with a DeprecationWarning so existing imports keep working.
_DEPRECATED_ALIASES = {
    "LibreYOLORTDETR": "LibreRTDETR",
    "LibreYOLORFDETR": "LibreRFDETR",
}

# Pre-1.0 all-caps names, renamed to PascalCase on 2026-03-01 and still used
# by dataset cards and old tutorials. Deprecated like the names above, with
# the import line to use in the warning.
_DEPRECATED_CAPS_ALIASES = {
    "LIBREYOLO": "LibreYOLO",
    "LIBREYOLOX": "LibreYOLOX",
    "LIBREYOLO9": "LibreYOLO9",
    "LIBREYOLORFDETR": "LibreRFDETR",
    "LIBREYOLONCNN": "NcnnBackend",
}
_DEPRECATED_ALIASES.update(_DEPRECATED_CAPS_ALIASES)


# Lazy imports for optional/heavy modules
def __getattr__(name):
    if name in _DEPRECATED_ALIASES:
        new_name = _DEPRECATED_ALIASES[name]
        import sys
        import warnings

        if name in _DEPRECATED_CAPS_ALIASES:
            message = (
                f"{name} is deprecated and will be removed in a future "
                f"release. Use {new_name} instead: "
                f"from libreyolo import {new_name}"
            )
        else:
            message = (
                f"{name} has been renamed to {new_name}. Update your imports — "
                "the old name will be removed in a future release."
            )
        warnings.warn(message, DeprecationWarning, stacklevel=2)
        # ``getattr`` on the module object resolves both eager imports
        # (``LibreRTDETR`` in globals) and the lazy ``__getattr__`` path
        # (``LibreRFDETR``); recursing into ``__getattr__`` directly would
        # skip the eager case.
        return getattr(sys.modules[__name__], new_name)

    # Core model / results exports. Resolving any of these imports the whole
    # ``models`` package in one atomic step, preserving can_load() registry
    # order (see the _MODEL_EXPORTS comment above).
    if name in _MODEL_EXPORTS or name in _RESULTS_EXPORTS:
        import importlib

        module_path = ".models" if name in _MODEL_EXPORTS else ".utils.results"
        attr = getattr(importlib.import_module(module_path, package=__name__), name)
        # Cache into module globals so repeat access skips __getattr__ entirely.
        globals()[name] = attr
        return attr

    _lazy = {
        "LibreRFDETR": (".models.rfdetr.model", "LibreRFDETR"),
        "LibreDINOv2": (".models.dinov2.model", "LibreDINOv2"),
        "LibreEnsemble": (".ensemble", "LibreEnsemble"),
        "ExternalDetector": (".ensemble", "ExternalDetector"),
        "OnnxBackend": (".backends.onnx", "OnnxBackend"),
        "QnnBackend": (".backends.qnn", "QnnBackend"),
        "OpenVINOBackend": (".backends.openvino", "OpenVINOBackend"),
        "AxeleraBackend": (".backends.axelera", "AxeleraBackend"),
        "PaddleBackend": (".backends.paddle", "PaddleBackend"),
        "TensorRTBackend": (".backends.tensorrt", "TensorRTBackend"),
        "TritonBackend": (".backends.triton", "TritonBackend"),
        "create_triton_config": (".backends.triton", "create_triton_config"),
        "NcnnBackend": (".backends.ncnn", "NcnnBackend"),
        "CoreMLBackend": (".backends.coreml", "CoreMLBackend"),
        "BaseExporter": (".export", "BaseExporter"),
        "DetectionValidator": (".validation", "DetectionValidator"),
        "SegmentationValidator": (".validation", "SegmentationValidator"),
        "PoseValidator": (".validation", "PoseValidator"),
        "SemanticValidator": (".validation", "SemanticValidator"),
        "PanopticValidator": (".validation", "PanopticValidator"),
        "DepthValidator": (".validation", "DepthValidator"),
        "NormalValidator": (".validation", "NormalValidator"),
        "EdgeValidator": (".validation", "EdgeValidator"),
        "ValidationConfig": (".validation", "ValidationConfig"),
        "ByteTracker": (".tracking", "ByteTracker"),
        "BoTSortTracker": (".tracking", "BoTSortTracker"),
        "BoTSortConfig": (".tracking", "BoTSortConfig"),
        "TrackConfig": (".tracking", "TrackConfig"),
        "OCSortTracker": (".tracking", "OCSortTracker"),
        "OCSortConfig": (".tracking", "OCSortConfig"),
        "LibreLLM": (".models.llm", "LibreLLM"),
        "LibreVLA": (".models.vla", "LibreVLA"),
        "LibreSmolVLA": (".models.vla", "LibreSmolVLA"),
        "LibreACT": (".models.vla", "LibreACT"),
        "LibreDiffusionPolicy": (".models.vla", "LibreDiffusionPolicy"),
        "LibreGen": (".models.gen", "LibreGen"),
        "LibreFlux2Klein": (".models.gen", "LibreFlux2Klein"),
        "LibreSanaSprint": (".models.gen", "LibreSanaSprint"),
        "LibrePRX": (".models.gen", "LibrePRX"),
        "LibrePRXPixel": (".models.gen", "LibrePRXPixel"),
        "LibreOpenVisionBanana": (".models.gen", "LibreOpenVisionBanana"),
        "LibreSperidlabsIdol": (".models.gen", "LibreSperidlabsIdol"),
        "LibreSperidlabsIrisZ": (".models.gen", "LibreSperidlabsIrisZ"),
        "LibreTripoSplat": (".models.gen", "LibreTripoSplat"),
        "LibreTRELLIS": (".models.gen", "LibreTRELLIS"),
        "LibreLGM": (".models.gen", "LibreLGM"),
        "LibreTripoSR": (".models.gen", "LibreTripoSR"),
        "LibreCRM": (".models.gen", "LibreCRM"),
        "LibreTRELLIS2": (".models.gen", "LibreTRELLIS2"),
        "LibreDirect3DS2": (".models.gen", "LibreDirect3DS2"),
        "LibreVLM": (".models.vlm", "LibreVLM"),
        "LibreLFM2VL": (".models.vlm", "LibreLFM2VL"),
        "LibreQwen3VL": (".models.vlm", "LibreQwen3VL"),
        "LibreQwen3VLEmbedding": (".models.vlm", "LibreQwen3VLEmbedding"),
        "LibreSmolVLM2": (".models.vlm", "LibreSmolVLM2"),
        "LibreInternVL3": (".models.vlm", "LibreInternVL3"),
        "LibreFlorence2": (".models.vlm", "LibreFlorence2"),
        "LibreKosmos2": (".models.vlm", "LibreKosmos2"),
        "LibreLocateAnything": (".models.vlm", "LibreLocateAnything"),
        "LibreGround": (".models.ground", "LibreGround"),
        "LibreShowUI": (".models.ground", "LibreShowUI"),
        "LibreGroundFlorence2": (".models.ground", "LibreGroundFlorence2"),
        "LibreGroundQwen3VL": (".models.ground", "LibreGroundQwen3VL"),
        "LibreGemma4": (".models.vlm", "LibreGemma4"),
        "LibreMoondream": (".models.vlm", "LibreMoondream"),
        "LibreMolmo2": (".models.vlm", "LibreMolmo2"),
        "LibreNorthMicroVision": (".models.vlm", "LibreNorthMicroVision"),
        "LibreSenseNovaVision": (".models.sensenova", "LibreSenseNovaVision"),
        "LibreWeVisOneVL": (".models.wevisone", "LibreWeVisOneVL"),
        "LibreDeepSeekOCR": (".models.deepseekocr", "LibreDeepSeekOCR"),
        "LibrePaddleOCRVL": (".models.paddleocrvl", "LibrePaddleOCRVL"),
        "LibreGLMOCR": (".models.glmocr", "LibreGLMOCR"),
        "LibreFalconOCR": (".models.falconocr", "LibreFalconOCR"),
        "LibreFalconPerception": (".models.falcon_perception", "LibreFalconPerception"),
        "LibreMODUS": (".models.modus", "LibreMODUS"),
        "LibreModus": (".models.modus", "LibreModus"),
        "LibreDetAny3D": (".models.detany3d", "LibreDetAny3D"),
        "LibreFCOS3D": (".models.fcos3d", "LibreFCOS3D"),
        "LibreWildDet3D": (".models.wilddet3d", "LibreWildDet3D"),
        "Libre3DMOOD": (".models.mood3d", "Libre3DMOOD"),
        "LibreSAM": (".models.sam", "LibreSAM"),
        "LibreSAM1": (".models.sam", "LibreSAM1"),
        "LibreSAM2": (".models.sam", "LibreSAM2"),
        "LibreEdgeTAM": (".models.sam", "LibreEdgeTAM"),
        "LibreSAM3": (".models.sam", "LibreSAM3"),
        "LibreSAM31": (".models.sam", "LibreSAM31"),
        "LibreMobileSAM": (".models.mobilesam", "LibreMobileSAM"),
        "LibrePicoSAM3": (".models.picosam3", "LibrePicoSAM3"),
        "LibreOpenVocab": (".models.openvocab", "LibreOpenVocab"),
        "LibreGroundingDINO": (".models.openvocab", "LibreGroundingDINO"),
        "LibreOWLv2": (".models.openvocab", "LibreOWLv2"),
        "LibreOMDetTurbo": (".models.openvocab", "LibreOMDetTurbo"),
        "DATASETS_DIR": (".data", "DATASETS_DIR"),
        "load_data_config": (".data", "load_data_config"),
        "check_dataset": (".data", "check_dataset"),
        "Distiller": (".distillation", "Distiller"),
        "get_distill_config": (".distillation", "get_distill_config"),
        "LibreFaceEmbedder": (".models.facerec", "LibreFaceEmbedder"),
        "Gallery": (".utils.gallery", "Gallery"),
        "FaceGallery": (".utils.gallery", "FaceGallery"),
    }
    if name in ("LibreRFDETR", "LibreDINOv2"):
        # RF-DETR and DINOv2 share the same transformers dependency check.
        from .models import _ensure_rfdetr

        _ensure_rfdetr()
    if name in _lazy:
        import importlib

        module_path, attr = _lazy[name]
        mod = importlib.import_module(module_path, package=__name__)
        return getattr(mod, attr)

    # Ultralytics class names (YOLO, RTDETR, ...) get the LibreYOLO spelling
    # in the error. Not an alias: the name still does not resolve.
    from .utils.ultralytics_hints import class_name_hint, raise_class_name_hint

    hint = class_name_hint(name)
    if hint is not None:
        raise_class_name_hint(name, __name__, __file__, hint)
    raise AttributeError(f"module 'libreyolo' has no attribute '{name}'")


def __dir__():
    # Model/results names resolve lazily, so they are absent from globals()
    # until first use. Advertise them anyway to keep tab-completion and
    # introspection behaving as they did when the imports were eager.
    return sorted(set(globals()) | set(__all__))


__all__ = [
    # Main API
    "LibreYOLO",
    "LibreYOLO9",
    "LibreYOLO9E2E",
    "LibreYOLO9P2",
    "LibreYOLO26",
    "LibreYOLONAS",
    "LibreYOLOX",
    "LibreRTDETR",
    "LibreRTDETRv2",
    "LibreRiODETRv2",
    "LibreRTDETRv4",
    "LibreRFDETR",
    "LibreDFINE",
    "LibreDOMEDETR",
    "LibreDEIM",
    "LibreDEIMv2",
    "LibreTinyFormer",
    "LibreDETR",
    "LibreDeformableDETR",
    "LibreDINODETR",
    "LibreLWDETR",
    "LibreMaskRCNN",
    "LibreFCOS",
    "LibreFasterRCNN",
    "LibreRetinaNet",
    "LibreSSD",
    "LibreCenterNet",
    "LibreEfficientDet",
    "LibreEC",
    "LibreLoopDVR",
    "LibreGTR",
    "LibrePICODET",
    "LibrePPYOLOE",
    "LibrePPDocLayoutV3",
    "LibreRTMDet",
    "LibreYOLO3",
    "LibreYOLO4",
    "LibreYOLO2",
    "LibreYOLO1",
    "LibreYOLO7",
    "LibreHRNet",
    "LibreDEKR",
    "LibreL2CS",
    "LibreInstantHMR",
    "LibreFOMO",
    "LibreFlowSeek",
    "LibreMiDaS",
    "LibreDepthAnythingV2",
    "LibreZipDepth",
    "LibreMoGe2",
    "LibreMoGe3",
    "LibreMarigoldV2",
    "LibreMEMFOF",
    "LibreTEED",
    "LibreDexiNed",
    "LibreDepthAnything3",
    "LibreVideoDepthAnything",
    "LibreDepthPro2",
    "LibreSEARAFT",
    "LibreUniMatch",
    "LibreDPFlow",
    "LibreNAFNet",
    "LibreNeuFlowv2",
    "LibreDDColor",
    "LibreHVICIDNet",
    "LibreLaMa",
    "LibreBiRefNet",
    "LibreFeyNobg",
    "LibreBEN2",
    "LibreViTMatte",
    "LibreRealESRGAN",
    "LibreQuickSRNet",
    "LibreSwinIR",
    "LibreFCN",
    "LibreEoMT",
    "LibreDeepLabv3",
    "LibrePIDNet",
    "LibreRAFT",
    "LibrePPLiteSeg",
    "LibreUNet",
    "LibreDDRNet",
    "LibreSegformer",
    "LibreLingBotVision",
    "LibreViT",
    "LibreMobileNetV4",
    "LibreConvNeXt",
    "LibreConvNeXtV2",
    "LibreDeiT",
    "LibreSwin",
    "LibreEfficientNetV2",
    "LibreVGG",
    "LibreResNet",
    "LibreAlexNet",
    "LibreCLIP",
    "LibreSigLIP2",
    "LibrePE",
    "LibrePPOCR",
    "LibreVJEPA2",
    "LibreLeVJEPA",
    "LibreWAFT",
    "LibreDINOv2",
    # VLM-as-detector tier (optional, requires libreyolo[vlm])
    "LibreVLM",
    "LibreLFM2VL",
    "LibreQwen3VL",
    "LibreQwen3VLEmbedding",
    "LibreSmolVLM2",
    "LibreInternVL3",
    "LibreFlorence2",
    "LibreKosmos2",
    "LibreLocateAnything",
    # Grounding tier (optional, requires libreyolo[vlm] or libreyolo[ground])
    "LibreGround",
    "LibreShowUI",
    "LibreGroundFlorence2",
    "LibreGroundQwen3VL",
    "LibreGemma4",
    "LibreMoondream",
    "LibreMolmo2",
    "LibreNorthMicroVision",
    "LibreWeVisOneVL",
    "LibreDeepSeekOCR",
    "LibrePaddleOCRVL",
    "LibreGLMOCR",
    "LibreFalconOCR",
    "LibreFalconPerception",
    "LibreMODUS",
    "LibreModus",
    # OpenAI-compatible LLM client (optional, requires libreyolo[llm])
    "LibreLLM",
    # Vision-language-action tier (optional, requires libreyolo[vla])
    "LibreVLA",
    "LibreSmolVLA",
    "LibreACT",
    "LibreDiffusionPolicy",
    # Generative tier (optional, requires libreyolo[gen])
    "LibreGen",
    "LibreFlux2Klein",
    "LibreSanaSprint",
    "LibrePRX",
    "LibrePRXPixel",
    "LibreOpenVisionBanana",
    "LibreSperidlabsIdol",
    "LibreSperidlabsIrisZ",
    "LibreTripoSplat",
    "LibreTRELLIS",
    "LibreLGM",
    "LibreTripoSR",
    "LibreCRM",
    "LibreTRELLIS2",
    "LibreDirect3DS2",
    # Calibrated native monocular 3D detection
    "LibreFCOS3D",
    # Promptable 3D detection (separately installed upstream runtime)
    "LibreDetAny3D",
    "LibreWildDet3D",
    "Libre3DMOOD",
    # Promptable-segmentation tier (optional, requires libreyolo[sam])
    "LibreSAM",
    "LibreSAM1",
    "LibreSAM2",
    "LibreEdgeTAM",
    "LibreSAM3",
    "LibreSAM31",
    "LibreMobileSAM",
    "LibrePicoSAM3",
    # Open-vocabulary detector tier (optional, requires libreyolo[openvocab])
    "LibreOpenVocab",
    "LibreGroundingDINO",
    "LibreOWLv2",
    "LibreOMDetTurbo",
    # Results
    "Results",
    "Boxes",
    "Boxes3D",
    "Actions",
    "Masks",
    "Keypoints",
    "Points",
    "Probs",
    "OBB",
    "Gaze",
    "SemanticMask",
    "PanopticSegmentation",
    "DepthMap",
    "FlowField",
    "AlbedoMap",
    "EdgeMap",
    "NormalMap",
    "RestoredImage",
    "GeneratedImage",
    "Gaussians",
    "Matte",
    "Meshes",
    "OCRRegions",
    "Embeddings",
    "Identities",
    "Gallery",
    "FaceGallery",
    "LibreFaceEmbedder",
    # Assets
    "SAMPLE_IMAGE",
    # Tracking
    "ByteTracker",
    "BoTSortTracker",
    "BoTSortConfig",
    "TrackConfig",
    "OCSortTracker",
    "OCSortConfig",
    # Ensembling
    "LibreEnsemble",
    "ExternalDetector",
    # Lazy-loaded
    "OnnxBackend",
    "QnnBackend",
    "OpenVINOBackend",
    "AxeleraBackend",
    "PaddleBackend",
    "TensorRTBackend",
    "TritonBackend",
    "create_triton_config",
    "NcnnBackend",
    "CoreMLBackend",
    "BaseExporter",
    "DetectionValidator",
    "SegmentationValidator",
    "PoseValidator",
    "SemanticValidator",
    "PanopticValidator",
    "DepthValidator",
    "NormalValidator",
    "EdgeValidator",
    "ValidationConfig",
    "DATASETS_DIR",
    "load_data_config",
    "check_dataset",
    # Distillation
    "Distiller",
    "get_distill_config",
]
