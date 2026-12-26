"""LibreYOLO wrapper for L2CS-Net gaze estimation (inference only).

L2CS-Net (Ahmednull/L2CS-Net, MIT, IEEE-ICIP 2022) is a two-stage gaze
estimator: a face detector locates faces, and a ResNet trunk with two
parallel angle-bin classification heads predicts pitch and yaw per face.
LibreYOLO embeds only the gaze head and a small protocol for plugging in
face detectors. Training and ground-truth-dataset validation are deliberately
out of scope here — train upstream at L2CS-Net.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar, Dict, Optional

import torch.nn as nn

from ..base.model import BaseModel
from .face import FaceDetector, resolve_face_detector
from .nn import build_l2cs, detect_size_from_state_dict


logger = logging.getLogger(__name__)


class LibreL2CS(BaseModel):
    """L2CS gaze estimator: image → (per-face face box + (pitch, yaw) radians)."""

    FAMILY = "l2cs"
    FILENAME_PREFIX = "LibreL2CS"
    WEIGHT_EXT = ".pt"
    # All L2CS variants take 448×448 face crops; the size code is the ResNet
    # depth (r18/r34/r50/r101/r152) matching upstream's ``arch`` enum.
    INPUT_SIZES: ClassVar[Dict[str, int]] = {
        "r18": 448,
        "r34": 448,
        "r50": 448,
        "r101": 448,
        "r152": 448,
    }
    SUPPORTED_TASKS = ("gaze",)
    DEFAULT_TASK = "gaze"
    NUM_BINS = 90

    # Per-checkpoint bin geometry: {num_bins: (bin_width_deg, offset_deg)}.
    # Gaze360 L2CS uses 90 bins of 4 deg spanning [-180, 180); MPIIGaze uses
    # 28 bins of 3 deg spanning [-42, 42). These decode constants are not
    # derivable from the bin count alone, so they are pinned per known
    # upstream training configuration.
    _BIN_GEOMETRY: ClassVar[Dict[int, tuple]] = {
        90: (4.0, -180.0),  # Gaze360
        28: (3.0, -42.0),  # MPIIGaze
    }

    # TTA, tiling, and validation all make no sense for two-stage gaze.
    TTA_ENABLED = False
    # Gaze runs through GazeInferenceRunner (per-face crops), never the
    # stacked single-forward predict path.
    SUPPORTS_BATCHED_PREDICT = False

    # State-dict fingerprint shared by every L2CS checkpoint.
    _SIGNATURE_KEYS = ("fc_yaw_gaze.weight", "fc_pitch_gaze.weight")

    # The L2CS Gaze360 checkpoint cannot be mirrored by LibreYOLO — the Gaze360
    # dataset license forbids redistributing models trained on it. Auto-download
    # therefore fetches it directly from the authors' official Google Drive
    # (best effort), falling back to manual instructions on any failure.
    _WEIGHTS_DRIVE_ID = "18S956r4jnHtSeT8z8t3z8AoJZjVnNqPJ"
    _WEIGHTS_URL = (
        "https://drive.google.com/file/d/18S956r4jnHtSeT8z8t3z8AoJZjVnNqPJ/view"
    )
    _GAZE360_LICENSE_URL = "https://github.com/erkil1452/gaze360/blob/master/LICENSE.md"
    _LICENSE_NOTICE_SHOWN = False

    # =========================================================================
    # Detection of weights belonging to this family
    # =========================================================================

    @classmethod
    def can_load(cls, weights_dict: dict) -> bool:
        if not all(key in weights_dict for key in cls._SIGNATURE_KEYS):
            return False
        yaw = weights_dict["fc_yaw_gaze.weight"]
        pitch = weights_dict["fc_pitch_gaze.weight"]
        return yaw.shape == pitch.shape

    @classmethod
    def detect_size(cls, weights_dict: dict) -> Optional[str]:
        return detect_size_from_state_dict(weights_dict)

    @classmethod
    def detect_nb_classes(cls, weights_dict: dict) -> Optional[int]:
        # L2CS itself doesn't classify objects; report a single "face" class so
        # the surrounding factory plumbing has a sensible value.
        return 1

    @staticmethod
    def _detect_num_bins(model_path) -> Optional[int]:
        """Infer the angle-bin count from a checkpoint's ``fc_yaw_gaze`` weight.

        Accepts a state-dict (the factory's pretrained path) or a file path.
        Returns None when the count cannot be determined.
        """
        state: Optional[dict] = None
        if isinstance(model_path, dict):
            state = model_path
        elif isinstance(model_path, (str, Path)):
            try:
                from ...utils.serialization import load_untrusted_torch_file

                resolved = BaseModel._resolve_weights_path(str(model_path))
                if not Path(resolved).exists():
                    return None
                loaded = load_untrusted_torch_file(
                    resolved, map_location="cpu", context="L2CS bin-count probe"
                )
                if isinstance(loaded, dict):
                    state = loaded.get("model", loaded.get("state_dict", loaded))
            except Exception:
                return None
        if not isinstance(state, dict):
            return None
        weight = state.get("fc_yaw_gaze.weight")
        if weight is not None and getattr(weight, "ndim", 0) >= 1:
            return int(weight.shape[0])
        return None

    @classmethod
    def get_download_url(cls, filename: str) -> None:
        # No plain-HTTP URL: the Gaze360 checkpoint lives on Google Drive
        # (large-file confirm-token flow), so auto-download is handled in
        # _load_weights via gdown rather than the shared requests-based path.
        # It is never mirrored on the LibreYOLO HF org — the Gaze360 license
        # forbids redistributing models derived from the dataset. Raise for
        # our own names so the factory reports that instead of "no URL".
        size = cls.detect_size_from_filename(filename)
        if size is None:
            return None
        if size != "r50":
            raise FileNotFoundError(
                f"{Path(filename).name}: upstream L2CS released only the "
                "ResNet-50 Gaze360 checkpoint (r50); pass a local checkpoint "
                f"for size {size}."
            )
        raise FileNotFoundError(
            f"{Path(filename).name}: LibreYOLO does not host L2CS weights (the "
            "Gaze360 license forbids redistribution). Pass the path to a local "
            "L2CSNet_gaze360.pkl, or use LibreL2CS('LibreL2CSr50.pt'), which "
            f"tries the upstream download: {cls._WEIGHTS_URL}"
        )

    @classmethod
    def supports_autodownload(cls, filename: str) -> bool:
        """Only the Gaze360 ResNet-50 checkpoint exists upstream, so only the
        r50 weight name can be fetched automatically (via gdown)."""
        return cls.detect_size_from_filename(filename) == "r50"

    @classmethod
    def _notify_license_once(cls) -> None:
        """Print the Gaze360 weights license once, before an auto-download."""
        if cls._LICENSE_NOTICE_SHOWN:
            return
        cls._LICENSE_NOTICE_SHOWN = True
        print(
            "\n"
            "----------------------------------------------------------------\n"
            "L2CS gaze weights are trained on the Gaze360 dataset and licensed\n"
            "for research / non-commercial use only, with no redistribution.\n"
            "By downloading them you accept those terms. Full license:\n"
            f"  {cls._GAZE360_LICENSE_URL}\n"
            "----------------------------------------------------------------\n"
        )

    @classmethod
    def _try_autodownload(cls, dest: Path) -> Optional[Path]:
        """Best-effort fetch of the Gaze360 ResNet-50 checkpoint via gdown.

        Returns the saved path on success, or None on any failure (gdown not
        installed, Drive quota throttling, network error) so the caller can
        fall back to manual instructions.
        """
        try:
            import gdown
        except ImportError:
            logger.info(
                "gdown is not installed — skipping L2CS auto-download. "
                'Enable it with:  pip install "libreyolo[gaze]"'
            )
            return None

        cls._notify_license_once()
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading L2CS Gaze360 weights from Google Drive ...")
        try:
            out = gdown.download(
                id=cls._WEIGHTS_DRIVE_ID, output=str(dest), quiet=False
            )
        except Exception as e:  # noqa: BLE001 - any failure -> manual fallback
            logger.warning("L2CS auto-download failed: %s", e)
            out = None
        if out and Path(out).exists():
            return Path(out)
        if dest.exists():  # drop a partial / HTML error page gdown may leave
            try:
                dest.unlink()
            except OSError:
                pass
        return None

    @classmethod
    def _weights_help(cls, requested: str) -> str:
        """Guidance shown when L2CS weights are missing and not auto-fetched."""
        return (
            f"L2CS gaze weights not found: {requested}\n\n"
            "LibreYOLO could not obtain the checkpoint automatically — gdown "
            "is not installed, or Google Drive throttled the download (it "
            "rate-limits popular files).\n\n"
            "To get the weights:\n"
            '  - Automatic:  pip install "libreyolo[gaze]"   then retry.\n'
            "  - Manual:     download 'L2CSNet_gaze360.pkl' (ResNet-50, "
            "Gaze360) from\n"
            f"                  {cls._WEIGHTS_URL}\n"
            "                and pass its path:  "
            "LibreL2CS(r'C:\\path\\to\\L2CSNet_gaze360.pkl')\n\n"
            "L2CS weights are not mirrored by LibreYOLO — the Gaze360 dataset "
            "license forbids redistribution. Research / non-commercial use "
            f"only:\n  {cls._GAZE360_LICENSE_URL}"
        )

    # =========================================================================
    # Construction
    # =========================================================================

    def __init__(
        self,
        model_path,
        size: str = "r50",
        nb_classes: int = 1,
        device: str = "auto",
        task: str | None = None,
        num_bins: int | None = None,
        face_detector: Optional[FaceDetector] = None,
        **kwargs,
    ):
        # The angle-bin count must match the checkpoint's head width exactly,
        # so infer it from the weights when possible; fall back to an explicit
        # num_bins, then to the Gaze360 default.
        detected_bins = self._detect_num_bins(model_path)
        self.num_bins = (
            detected_bins
            if detected_bins is not None
            else (num_bins if num_bins is not None else self.NUM_BINS)
        )
        if self.num_bins in self._BIN_GEOMETRY:
            self.bin_width_deg, self.offset_deg = self._BIN_GEOMETRY[self.num_bins]
        else:
            self.bin_width_deg, self.offset_deg = self._BIN_GEOMETRY[self.NUM_BINS]
            logger.warning(
                "L2CS checkpoint has %d angle bins; no known decode geometry "
                "for that bin count. Falling back to Gaze360 (4 deg / -180 deg) "
                "— decoded angles may be wrong. Use a 90-bin Gaze360 or 28-bin "
                "MPIIGaze checkpoint for correct results.",
                self.num_bins,
            )
        super().__init__(
            model_path=model_path,
            size=size,
            nb_classes=1,  # always 1 ("face"); ignore caller's nb_classes
            device=device,
            task=task,
            **kwargs,
        )
        self.names = {0: "face"}
        # Resolve the optional default face detector once at construction time.
        self.face_detector = (
            resolve_face_detector(face_detector) if face_detector is not None else None
        )

        # If we built with model_path=None, the BaseModel left the network in
        # training mode (intended for training-from-scratch flows). Gaze is
        # inference-only, so flip eval() unconditionally.
        self.model.eval()

        if model_path is not None and isinstance(model_path, (str, Path)):
            self._load_weights(str(model_path))

    # =========================================================================
    # BaseModel abstract surface — gaze uses GazeInferenceRunner instead
    # =========================================================================

    def _init_model(self) -> nn.Module:
        return build_l2cs(self.size, num_bins=self.num_bins)

    def _get_available_layers(self) -> Dict[str, nn.Module]:
        return {name: module for name, module in self.model.named_modules() if name}

    @staticmethod
    def _get_preprocess_numpy():
        import cv2
        import numpy as np

        from .utils import _IMAGENET_MEAN, _IMAGENET_STD

        mean = np.asarray(_IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        std = np.asarray(_IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

        def _preprocess_l2cs_numpy(
            img_rgb: np.ndarray, input_size: int | tuple[int, int] = 448
        ) -> tuple[np.ndarray, float]:
            if isinstance(input_size, (tuple, list)):
                h, w = int(input_size[0]), int(input_size[1])
            else:
                h = w = int(input_size)
            resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            arr = resized.astype(np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))
            arr = (arr - mean) / std
            return np.ascontiguousarray(arr, dtype=np.float32), 1.0

        return _preprocess_l2cs_numpy

    def _preprocess(self, *args, **kwargs):
        raise NotImplementedError(
            "LibreL2CS does not use the detection-shaped _preprocess hook; "
            "GazeInferenceRunner orchestrates face detection and cropping."
        )

    def _forward(self, *args, **kwargs):
        raise NotImplementedError(
            "LibreL2CS does not use the detection-shaped _forward hook; "
            "GazeInferenceRunner calls the underlying ResNet directly."
        )

    def _postprocess(self, *args, **kwargs):
        raise NotImplementedError(
            "LibreL2CS does not use the detection-shaped _postprocess hook; "
            "see libreyolo.models.l2cs.utils.bin_logits_to_angles."
        )

    def _strict_loading(self) -> bool:
        # Upstream L2CS checkpoints carry a vestigial ``fc_finetune`` layer that
        # this port omits. Non-strict loading lets those unused keys be ignored
        # on load instead of raising.
        return False

    def _load_weights(self, model_path: str) -> None:
        # No plain-HTTP download URL (see get_download_url). When the checkpoint
        # is missing, make a best-effort auto-download from the official Google
        # Drive, and fall back to manual instructions if that fails (gdown not
        # installed, Drive throttling, network error).
        path = Path(model_path)
        if path.exists():
            super()._load_weights(str(path))
            return
        alt = Path("weights") / path.name
        if alt.exists():
            super()._load_weights(str(alt))
            return
        # Only the published Gaze360 ResNet-50 checkpoint exists upstream, so
        # auto-download is offered for that size only.
        if self.size == "r50":
            downloaded = self._try_autodownload(alt)
            if downloaded is not None:
                super()._load_weights(str(downloaded))
                return
        raise FileNotFoundError(self._weights_help(model_path))

    # =========================================================================
    # Override the runner
    # =========================================================================

    @property
    def _runner(self):
        if getattr(self, "_runner_instance", None) is None:
            from .inference import GazeInferenceRunner

            self._runner_instance = GazeInferenceRunner(self)
        return self._runner_instance

    # =========================================================================
    # Train / val are explicitly out of scope
    # =========================================================================

    def train(self, *args, **kwargs):
        raise NotImplementedError(
            "Training is out of scope for LibreL2CS in LibreYOLO. "
            "Train upstream at https://github.com/Ahmednull/L2CS-Net and load the "
            "resulting state dict here."
        )

    def val(self, *args, **kwargs):
        raise NotImplementedError(
            "Validation against gaze ground-truth datasets (MPIIGaze, Gaze360) is "
            "out of scope for LibreL2CS in LibreYOLO. Evaluate upstream."
        )

    def export(self, format: str = "onnx", **kwargs) -> str:
        if format.lower() not in {
            "onnx",
            "torchscript",
            "executorch",
            "tensorrt",
            "openvino",
            "qnn",
        }:
            raise NotImplementedError(
                f"LibreL2CS export to {format!r} is not implemented. "
                "The gaze export contract supports ONNX, TorchScript, "
                "ExecuTorch, TensorRT, OpenVINO, and QNN only."
            )
        return super().export(format=format, **kwargs)
