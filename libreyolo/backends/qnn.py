"""Qualcomm QNN (ONNX Runtime QNN EPContext) inference backend for LibreYOLO."""

from __future__ import annotations

import json
import logging
import mmap
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..tasks import resolve_task
from ..utils.predict_args import normalize_classes
from ..utils.serialization import (
    reject_unsupported_input_kind,
    warn_on_metadata_schema_version,
)
from .base import (
    BaseBackend,
    ImageSize,
    MetadataImageSizeError,
    _imgsz_hw,
    _read_pose_metadata,
    _to_blob,
    classify_eval_kwargs,
)
from .metadata import parse_export_metadata

logger = logging.getLogger(__name__)

_QNN_EP_REGISTERED = False
_QNN_EP_NAME = "QNNExecutionProvider"
_SCAN_CHUNK_BYTES = 1024 * 1024
_SCAN_TAIL_BYTES = 128 * 1024
_SCAN_OVERLAP_BYTES = 64
_QNN_MARKERS = (b"QNNExecutionProvider", b"qnn_target", b"qnn_precision")


def _scan_onnx_markers(path: Path) -> tuple[bool, bool]:
    """Scan an ONNX file for EPContext and QNN markers without reading it whole."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return False, False
    if file_size <= 0:
        return False, False

    try:
        with path.open("rb") as fh:
            try:
                with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    has_ep_context = mm.find(b"EPContext") != -1
                    if has_ep_context:
                        has_qnn_marker = any(mm.find(m) != -1 for m in _QNN_MARKERS)
                        return True, has_qnn_marker
                    # ModelProto.metadata_props sits at the tail of an ONNX file.
                    tail_start = max(0, file_size - _SCAN_TAIL_BYTES)
                    has_qnn_marker = any(
                        mm.find(m, tail_start) != -1 for m in _QNN_MARKERS
                    )
                    return False, has_qnn_marker
            except (OSError, ValueError):
                # Fallback for non-mmapable streams/files: bounded chunk scan.
                fh.seek(0)
                has_ep_context = False
                has_qnn_marker = False
                overlap = b""
                while True:
                    chunk = fh.read(_SCAN_CHUNK_BYTES)
                    if not chunk:
                        break
                    window = overlap + chunk
                    if not has_ep_context and b"EPContext" in window:
                        has_ep_context = True
                    if not has_qnn_marker and any(m in window for m in _QNN_MARKERS):
                        has_qnn_marker = True
                    if has_ep_context and has_qnn_marker:
                        break
                    overlap = window[-_SCAN_OVERLAP_BYTES:]
                return has_ep_context, has_qnn_marker
    except OSError:
        return False, False


def is_qnn_onnx_model(model_path: str | Path) -> bool:
    """Return True when ``model_path`` is a QNN EPContext ONNX model.

    File contents decide routing even when an ordinary ONNX model happens
    to have a QNN-looking filename. Avoid protobuf decoding for files without
    a marker by scanning via mmap or bounded chunks first.
    """
    path = Path(model_path)
    if path.suffix.lower() != ".onnx" or not path.is_file():
        return False

    has_ep_context, has_qnn_marker = _scan_onnx_markers(path)
    if not (has_ep_context or has_qnn_marker):
        return False

    try:
        import onnx

        proto = onnx.load(str(path), load_external_data=False)
        meta = {prop.key: prop.value for prop in proto.metadata_props}
        if meta.get("format", "").lower() == "qnn" or "qnn_target" in meta:
            return True
        for node in proto.graph.node:
            if node.op_type == "EPContext":
                for attr in node.attribute:
                    if attr.name == "source":
                        src = attr.s.decode("utf-8", errors="ignore")
                        if "qnn" in src.lower():
                            return True
                # Some precompiled QNN EPContext graphs omit the source attr
                # but carry QNNExecutionProvider in ep_cache_context or metadata.
                if has_qnn_marker:
                    return True
        return False
    except (ImportError, OSError, ValueError, RuntimeError):
        # If onnx is absent in a minimal runtime environment, fall back to the
        # marker pair check (requires both EPContext and QNN marker).
        return has_ep_context and has_qnn_marker


def _register_qnn_runtime_ep(ort_module, qnn_ep_module) -> list:
    """Register QNNExecutionProvider once for inference and return its devices."""
    global _QNN_EP_REGISTERED
    ep_name = (
        qnn_ep_module.get_ep_name()
        if hasattr(qnn_ep_module, "get_ep_name")
        else getattr(qnn_ep_module, "EP_NAME", _QNN_EP_NAME)
    )
    if not _QNN_EP_REGISTERED:
        try:
            ort_module.register_execution_provider_library(
                ep_name, qnn_ep_module.get_library_path()
            )
        except Exception as exc:
            if "already registered" not in str(exc).lower():
                raise
        _QNN_EP_REGISTERED = True

    devices = [
        dev for dev in ort_module.get_ep_devices() if dev.ep_name == ep_name
    ]
    if not devices:
        raise RuntimeError(
            f"Registered {ep_name}, but onnxruntime.get_ep_devices() returned "
            "no matching QNN devices."
        )
    return devices


def _resolve_qnn_backend_path(qnn_ep_module, device: str) -> tuple[str, str]:
    """Select the QNN runtime backend library and canonical device label."""
    requested = str(device or "auto").strip().lower()
    if requested in {"auto", "htp", "npu", "qnn"}:
        return qnn_ep_module.get_qnn_htp_path(), "qnn:htp"
    if requested in {"cpu", "gpu"}:
        get_path = getattr(qnn_ep_module, f"get_qnn_{requested}_path", None)
        if get_path is None:
            raise ValueError(
                f"This onnxruntime-qnn build has no {requested.upper()} backend. "
                "Use device='htp' for Hexagon."
            )
        return get_path(), f"qnn:{requested}"
    raise ValueError(
        f"Unsupported QNN device {device!r}. Choose auto, htp, npu, cpu or gpu."
    )


class QnnBackend(BaseBackend):
    """Qualcomm QNN EPContext inference backend via ``onnxruntime-qnn``.

    Runs precompiled ``*_qnn.onnx`` (or Qualcomm AI Hub ``precompiled_qnn_onnx``)
    models on Qualcomm Hexagon HTP (on-device Snapdragon/Dragonwing) or through
    QNN's HTP host simulator on Linux/Windows x86_64.

    Args:
        model_path: Path to the QNN EPContext ``.onnx`` model file.
        nb_classes: Optional fallback number of classes when omitted from metadata.
        device: QNN backend selector: ``"auto"`` / ``"htp"`` / ``"npu"`` (default),
            ``"cpu"``, or ``"gpu"``.
        task: Optional canonical task override.
    """

    # QNN EPContext graphs are always compiled for one static input shape, so
    # restoration families pad and crop into it instead of running natively.
    fixed_input_shape = True


    def __init__(
        self,
        model_path: str,
        nb_classes: int | None = None,
        device: str = "auto",
        task: str | None = None,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"QNN model not found: {model_path}")

        if sys.platform == "darwin":
            raise ImportError(
                "QNN inference requires Linux or Windows: onnxruntime-qnn does "
                "not publish macOS wheels."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "QNN inference requires onnxruntime>=1.24.1 and onnxruntime-qnn>=2.0.0. "
                'Install with: pip install "libreyolo[qnn]"'
            ) from exc
        try:
            import onnxruntime_qnn as qnn_ep
        except ImportError as exc:
            raise ImportError(
                "QNN inference requires onnxruntime-qnn>=2.0.0. "
                'Install with: pip install "libreyolo[qnn]"'
            ) from exc

        devices = _register_qnn_runtime_ep(ort, qnn_ep)
        backend_path, resolved_device = _resolve_qnn_backend_path(qnn_ep, device)

        sess_options = ort.SessionOptions()
        sess_options.add_provider_for_devices(
            devices,
            {"backend_path": backend_path},
        )
        self.session = ort.InferenceSession(str(model_path), sess_options=sess_options)

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self._input_float_dtype = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
        }.get(input_meta.type)
        self.output_names = [output.name for output in self.session.get_outputs()]

        try:
            runtime_metadata = dict(
                self.session.get_modelmeta().custom_metadata_map or {}
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            runtime_metadata = {}

        if not runtime_metadata:
            try:
                import onnx

                proto = onnx.load(model_path, load_external_data=False)
                runtime_metadata = {p.key: p.value for p in proto.metadata_props}
            except (ImportError, OSError, ValueError, RuntimeError):
                pass

        default_nc = nb_classes if nb_classes is not None else 80
        (
            model_family,
            model_size,
            metadata_task,
            supported_tasks,
            default_task,
            names,
            embedded_nms,
            metadata_imgsz,
        ) = self._read_qnn_metadata(
            model_path, default_nc, runtime_metadata=runtime_metadata
        )
        pose_metadata = _read_pose_metadata(runtime_metadata)

        self.embedded_nms = embedded_nms
        self.embedded_nms_raw_output_index = (
            self.output_names.index("raw")
            if embedded_nms and "raw" in self.output_names
            else None
        )
        self.qnn_target = runtime_metadata.get("qnn_target")
        self.qnn_precision = runtime_metadata.get(
            "qnn_precision"
        ) or runtime_metadata.get("precision")

        self._raw_decoder = self._raw_head_decoder(
            runtime_metadata, model_family, metadata_task
        )
        input_shape = input_meta.shape
        self.input_layout = self._detect_input_layout(input_shape, runtime_metadata)
        self._static_batch = (
            int(input_shape[0])
            if input_shape and isinstance(input_shape[0], int) and input_shape[0] > 0
            else None
        )
        self._dynamic_batch_axis = self._static_batch is None
        self._dynamic_spatial_axes = False

        static_imgsz = self._read_static_input_imgsz(input_shape, self.input_layout)
        self._fixed_input_hw = (
            _imgsz_hw(static_imgsz) if static_imgsz is not None else None
        )
        if static_imgsz is not None:
            imgsz = static_imgsz
        elif metadata_imgsz is not None:
            imgsz = metadata_imgsz
        else:
            imgsz = 640

        resolved_task = resolve_task(
            explicit_task=task,
            checkpoint_task=metadata_task,
            default_task=default_task,
            supported_tasks=supported_tasks,
        )

        super().__init__(
            model_path=str(model_path),
            nb_classes=default_nc if names is None else len(names),
            device=resolved_device,
            imgsz=imgsz,
            model_family=model_family,
            names=names if names is not None else self.build_names(default_nc),
            model_size=model_size,
            task=resolved_task,
            supported_tasks=supported_tasks,
            default_task=default_task,
            **classify_eval_kwargs(runtime_metadata),
            letterbox_pad=runtime_metadata.get("letterbox_pad"),
            channels=runtime_metadata.get("channels"),
            num_bins=(
                int(runtime_metadata["num_bins"])
                if runtime_metadata.get("num_bins")
                else None
            ),
            bin_width_deg=(
                float(runtime_metadata["bin_width_deg"])
                if runtime_metadata.get("bin_width_deg")
                else None
            ),
            offset_deg=(
                float(runtime_metadata["offset_deg"])
                if runtime_metadata.get("offset_deg")
                else None
            ),
            **pose_metadata,
        )

    def _raw_head_decoder(self, meta, family, task):
        """Resolve the integer NPU head contract once, including output reordering."""
        layout = meta.get("output_layout")
        expected = {
            "yolo9": "yolo9_raw_heads_v1",
            "yolo9_e2e": "yolo9_raw_heads_v1",
            "picodet": "picodet_raw_heads_v1",
            "ppyoloe": "ppyoloe_raw_heads_v1",
            "yolonas": "yolonas_raw_heads_v1",
        }.get(family)
        if not layout:
            if self.qnn_precision == "w8a8" and expected:
                raise ValueError(f"Missing W8A8 output_layout for {family}.")
            return None
        if layout != expected or task != "detect":
            raise ValueError(
                f"Unsupported QNN output_layout {layout!r} for {family} {task}."
            )

        from ..postprocess.yolonas_raw import (
            check_output_windows,
            decode_raw_heads,
            raw_head_output_names,
        )

        try:
            strides = json.loads(meta["strides"])
            names = json.loads(meta["output_names"])
            windows = json.loads(meta["output_windows"])
            reg_max = int(meta["reg_max"])
            offset = float(meta["grid_cell_offset"])
            if (
                not isinstance(strides, list)
                or not strides
                or not all(
                    type(v) is int and v > 0 and v & (v - 1) == 0 for v in strides
                )
                or strides != sorted(set(strides), reverse=family == "ppyoloe")
                or not isinstance(windows, dict)
                or reg_max < 1
                or not np.isfinite(offset)
            ):
                raise ValueError("invalid strides, windows or decode constants")
            canonical = raw_head_output_names(layout, strides)
            if (
                not isinstance(names, list)
                or sorted(names) != sorted(canonical)
                or sorted(self.output_names) != sorted(canonical)
            ):
                raise ValueError("output names disagree with the raw head layout")
            windows = check_output_windows(layout, windows)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid QNN raw head metadata for {layout}: {exc}"
            ) from exc
        order = [self.output_names.index(name) for name in canonical]

        def decode(outputs):
            return decode_raw_heads(
                layout,
                [outputs[i] for i in order],
                strides=strides,
                reg_max=reg_max,
                grid_cell_offset=offset,
                output_windows=windows,
            )

        return decode

    @staticmethod
    def _detect_input_layout(input_shape, metadata: dict) -> str:
        declared = str(metadata.get("input_layout", "")).strip().lower()
        if declared in {"nhwc", "nchw"}:
            return declared
        if len(input_shape) == 4:
            c_nchw = input_shape[1]
            c_nhwc = input_shape[3]
            if (
                isinstance(c_nhwc, int)
                and c_nhwc in (1, 3)
                and not (isinstance(c_nchw, int) and c_nchw in (1, 3))
            ):
                return "nhwc"
        return "nchw"

    @staticmethod
    def _read_static_input_imgsz(input_shape, layout: str) -> ImageSize | None:
        if len(input_shape) != 4:
            return None
        h, w = (
            (input_shape[1], input_shape[2])
            if layout == "nhwc"
            else (input_shape[2], input_shape[3])
        )
        if not isinstance(h, int) or not isinstance(w, int) or h <= 0 or w <= 0:
            return None
        return h if h == w else (h, w)

    @staticmethod
    def _read_qnn_metadata(
        model_path: str,
        default_nb_classes: int,
        runtime_metadata: dict | None = None,
    ):
        try:
            meta = dict(runtime_metadata or {})
            warn_on_metadata_schema_version(
                meta,
                artifact=f"QNN metadata for {model_path}",
                logger=logger,
            )
            reject_unsupported_input_kind(
                meta, artifact=f"QNN metadata for {model_path}"
            )
            parsed = parse_export_metadata(
                meta,
                artifact=f"QNN metadata for {model_path}",
                default_nb_classes=default_nb_classes,
            )
        except (NotImplementedError, MetadataImageSizeError):
            raise
        except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
            logger.warning("Failed to read QNN metadata from %s: %s", model_path, exc)
            return (
                None,
                None,
                "detect",
                ("detect",),
                "detect",
                None,
                False,
                None,
            )

        return (
            parsed.model_family,
            parsed.model_size,
            parsed.task,
            parsed.supported_tasks,
            parsed.default_task,
            parsed.names
            if "names" in meta or "nc" in meta or "nb_classes" in meta
            else None,
            parsed.embedded_nms,
            parsed.imgsz,
        )

    def _supports_batched_inference(self) -> bool:
        return self._dynamic_batch_axis or (
            self._static_batch is not None and self._static_batch > 1
        )

    @staticmethod
    def _aihub_sources(source):
        images = source if isinstance(source, (list, tuple)) else (source,)
        if not images:
            raise ValueError("AI Hub requires at least one source image.")
        return images

    def prepare_aihub(
        self, source, *, output_dir: str | Path = ".", color_format: str = "auto"
    ) -> tuple[str, dict[str, list[np.ndarray]]]:
        """Prepare one local Qualcomm AI Hub bundle for an image or list of images.

        Return a new .onnx directory under output_dir and the inputs for
        qai_hub.submit_inference_job. Each image is a separate batch-one sample,
        in source order. The compiled context stays byte-identical.
        Nothing is uploaded. Requires a batch-one export with one embedded context binary.
        """
        import shutil
        import tempfile

        import onnx

        if self._static_batch != 1:
            raise ValueError("AI Hub preparation requires a batch=1 QNN export.")
        images = self._aihub_sources(source)
        model = onnx.load(self.model_path, load_external_data=False)
        graph = model.graph
        # Multiple EPContext nodes can share a single binary. Only the main
        # partition stores the bytes. Keep all host operators in the wrapper.
        partitions = [n for n in graph.node if n.op_type == "EPContext"]
        attributes = [{a.name: a for a in n.attribute} for n in partitions]
        embedded = [a for a in attributes if "ep_cache_context" in a]
        if len(embedded) != 1 or len(graph.input) != 1 or len(partitions[0].input) != 1:
            raise ValueError("AI Hub requires one QNN binary and a single image input.")
        context = partitions[0]
        attrs = embedded[0]
        if (
            "embed_mode" not in attrs
            or attrs["embed_mode"].i != 1
            or "ep_cache_context" not in attrs
            or not attrs["ep_cache_context"].s
            or any(t.external_data for t in graph.initializer)
        ):
            raise ValueError("AI Hub preparation requires a self-contained QNN export.")

        input_info = graph.input[0]
        tensor_type = input_info.type.tensor_type
        shape = tuple(d.dim_value for d in tensor_type.shape.dim)
        if (
            input_info.name != self.input_name
            or tensor_type.elem_type != onnx.TensorProto.FLOAT
        ):
            raise ValueError("AI Hub requires a matching static float32 image input.")
        scale = zero = None
        if context.input[0] != input_info.name:
            # Workbench supplies the context's integer input even when the
            # surrounding ONNX graph starts with a float QuantizeLinear.
            # Move only this boundary operation to the host.
            consumers = [n for n in graph.node if input_info.name in n.input]
            if (
                len(consumers) != 1
                or consumers[0].op_type != "QuantizeLinear"
                or len(consumers[0].input) != 3
                or consumers[0].input[0] != input_info.name
                or consumers[0].output[0] != context.input[0]
            ):
                raise ValueError("Unsupported QNN input graph for AI Hub.")
            quantizer = consumers[0]
            params = {t.name: t for t in graph.initializer}
            scale_name, zero_name = quantizer.input[1:]
            if scale_name not in params or zero_name not in params:
                raise ValueError(
                    "AI Hub requires constant input quantization parameters."
                )
            scale = onnx.numpy_helper.to_array(params[scale_name])
            zero = onnx.numpy_helper.to_array(params[zero_name])
            if (
                scale.size != 1
                or zero.size != 1
                or zero.dtype not in (np.uint8, np.uint16)
                or not np.isfinite(scale.item())
                or scale.item() <= 0
            ):
                raise ValueError(
                    "AI Hub requires scalar uint8 or uint16 input quantization."
                )
            input_info.name = context.input[0]
            input_info.type.tensor_type.elem_type = params[zero_name].data_type
            graph.node.remove(quantizer)

        values = []
        for image in images:
            tensor, *_ = self._preprocess(image, self.imgsz, color_format)
            value = self._format_input(self._fold_channels(_to_blob(tensor)))
            if value.shape != shape:
                raise ValueError(
                    f"AI Hub input has shape {value.shape}, expected {shape}."
                )
            if scale is not None:
                value = np.clip(
                    np.rint(value / scale) + zero, 0, np.iinfo(zero.dtype).max
                ).astype(zero.dtype)
            values.append(value)

        binary = attrs["ep_cache_context"].s
        attrs["ep_cache_context"].s = b"model.bin"
        for partition in attributes:
            if "embed_mode" in partition:
                partition["embed_mode"].i = 0
        del model.metadata_props[:]
        onnx.checker.check_model(model)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        bundle = Path(tempfile.mkdtemp(prefix="qnn_", suffix=".onnx", dir=output_dir))
        try:
            (bundle / "model.bin").write_bytes(binary)
            onnx.save(model, bundle / "model.onnx")
        except BaseException:
            shutil.rmtree(bundle, ignore_errors=True)
            raise
        return str(bundle), {input_info.name: values}

    def decode_aihub(
        self,
        source,
        outputs: Mapping[str, list[np.ndarray]],
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        classes: int | list[int] | None = None,
        max_det: int = 300,
        color_format: str = "auto",
    ):
        """Decode one AI Hub inference job without executing the model again.

        Pass the same image or ordered list used by prepare_aihub and the
        dictionary from job.download_output_data(). A list or tuple of images
        returns a list of Results, each with its own image geometry.
        """
        if self._static_batch != 1:
            raise ValueError("AI Hub decoding requires a batch=1 QNN export.")
        if not isinstance(outputs, Mapping) or set(outputs) != set(self.output_names):
            raise ValueError(f"Expected AI Hub output names {self.output_names}.")
        images = self._aihub_sources(source)
        specs = self.session.get_outputs()
        for spec in specs:
            samples = outputs[spec.name]
            if not isinstance(samples, (list, tuple)) or len(samples) != len(images):
                raise ValueError(
                    f"Expected {len(images)} AI Hub samples for {spec.name!r}."
                )

        classes = normalize_classes(classes)
        results = []
        for index, image in enumerate(images):
            arrays = [
                self._aihub_output(spec, outputs[spec.name][index], index)
                for spec in specs
            ]
            results.append(
                self._predict_single(
                    image,
                    inference_outputs=self._decode_outputs(arrays),
                    conf=conf,
                    iou=iou,
                    classes=classes,
                    max_det=max_det,
                    color_format=color_format,
                )
            )
        return results if isinstance(source, (list, tuple)) else results[0]

    @staticmethod
    def _aihub_output(spec, sample, index):
        value = np.asarray(sample)
        if value.ndim != len(spec.shape) or any(
            isinstance(dim, int) and dim > 0 and dim != actual
            for dim, actual in zip(spec.shape, value.shape)
        ):
            raise ValueError(
                f"AI Hub output {spec.name!r} sample {index} has shape {value.shape}, expected {spec.shape}."
            )
        if spec.type in {"tensor(float)", "tensor(float16)"} and not np.issubdtype(
            value.dtype, np.floating
        ):
            raise ValueError(
                f"Expected floating-point AI Hub output for {spec.name!r} sample {index}."
            )
        return value.copy()

    def _format_input(self, chunk: np.ndarray) -> np.ndarray:
        value = chunk
        if self.input_layout == "nhwc" and value.ndim == 4:
            value = np.transpose(value, (0, 2, 3, 1))
        input_dtype = getattr(self, "_input_float_dtype", None)
        if (
            input_dtype is not None
            and np.issubdtype(value.dtype, np.floating)
            and value.dtype != input_dtype
        ):
            value = value.astype(input_dtype)
        return np.ascontiguousarray(value)

    def _run_chunk(self, chunk: np.ndarray) -> list:
        value = self._format_input(chunk)
        outputs = self.session.run(None, {self.input_name: value})
        return self._decode_outputs(outputs)

    def _decode_outputs(self, outputs):
        if self._raw_decoder is not None:
            return self._raw_decoder(outputs)
        return [
            output.astype(np.float32)
            if isinstance(output, np.ndarray) and output.dtype == np.float16
            else output
            for output in outputs
        ]

    def _run_inference(self, blob: np.ndarray) -> list:
        """Run QNN EPContext inference with layout conversion and static-batch handling."""
        self._check_fixed_input_size(blob, "QNN")

        static_b = self._static_batch
        if static_b is None or blob.shape[0] == static_b:
            return self._run_chunk(blob)

        total = blob.shape[0]
        chunks: list[list[np.ndarray]] = []
        for start in range(0, total, static_b):
            piece = blob[start : start + static_b]
            actual = piece.shape[0]
            if actual < static_b:
                pad_shape = (static_b - actual, *piece.shape[1:])
                padded = np.concatenate(
                    [piece, np.zeros(pad_shape, dtype=piece.dtype)], axis=0
                )
                out = [np.asarray(arr)[:actual] for arr in self._run_chunk(padded)]
            else:
                out = [np.asarray(arr) for arr in self._run_chunk(piece)]
            chunks.append(out)

        return [
            np.concatenate([chunk[i] for chunk in chunks], axis=0)
            for i in range(len(chunks[0]))
        ]


__all__ = ["QnnBackend", "is_qnn_onnx_model"]
