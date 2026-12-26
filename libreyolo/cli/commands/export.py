"""Export command: export a model to a deployment format."""

from pathlib import Path
from typing import Optional

import typer

from ..command_utils import (
    exit_if_out_of_range,
    exit_imgsz_error,
    exit_stage_error,
    exit_with_error,
    help_json_callback,
    is_device_op_error,
    is_imgsz_error,
    load_model_or_exit,
    parse_imgsz_str,
    resolve_model_or_exit,
)
from ..output import OutputHandler


def export_cmd(
    model: str = typer.Option(..., help="Model weights (.pt)"),
    format: str = typer.Option(
        "onnx",
        help=(
            "Export format: onnx, torchscript, executorch, tensorrt, openvino, "
            "paddle, mnn, rknn, axelera (Metis, INT8), qnn (Qualcomm Hexagon NPU), "
            "ncnn, tflite (alias: litert), coreml, coreai (Apple, macOS only)"
        ),
    ),
    name: Optional[str] = typer.Option(
        None,
        help=(
            "Target chip/architecture for RKNN (e.g. rk3588) or QNN "
            "(e.g. 79, sm8750, snapdragon-8-elite, x-elite, ventuno-q, qcs6490)"
        ),
    ),
    imgsz: Optional[str] = typer.Option(
        None,
        help="Input image size: 640 or 480x640 (HxW); 480,640 remains supported",
    ),
    batch: int = typer.Option(1, help="Export batch size"),
    half: bool = typer.Option(False, help="FP16 precision"),
    int8: bool = typer.Option(False, help="INT8 quantization"),
    quantize: Optional[str] = typer.Option(
        None,
        help=(
            "Precision: 16 (FP16), 8 (INT8) or 32 (FP32). QNN accepts fp16, w8a8 or "
            "w8a16 and defaults to FP16 on HTP v69+ without calibration data."
        ),
    ),
    dynamic: bool = typer.Option(False, help="Dynamic input shapes (ONNX)"),
    simplify: bool = typer.Option(True, help="ONNX graph simplification"),
    nms: bool = typer.Option(
        False,
        help="Embed NMS in the model (ONNX YOLO9 detection or CoreML)",
    ),
    conf: float = typer.Option(0.25, help="Confidence threshold for embedded NMS"),
    iou: float = typer.Option(0.45, help="IoU threshold for embedded NMS"),
    max_det: int = typer.Option(300, help="Maximum detections for ONNX embedded NMS"),
    opset: Optional[int] = typer.Option(
        None, help="ONNX opset version (auto if omitted)"
    ),
    data: Optional[str] = typer.Option(None, help="Calibration data for INT8"),
    fraction: Optional[float] = typer.Option(
        None,
        help="Fraction of calibration data (default: 1.0, or the measured fraction of an Axelera size recipe)",
    ),
    device: str = typer.Option("auto", help="Device for tracing"),
    allow_download_scripts: bool = typer.Option(
        False,
        "--allow-download-scripts",
        help="Allow embedded Python in dataset YAML download blocks",
    ),
    # Agent flags
    json_output: bool = typer.Option(False, "--json", help="JSON output to stdout"),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress stderr"),
    verbose: bool = typer.Option(False, help="Verbose export logging"),
    verify: bool = typer.Option(
        False,
        help=(
            "RKNN: compare Toolkit2's PC simulator with ONNX Runtime. Axelera: "
            "compare the quantized model with FP32 and write <stem>.parity.json. "
            "QNN: compare a reloaded detector with native detections on one image."
        ),
    ),
    verify_input: str | None = typer.Option(
        None, help="Local image for QNN detector verification (requires --verify)"
    ),
    help_json: bool = typer.Option(
        False,
        "--help-json",
        is_eager=True,
        callback=help_json_callback,
        help="Dump command schema as JSON",
    ),
) -> None:
    """Export a model to a deployment format."""
    out = OutputHandler(json_mode=json_output, quiet=quiet)
    exit_if_out_of_range(out, batch=batch, conf=conf, iou=iou, max_det=max_det)

    # Resolve format aliases (engine -> tensorrt, litert -> tflite) so JSON
    # output and messages always report the canonical format name.
    from libreyolo.export.exporter import BaseExporter

    fmt = format.lower()
    fmt = BaseExporter._aliases.get(fmt, fmt)

    qnn_target = None
    qnn_precision = None

    if fmt == "axelera" and (half or (quantize is not None and quantize.strip() != "8")):
        requested = "half" if half else f"quantize={quantize}"
        exit_with_error(
            out,
            "format_precision_unsupported",
            f"Axelera export is INT8 only; {requested} is not supported. Omit it "
            "(INT8 calibration is applied automatically).",
        )

    if fmt == "qnn":
        from libreyolo.export.qnn import resolve_qnn_precision, resolve_qnn_target

        try:
            qnn_target = resolve_qnn_target(name=name)
            qnn_precision = resolve_qnn_precision(
                quantize=quantize,
                half=half,
                int8=int8,
                target=qnn_target,
            )
        except ValueError as exc:
            code = "config_conflict" if "conflict" in str(exc).lower() or "combine" in str(exc).lower() else "config_range_error"
            exit_with_error(out, code, str(exc))
        qnn_explicit = (quantize, half, int8)
        half = qnn_precision == "fp16"
        int8 = qnn_precision in {"w8a8", "w8a16"}
    elif quantize is not None:
        precision = {"16": "fp16", "8": "int8", "32": "fp32"}.get(quantize.strip())
        if precision is None:
            exit_with_error(
                out,
                "config_range_error",
                f"quantize must be 16, 8 or 32, got {quantize!r}.",
            )
        if (half and precision != "fp16") or (int8 and precision != "int8"):
            exit_with_error(
                out,
                "config_conflict",
                f"quantize={quantize} conflicts with half={half}, int8={int8}.",
            )
        half, int8 = precision == "fp16", precision == "int8"

    if half and int8:
        out.warning("Both half and int8 were requested. Using INT8 precision.")
        half = False

    if nms and fmt not in {"onnx", "coreml"}:
        exit_with_error(
            out,
            "nms_unsupported_format",
            "Embedded NMS (--nms) is only supported for ONNX and CoreML, "
            f"not {fmt!r}.",
        )
    if nms and fmt == "onnx" and dynamic:
        out.warning("Embedded ONNX NMS uses a fixed batch-1 graph. Using dynamic=False.")
        dynamic = False
    if nms and fmt == "coreml" and max_det != 300:
        exit_with_error(
            out,
            "config_unsupported",
            "max_det is only supported for ONNX embedded NMS; CoreML embedded "
            "NMS does not expose max_det.",
        )
    if name is not None and fmt not in {"rknn", "qnn"}:
        exit_with_error(
            out,
            "config_unsupported",
            "--name is supported only with --format rknn or --format qnn.",
        )
    if verify_input is not None and (fmt != "qnn" or not verify):
        exit_with_error(
            out, "config_unsupported", "--verify-input requires --format qnn and --verify."
        )
    if verify and fmt not in {"rknn", "axelera", "qnn"}:
        exit_with_error(
            out,
            "config_unsupported",
            "--verify is currently supported only with --format rknn, axelera or qnn.",
        )
    if fmt == "axelera":
        # The format is INT8-only; report what is actually exported.
        int8 = True

    model_path = resolve_model_or_exit(out, model)

    if allow_download_scripts and data is not None:
        out.warning(
            "Dataset download scripts are enabled. Embedded Python from the dataset YAML may execute locally."
        )

    # Load model
    loaded_model = load_model_or_exit(
        out, model=model, model_path=model_path, device=device
    )

    if fmt == "qnn":
        # The default precision follows the support registry for this model.
        from libreyolo.export.qnn import resolve_qnn_precision_for_model

        q_quantize, q_half, q_int8 = qnn_explicit
        try:
            qnn_precision = resolve_qnn_precision_for_model(
                loaded_model.FAMILY,
                getattr(loaded_model, "task", "detect"),
                quantize=q_quantize,
                half=q_half,
                int8=q_int8,
                target=qnn_target,
                size=getattr(loaded_model, "size", None),
                calibration=data is not None or fraction is not None,
                warn=False,  # The exporter emits the warning once.
            )
        except ValueError as exc:
            exit_with_error(out, "format_precision_unsupported", str(exc))
        half = qnn_precision == "fp16"
        int8 = qnn_precision in {"w8a8", "w8a16"}

    # Build export kwargs
    export_kwargs: dict = {
        "half": half,
        "int8": int8,
        "dynamic": dynamic,
        "simplify": simplify,
        "opset": opset,
        "batch": batch,
        "device": device,
        "verbose": verbose,
    }
    if nms:
        export_kwargs["nms"] = True
        export_kwargs["conf"] = conf
        export_kwargs["iou"] = iou
        if fmt == "onnx":
            export_kwargs["max_det"] = max_det
    if fmt == "rknn":
        export_kwargs["name"] = name or "rk3588"
        export_kwargs["verify"] = verify
    if fmt == "qnn":
        assert qnn_target is not None
        assert qnn_precision is not None
        export_kwargs["name"] = qnn_target.name
        export_kwargs["quantize"] = qnn_precision
        if verify:
            export_kwargs["verify"] = True
            if verify_input is not None:
                export_kwargs["verify_input"] = verify_input
    if fmt == "axelera":
        export_kwargs["verify"] = verify
    parsed_imgsz = None
    if imgsz is not None:
        try:
            parsed_imgsz = parse_imgsz_str(imgsz)
        except ValueError as exc:
            exit_with_error(out, "invalid_imgsz", str(exc))
        export_kwargs["imgsz"] = parsed_imgsz
    if data is not None:
        export_kwargs["data"] = data
    if data is not None or int8:
        if fraction is not None:
            export_kwargs["fraction"] = fraction
        export_kwargs["allow_download_scripts"] = allow_download_scripts

    # Run export
    out.progress(f"Exporting {model} to {fmt}...")
    try:
        output_path = loaded_model.export(format=fmt, **export_kwargs)
    except ValueError as e:
        if parsed_imgsz is not None and is_imgsz_error(e):
            exit_imgsz_error(out, e)
        if "Unsupported export format" in str(e):
            exit_with_error(
                out,
                "export_format_unknown",
                str(e),
                suggestion="Run: libreyolo formats",
            )
        else:
            exit_stage_error(out, stage="Export", detail=e)
    except ImportError as e:
        exit_with_error(out, "export_dep_missing", str(e))
    except NotImplementedError as e:
        if is_device_op_error(e):
            exit_stage_error(out, stage="Export", detail=e)
        exit_with_error(out, "format_precision_unsupported", str(e))
    except Exception as e:
        if parsed_imgsz is not None and is_imgsz_error(e):
            exit_imgsz_error(out, e)
        exit_stage_error(out, stage="Export", detail=e)

    # File size
    export_path = Path(output_path)
    if export_path.is_file():
        size_mb = export_path.stat().st_size / (1024 * 1024)
    elif export_path.is_dir():
        size_mb = sum(
            f.stat().st_size for f in export_path.rglob("*") if f.is_file()
        ) / (1024 * 1024)
    else:
        size_mb = 0.0

    if parsed_imgsz is not None:
        if isinstance(parsed_imgsz, int):
            input_h = input_w = parsed_imgsz
        else:
            input_h, input_w = parsed_imgsz
    else:
        native = getattr(loaded_model, "_last_export_imgsz", None)
        if not isinstance(native, (int, tuple, list)):
            native = (
                loaded_model._get_input_size()
                if hasattr(loaded_model, "_get_input_size")
                else loaded_model.INPUT_SIZES.get(loaded_model.size, 640)
            )
        if isinstance(native, (tuple, list)):
            input_h, input_w = int(native[0]), int(native[1])
        else:
            input_h = input_w = native

    from ...utils.input_channels import model_channels

    channels = (
        2
        if isinstance(getattr(loaded_model, "input_profile", None), dict)
        else model_channels(loaded_model)
    )
    input_shape = (
        [batch, input_h, input_w, channels]
        if fmt == "qnn"
        else [batch, channels, input_h, input_w]
    )
    data_out = {
        "source_model": model,
        "model_family": loaded_model.FAMILY,
        "format": fmt,
        "output_path": str(output_path),
        "file_size_mb": round(size_mb, 1),
        "input_shape": input_shape,
        "dynamic": dynamic,
        "half": half,
        "int8": int8,
    }
    if fmt == "rknn":
        data_out["target"] = name or "rk3588"
        data_out["verified"] = verify
    if fmt == "qnn":
        assert qnn_target is not None
        assert qnn_precision is not None
        data_out["target"] = qnn_target.name
        data_out["precision"] = qnn_precision
        data_out["verified"] = verify
    if fmt == "axelera":
        data_out["target"] = "metis"
        data_out["verified"] = verify

    if not json_output:
        data_out["_human_text"] = (
            f"Exported {loaded_model.FAMILY}-{loaded_model.size} to {fmt.upper()}: "
            f"{output_path} ({size_mb:.1f} MB)\n"
            f"  Input: {input_shape}, "
            f"dynamic={dynamic}, half={half}, int8={int8}"
        )

        if fmt == "qnn":
            data_out["_human_text"] += (
                f"\n  Target: {qnn_target.description} ({qnn_target.name})"
                f"\n  Precision: {qnn_precision.upper()}"
                + ("\n  Detection verification passed" if verify else "")
            )

    out.result(data_out)
