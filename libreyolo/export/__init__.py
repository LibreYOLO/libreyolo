"""
Model export utilities for LibreYOLO.

Example::

    from libreyolo import LibreYOLO
    from libreyolo.export import BaseExporter, OnnxExporter

    model = LibreYOLO("LibreYOLO26l.pt")

    # Via factory
    BaseExporter.create("onnx", model)(simplify=True)

    # Or direct subclass
    OnnxExporter(model)(dynamic=True)

    # Or the model facade
    model.export(format="tensorrt", half=True)
"""

from .exporter import BaseExporter
from .qnn import (
    QNN_TARGETS,
    QnnTarget,
    export_qnn,
    resolve_qnn_precision,
    resolve_qnn_target,
)
from .rknn import (
    compare_rknn_outputs,
    export_rknn,
    run_rknn_simulator,
    verify_rknn_simulator_parity,
)
from .support import SupportEntry, get_support

__all__ = [
    "BaseExporter",
    "QNN_TARGETS",
    "QnnTarget",
    "SupportEntry",
    "compare_rknn_outputs",
    "export_qnn",
    "export_rknn",
    "get_support",
    "resolve_qnn_precision",
    "resolve_qnn_target",
    "run_rknn_simulator",
    "verify_rknn_simulator_parity",
]
