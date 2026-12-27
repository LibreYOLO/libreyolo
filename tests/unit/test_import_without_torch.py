"""Torch-free inference contract.

LibreYOLO supports a lightweight ONNX-only install (``pip install --no-deps
libreyolo`` plus ``numpy``/``opencv-python-headless``/``onnxruntime``) for
deployments that cannot afford the torch wheel. That contract is easy to break
by accident: any new module-level ``import torch`` on the ONNX path silently
re-introduces the dependency, and CI would never notice because CI installs
torch.

These tests run the torch-free path in a subprocess with ``torch`` and
``torchvision`` blocked by a meta-path finder, which is the only way to observe
the failure from a process that already has torch imported.

See https://github.com/LibreYOLO/libreyolo/discussions/711.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit


_BLOCK_TORCH_PREAMBLE = """
import sys, importlib.abc

BLOCKED = {"torch", "torchvision"}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ModuleNotFoundError("No module named '%s'" % root, name=root)
        return None

sys.meta_path.insert(0, _Blocker())
for _m in list(sys.modules):
    if _m.split(".")[0] in BLOCKED:
        del sys.modules[_m]
"""


def _repo_root() -> Path:
    import libreyolo

    return Path(libreyolo.__file__).resolve().parent.parent


def run_without_torch(body: str) -> subprocess.CompletedProcess:
    """Execute ``body`` in a subprocess where importing torch raises."""
    script = _BLOCK_TORCH_PREAMBLE + textwrap.dedent(body)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_repo_root())
    # Keep the child from inheriting a torch-enabled sitecustomize.
    env.pop("PYTHONSTARTUP", None)
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def _assert_ok(proc: subprocess.CompletedProcess) -> str:
    if proc.returncode != 0:
        pytest.fail(
            "torch-free subprocess failed\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc.stdout


@pytest.fixture(scope="module")
def _torch_free_preamble():
    """Run all lightweight torch-free import/postprocess checks in one subprocess."""
    proc = run_without_torch(
        """
        import json
        import numpy as np

        results = {}

        # 1. YOLO hint before any other libreyolo import
        try:
            from libreyolo import YOLO
        except ImportError as e:
            results["yolo_hint_err"] = str(e)
        else:
            raise AssertionError("YOLO resolved")
        import libreyolo
        results["has_yolo"] = hasattr(libreyolo, "YOLO")
        results["torch_after_hint"] = "torch" in sys.modules
        results["version"] = libreyolo.__version__
        results["torch_after_import"] = "torch" in sys.modules

        # 2. OnnxBackend import
        from libreyolo.backends.onnx import OnnxBackend
        results["onnx_backend_name"] = OnnxBackend.__name__
        results["torch_after_onnx_import"] = "torch" in sys.modules

        # 3. YOLO9 detect postprocess
        from libreyolo.backends.base import BaseBackend

        class _Dummy(BaseBackend):
            def __init__(self):
                super().__init__(
                    model_path="dummy", nb_classes=2, device="cpu", imgsz=640,
                    model_family="yolo9", names={0: "a", 1: "b"},
                    task="detect", supported_tasks=("detect",),
                )
            def _run_inference(self, blob):
                raise NotImplementedError

        backend = _Dummy()
        boxes = np.array(
            [[10., 10., 100., 100.],
             [12., 12., 102., 102.],
             [300., 300., 400., 400.]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        classes = np.array([0, 0, 1], dtype=np.int64)

        result = backend._build_result(
            boxes=boxes, max_scores=scores, class_ids=classes,
            orig_shape=(640, 640), image_path=None, iou=0.45,
            classes=None, max_det=300,
        )
        results["torch_after_postprocess"] = "torch" in sys.modules
        results["postprocess_count"] = len(result.boxes.xyxy)
        print("RESULT" + json.dumps(results))
        """
    )
    return json.loads(_assert_ok(proc).split("RESULT")[1])


def test_import_libreyolo_without_torch(_torch_free_preamble):
    """``import libreyolo`` must not pull torch."""
    assert _torch_free_preamble["torch_after_import"] is False
    assert _torch_free_preamble["version"]


def test_ultralytics_name_hint_without_torch(_torch_free_preamble):
    """``from libreyolo import YOLO`` explains itself without importing torch."""
    assert "LibreYOLO(" in _torch_free_preamble["yolo_hint_err"]
    assert _torch_free_preamble["has_yolo"] is False
    assert _torch_free_preamble["torch_after_hint"] is False


def test_onnx_backend_imports_without_torch(_torch_free_preamble):
    """The ONNX backend module must be importable torch-free."""
    assert _torch_free_preamble["onnx_backend_name"] == "OnnxBackend"
    assert _torch_free_preamble["torch_after_onnx_import"] is False


def test_yolo9_detect_postprocess_without_torch(_torch_free_preamble):
    """A yolo9 detect result must be buildable from numpy arrays, torch-free."""
    assert _torch_free_preamble["torch_after_postprocess"] is False
    assert _torch_free_preamble["postprocess_count"] == 2


def test_numpy_and_torch_nms_agree():
    """Parity guard: the numpy NMS must match torchvision's batched_nms.

    Runs in-process (torch available). If these ever diverge, the torch-free
    path silently returns different detections than the default path.
    """
    from torchvision.ops import batched_nms
    import torch

    from libreyolo.backends.base import _batched_nms_numpy

    rng = np.random.default_rng(0)
    for trial in range(25):
        n = int(rng.integers(1, 60))
        xy = rng.uniform(0, 500, size=(n, 2)).astype(np.float32)
        wh = rng.uniform(5, 120, size=(n, 2)).astype(np.float32)
        boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
        scores = rng.uniform(0, 1, size=n).astype(np.float32)
        class_ids = rng.integers(0, 3, size=n).astype(np.int64)

        keep_np = _batched_nms_numpy(boxes, scores, class_ids, 0.45)
        keep_pt = batched_nms(
            torch.from_numpy(boxes),
            torch.from_numpy(scores),
            torch.from_numpy(class_ids),
            0.45,
        ).tolist()

        assert keep_np == keep_pt, (
            f"trial {trial}: numpy NMS diverged from torchvision\n"
            f"numpy: {keep_np}\ntorch: {keep_pt}"
        )


# One family per distinct torch-conversion shape on the ONNX path:
#   yolo9  - NMS path, preprocess_numpy returns CHW
#   rtdetr - preprocess_numpy already returns NCHW (as_input, not as_batched_input)
#   dfine  - DETR lineage, NMS-free postprocess
#   rfdetr - ImageNet normalisation constants moved alongside the recipe
#   libreyolo26 - decoded boxes and scores as two outputs, centered letterbox
_FAMILY_CASES = [
    ("yolo9", "t", 128),
    ("libreyolo26", "n", 128),
    ("rtdetr", "r18", 128),
    ("dfine", "n", 256),
    ("rfdetr", "n", 128),
]


@pytest.fixture(scope="module")
def _onnx_torch_free_bundle(tmp_path_factory):
    """Export all test ONNX artifacts once and run every torch-free prediction in one subprocess."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import libreyolo
    from libreyolo.backends.onnx import OnnxBackend
    from libreyolo.cli.config import get_model_class
    from libreyolo.models.yolo9.model import LibreYOLO9

    root = tmp_path_factory.mktemp("torch_free_onnx")
    yolo9_4cls = Path(
        LibreYOLO9({}, size="t", nb_classes=4, device="cpu").export(
            format="onnx", imgsz=128, output_path=str(root / "yolo9t_4cls.onnx"), simplify=False
        )
    ).resolve()

    family_paths = {}
    for family, size, imgsz in _FAMILY_CASES:
        # `{}` (empty state dict), not None: None makes RF-DETR fetch its DINOv2
        # backbone over HTTP, and the PR gate blocks external network access.
        model = get_model_class(family)({}, size=size, device="cpu")
        family_paths[family] = (
            Path(
                model.export(
                    format="onnx",
                    imgsz=imgsz,
                    output_path=str(root / f"{family}_{size}.onnx"),
                    simplify=False,
                )
            ).resolve(),
            imgsz,
        )

    jobs = [
        {"key": "yolo9_all", "path": str(yolo9_4cls), "imgsz": 128, "max_det": 25, "classes": None, "r_box": 4, "r_conf": 6},
        {"key": "yolo9_filter", "path": str(yolo9_4cls), "imgsz": 128, "max_det": 25, "classes": [0], "r_box": 4, "r_conf": 6},
        *[
            {"key": f"family_{family}", "path": str(path), "imgsz": imgsz, "max_det": 10, "classes": None, "r_box": 3, "r_conf": 5}
            for family, (path, imgsz) in family_paths.items()
        ],
    ]
    jobs_json = json.dumps(jobs)
    body = f"""
        import json
        import numpy as np
        import libreyolo
        from libreyolo.backends.onnx import OnnxBackend

        jobs = json.loads({jobs_json!r})
        sessions = {{}}
        out = {{}}
        for job in jobs:
            path = job["path"]
            backend = sessions.get(path)
            if backend is None:
                backend = OnnxBackend(path)
                sessions[path] = backend
            kwargs = dict(imgsz=job["imgsz"], conf=0.0, max_det=job["max_det"])
            if job["classes"] is not None:
                kwargs["classes"] = job["classes"]
            res = backend.predict(libreyolo.SAMPLE_IMAGE, **kwargs)
            res = res[0] if isinstance(res, list) else res
            out[job["key"]] = {{
                "boxes": np.asarray(res.boxes.xyxy).round(job["r_box"]).tolist(),
                "conf": np.asarray(res.boxes.conf).round(job["r_conf"]).tolist(),
                "cls": np.asarray(res.boxes.cls).tolist(),
                "torch": "torch" in sys.modules,
            }}
        print("RESULT" + json.dumps(out))
    """
    free_all = json.loads(_assert_ok(run_without_torch(body)).split("RESULT")[1])

    # Compute the torch-enabled reference outputs in-process before cleaning up disk artifacts.
    ref_all = {}
    ref_sessions = {}
    for job in jobs:
        path = job["path"]
        backend = ref_sessions.get(path)
        if backend is None:
            backend = OnnxBackend(path)
            ref_sessions[path] = backend
        kwargs = dict(imgsz=job["imgsz"], conf=0.0, max_det=job["max_det"])
        if job["classes"] is not None:
            kwargs["classes"] = job["classes"]
        res = backend.predict(libreyolo.SAMPLE_IMAGE, **kwargs)
        res = res[0] if isinstance(res, list) else res
        ref_all[job["key"]] = {
            "boxes": np.asarray(res.boxes.xyxy).round(job["r_box"]).tolist(),
            "conf": np.asarray(res.boxes.conf).round(job["r_conf"]).tolist(),
            "cls": np.asarray(res.boxes.cls).tolist(),
        }

    ref_sessions.clear()
    for p in root.glob("*.onnx"):
        p.unlink(missing_ok=True)
    return free_all, ref_all


@pytest.mark.onnx
@pytest.mark.parametrize("classes", [None, [0]], ids=["all", "class-filter"])
def test_onnx_predict_matches_torch_path_end_to_end(_onnx_torch_free_bundle, classes):
    """The torch-free ONNX path must return exactly what the torch path returns."""
    free_all, ref_all = _onnx_torch_free_bundle
    key = "yolo9_all" if classes is None else "yolo9_filter"
    free, ref = free_all[key], ref_all[key]
    assert free["torch"] is False, "the torch-free run imported torch"
    assert free["boxes"], "expected detections to compare against"
    assert free["boxes"] == ref["boxes"]
    assert free["conf"] == ref["conf"]
    assert free["cls"] == ref["cls"]


@pytest.mark.onnx
@pytest.mark.parametrize("family,size,imgsz", _FAMILY_CASES)
def test_g0_g1_families_predict_without_torch(_onnx_torch_free_bundle, family, size, imgsz):
    """Each G0/G1 preprocess shape must run ONNX detect torch-free, and match."""
    free_all, ref_all = _onnx_torch_free_bundle
    key = f"family_{family}"
    free, ref = free_all[key], ref_all[key]
    assert free["torch"] is False, f"{family}: the torch-free run imported torch"
    assert free["boxes"], f"{family}: expected detections to compare against"
    assert free["boxes"] == ref["boxes"]
    assert free["conf"] == ref["conf"]
    assert free["cls"] == ref["cls"]
