"""E2E test configuration and fixtures."""

import gc
import multiprocessing
import os
import re
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from tests.e2e.nightly_contract import (
    NIGHTLY_E2E_MARKERS,
    nightly_advanced_marker_conflicts,
    nightly_summary_line,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAIL_ON_NIGHTLY_SKIP_ENV = "LIBREYOLO_FAIL_ON_NIGHTLY_SKIP"
_NIGHTLY_MARKERS = NIGHTLY_E2E_MARKERS


def _repo_python_env() -> dict[str, str]:
    """Return an env that makes one-shot test scripts import local sources."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    paths = [str(_REPO_ROOT)]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


# ---------------------------------------------------------------------------
# Force 'spawn' multiprocessing to prevent CUDA + fork segfaults.
#
# Export tests (ONNX, TensorRT) initialise the CUDA context.  Training tests
# then create DataLoader workers — with the default 'fork' start method on
# Linux the workers inherit the parent's CUDA context, which is not fork-safe.
# When those workers exit their stale CUDA cleanup can corrupt the parent
# process, producing a segfault (typically exit code 139 / signal 11).
#
# 'spawn' starts workers from scratch so they never inherit CUDA state.
# ---------------------------------------------------------------------------
multiprocessing.set_start_method("spawn", force=True)


def _marker_expr_selects_nightly(marker_expr: str) -> bool:
    tokens = re.findall(r"\bnot\b|\b[A-Za-z_][A-Za-z0-9_]*\b", marker_expr)
    for index, token in enumerate(tokens):
        if token in _NIGHTLY_MARKERS and (index == 0 or tokens[index - 1] != "not"):
            return True
    return False


def pytest_itemcollected(item):
    """Reject advanced-feature tests accidentally enrolled in the default nightly."""
    conflicts = nightly_advanced_marker_conflicts(
        marker.name for marker in item.iter_markers()
    )
    if conflicts:
        joined = ", ".join(conflicts)
        raise pytest.UsageError(
            f"{item.nodeid} combines a default-nightly marker with opt-in marker(s): "
            f"{joined}"
        )


def pytest_report_header(config):
    """Print the versioned nightly contract when a nightly marker is selected."""
    marker_expr = getattr(config.option, "markexpr", "") or ""
    if _marker_expr_selects_nightly(marker_expr):
        return nightly_summary_line()
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Turn selected nightly skips into failures when the Make targets request it."""
    outcome = yield
    report = outcome.get_result()
    if os.environ.get(_FAIL_ON_NIGHTLY_SKIP_ENV, "").lower() not in {
        "1",
        "true",
        "yes",
    }:
        return
    if report.outcome != "skipped":
        return
    if not any(item.get_closest_marker(marker) for marker in _NIGHTLY_MARKERS):
        return

    reason = str(report.longrepr)
    report.outcome = "failed"
    # Pytest accepts a string longrepr here; keep the CI failure compact.
    report.longrepr = (
        f"Nightly-selected tests must execute, not skip.\nOriginal skip: {reason}"
    )


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------


def has_cuda():
    """Check if CUDA is available."""
    return torch.cuda.is_available()


def has_tensorrt():
    """Check if TensorRT is installed and usable."""
    if not has_cuda():
        return False
    try:
        import tensorrt as trt  # noqa: F401

        return True
    except ImportError:
        return False


def has_openvino():
    """Check if OpenVINO is installed and usable."""
    try:
        import openvino as ov

        _ = ov.__version__
        return True
    except ImportError:
        return False


def has_mnn():
    """Check if the MNN runtime and converter are installed."""
    try:
        from libreyolo.export.mnn import check_mnn_available

        check_mnn_available()
        return True
    except (ImportError, OSError):
        return False


def has_ncnn():
    """Check if ncnn is installed and usable."""
    try:
        import ncnn  # noqa: F401

        return True
    except ImportError:
        return False


def has_qnn():
    """Check if onnxruntime-qnn 2.x and onnxruntime are installed and usable."""
    try:
        from libreyolo.export.qnn import check_qnn_export_available

        check_qnn_export_available(precision="fp16")
        return True
    except (ImportError, OSError):
        return False


def has_rfdetr_deps():
    """Check if native RF-DETR dependencies are installed."""
    try:
        from libreyolo.models.rfdetr.model import LibreRFDETR  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Skip decorators
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(not has_cuda(), reason="CUDA not available")

requires_tensorrt = pytest.mark.skipif(
    not has_tensorrt(), reason="TensorRT not installed or CUDA not available"
)

requires_openvino = pytest.mark.skipif(
    not has_openvino(), reason="OpenVINO not installed (pip install openvino)"
)

requires_mnn = pytest.mark.skipif(
    not has_mnn(), reason="MNN not installed (pip install libreyolo[mnn])"
)

requires_ncnn = pytest.mark.skipif(
    not has_ncnn(), reason="ncnn not installed (pip install libreyolo[ncnn])"
)

requires_qnn = pytest.mark.skipif(
    not has_qnn(),
    reason="onnxruntime-qnn 2.x not installed (pip install libreyolo[qnn])",
)

requires_rfdetr = pytest.mark.skipif(
    not has_rfdetr_deps(),
    reason="native RF-DETR dependencies not installed (pip install libreyolo[rfdetr])",
)


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------


def cuda_cleanup():
    """Free GPU memory. Call after heavy tests."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Pre-spawned subprocess worker for CUDA isolation
#
# After hundreds of CUDA-heavy export + training tests, the CUDA driver state
# in the main pytest process becomes corrupted.  Any fork() / posix_spawn()
# from this process then triggers SIGSEGV (exit 139).
#
# Fix: fork a *worker* process at import time — before CUDA is ever used —
# so its CUDA context stays pristine.  Later, run_in_subprocess() sends
# commands to the worker via stdin/stdout pipes (no fork from the polluted
# main process).  The worker creates fresh subprocesses from its clean state.
# ---------------------------------------------------------------------------

_WORKER_SCRIPT = r"""
import json, os, subprocess, sys, tempfile

while True:
    line = sys.stdin.readline()
    if not line:
        break
    msg = json.loads(line)
    script_text, timeout = msg["s"], msg["t"]

    fd, path = tempfile.mkstemp(suffix=".py", prefix="ly_")
    os.write(fd, script_text.encode())
    os.close(fd)
    try:
        r = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout,
        )
        resp = {"rc": r.returncode, "o": r.stdout[-4000:], "e": r.stderr[-4000:]}
    except subprocess.TimeoutExpired:
        resp = {"rc": -1, "o": "", "e": f"Timed out after {timeout}s"}
    except Exception as exc:
        resp = {"rc": -1, "o": "", "e": str(exc)}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _start_worker():
    """Start the subprocess worker. Called once at import time."""
    import atexit
    import subprocess as _sp
    import sys as _sys
    import tempfile as _tmp

    fd, path = _tmp.mkstemp(suffix=".py", prefix="ly_worker_")
    import os as _os

    _os.write(fd, _WORKER_SCRIPT.encode())
    _os.close(fd)

    proc = _sp.Popen(
        [_sys.executable, path],
        stdin=_sp.PIPE,
        stdout=_sp.PIPE,
        stderr=_sp.DEVNULL,
        cwd=str(_REPO_ROOT),
        env=_repo_python_env(),
        text=True,
    )

    def _cleanup():
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=5)
        try:
            _os.unlink(path)
        except OSError:
            pass

    atexit.register(_cleanup)
    return proc


_worker_proc = _start_worker()


def run_in_subprocess(script: str, *, timeout: int = 300) -> str:
    """Run Python code in a fresh subprocess via the pre-spawned worker.

    The worker was forked at import time (clean CUDA state) and creates
    child processes on demand — no fork from the polluted main process.
    """
    import json
    import textwrap

    msg = json.dumps({"s": textwrap.dedent(script), "t": timeout})
    _worker_proc.stdin.write(msg + "\n")
    _worker_proc.stdin.flush()

    # Read response (blocking).  The +60 allows the worker to report a
    # timeout rather than us killing it.
    resp_line = _worker_proc.stdout.readline()
    if not resp_line:
        raise RuntimeError(
            "Subprocess worker died unexpectedly.  Check stderr for details."
        )

    resp = json.loads(resp_line)
    if resp["rc"] != 0:
        raise RuntimeError(
            f"Subprocess exited with code {resp['rc']}\n"
            f"--- stdout (last 2000 chars) ---\n{resp['o'][-2000:]}\n"
            f"--- stderr (last 2000 chars) ---\n{resp['e'][-2000:]}"
        )
    return resp["o"]


def run_direct_subprocess(script: str, *, timeout: int = 300) -> str:
    """Run Python code in a one-shot subprocess.

    Use this for families that do not need the long-lived clean worker used by
    ``run_in_subprocess()``.
    """
    import os
    import subprocess
    import sys
    import tempfile
    import textwrap

    fd, path = tempfile.mkstemp(suffix=".py", prefix="ly_direct_")
    os.write(fd, textwrap.dedent(script).encode())
    os.close(fd)
    try:
        result = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            cwd=str(_REPO_ROOT),
            env=_repo_python_env(),
            text=True,
            timeout=timeout,
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    if result.returncode != 0:
        raise RuntimeError(
            f"Subprocess exited with code {result.returncode}\n"
            f"--- stdout (last 2000 chars) ---\n{result.stdout[-2000:]}\n"
            f"--- stderr (last 2000 chars) ---\n{result.stderr[-2000:]}"
        )
    return result.stdout


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def cuda_device():
    """Return CUDA device string if available."""
    if has_cuda():
        return "cuda"
    pytest.skip("CUDA not available")


@pytest.fixture(scope="session")
def gpu_info():
    """Return GPU information for logging."""
    if not has_cuda():
        return {"available": False}

    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
    }


@pytest.fixture(scope="session")
def tensorrt_version():
    """Return TensorRT version if available."""
    if not has_tensorrt():
        pytest.skip("TensorRT not available")

    import tensorrt as trt

    return trt.__version__


@pytest.fixture(scope="session")
def sample_image():
    """Get a sample image for inference tests."""
    from libreyolo import SAMPLE_IMAGE

    return SAMPLE_IMAGE


@pytest.fixture(scope="session")
def parkour_fixture_image():
    """Test-only parity image whose exact pixels some numeric checks rely on."""
    from tests.fixture_images import PARKOUR_FIXTURE

    return PARKOUR_FIXTURE


@pytest.fixture(scope="function")
def temp_export_dir(tmp_path):
    """Create a temporary directory for export artifacts."""
    return tmp_path / "exports"


@pytest.fixture(autouse=True, scope="function")
def cleanup_gpu_memory():
    """Clear GPU memory before and after each test to prevent state corruption."""
    yield
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(scope="class")
def reset_gpu_state():
    """Force GPU state reset between test classes (useful for RF-DETR training)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()


# ---------------------------------------------------------------------------
# Model catalog — single source of truth
# ---------------------------------------------------------------------------
#
# Intentionally excluded: the Darknet-lineage museum families (yolo1, yolo2,
# yolo3, yolo4). The catalog drives test_val_coco128.py, whose gate
# (mAP50-95 >= 0.18) and auto-download route assume COCO-trained weights with a
# public HF download. These families do not fit that gate:
#   - yolo1 is Pascal VOC (20 classes, not COCO), so COCO-val mAP is meaningless
#     for it; its faithfulness is proven by the byte-exact converter check and
#     the dog/bicycle/car golden (tests/unit/test_yolo1.py::test_yolo1b_golden_*,
#     gated on LIBREYOLO1B_CKPT). Its pretrained tiny weights are unrecoverable
#     upstream, so there is no auto-download route to gate on at all.
#   - yolo2/3/4 are inference-only conversions, covered by the offline
#     synthetic-weight unit suites (tests/unit/test_darknet_families.py,
#     tests/unit/test_yolo1.py) plus the external numeric-parity script
#     (weights/parity_darknet.py).
# Adding any of them here would either fail the COCO gate or need a hand-staged
# weight the gated nightly cannot provision.

# (family, size, weights)
MODEL_CATALOG = [
    ("gtr", "s", "LibreGTRs.pt"),
    ("gtr", "m", "LibreGTRm.pt"),
    ("gtr", "l", "LibreGTRl.pt"),
    ("gtr", "x", "LibreGTRx.pt"),
    ("yolox", "n", "LibreYOLOXn.pt"),
    ("yolox", "t", "LibreYOLOXt.pt"),
    ("yolox", "s", "LibreYOLOXs.pt"),
    ("yolox", "m", "LibreYOLOXm.pt"),
    ("yolox", "l", "LibreYOLOXl.pt"),
    ("yolox", "x", "LibreYOLOXx.pt"),
    ("yolo7", "b", "LibreYOLO7b.pt"),
    ("yolo9", "t", "LibreYOLO9t.pt"),
    ("yolo9", "s", "LibreYOLO9s.pt"),
    ("yolo9", "m", "LibreYOLO9m.pt"),
    ("yolo9", "c", "LibreYOLO9c.pt"),
    ("yolo9_e2e", "t", "LibreYOLO9E2Et.pt"),
    ("yolo9_e2e", "s", "LibreYOLO9E2Es.pt"),
    ("yolo9_e2e", "m", "LibreYOLO9E2Em.pt"),
    ("yolo9_e2e", "c", "LibreYOLO9E2Ec.pt"),
    ("libreyolo26", "n", "LibreYOLO26n.pt"),
    ("libreyolo26", "s", "LibreYOLO26s.pt"),
    ("libreyolo26", "m", "LibreYOLO26m.pt"),
    ("libreyolo26", "l", "LibreYOLO26l.pt"),
    ("libreyolo26", "xl", "LibreYOLO26xl.pt"),
    ("yolonas", "s", "downloads/yolonas/yolo_nas_s_coco.pth"),
    ("yolonas", "m", "downloads/yolonas/yolo_nas_m_coco.pth"),
    ("yolonas", "l", "downloads/yolonas/yolo_nas_l_coco.pth"),
    ("rfdetr", "n", "LibreRFDETRn.pt"),
    ("rfdetr", "s", "LibreRFDETRs.pt"),
    ("rfdetr", "m", "LibreRFDETRm.pt"),
    ("rfdetr", "l", "LibreRFDETRl.pt"),
    ("dfine", "n", "LibreDFINEn.pt"),
    ("dfine", "s", "LibreDFINEs.pt"),
    ("dfine", "m", "LibreDFINEm.pt"),
    ("dfine", "l", "LibreDFINEl.pt"),
    ("dfine", "x", "LibreDFINEx.pt"),
    ("deim", "n", "weights/LibreDEIMn.pt"),
    ("deim", "s", "weights/LibreDEIMs.pt"),
    ("deim", "m", "weights/LibreDEIMm.pt"),
    ("deim", "l", "weights/LibreDEIMl.pt"),
    ("deim", "x", "weights/LibreDEIMx.pt"),
    ("deimv2", "atto", "LibreDEIMv2atto.pt"),
    ("deimv2", "femto", "LibreDEIMv2femto.pt"),
    ("deimv2", "pico", "LibreDEIMv2pico.pt"),
    ("deimv2", "n", "LibreDEIMv2n.pt"),
    ("deimv2", "s", "LibreDEIMv2s.pt"),
    ("deimv2", "m", "LibreDEIMv2m.pt"),
    ("deimv2", "l", "LibreDEIMv2l.pt"),
    ("deimv2", "x", "LibreDEIMv2x.pt"),
    ("tinyformer", "s", "LibreTinyFormers.pt"),
    ("tinyformer", "m", "LibreTinyFormerm.pt"),
    ("tinyformer", "l", "LibreTinyFormerl.pt"),
    ("tinyformer", "x", "LibreTinyFormerx.pt"),
    ("tinyformer", "xl", "LibreTinyFormerxl.pt"),
    ("detr", "r50", "LibreDETRr50.pt"),
    ("detr", "r50dc5", "LibreDETRr50dc5.pt"),
    ("detr", "r101", "LibreDETRr101.pt"),
    ("detr", "r101dc5", "LibreDETRr101dc5.pt"),
    ("lwdetr", "t", "LibreLWDETRt.pt"),
    ("lwdetr", "s", "LibreLWDETRs.pt"),
    ("lwdetr", "m", "LibreLWDETRm.pt"),
    ("lwdetr", "l", "LibreLWDETRl.pt"),
    ("lwdetr", "x", "LibreLWDETRx.pt"),
    ("faster_rcnn", "n", "LibreFasterRCNNn.pt"),
    ("faster_rcnn", "s", "LibreFasterRCNNs.pt"),
    ("faster_rcnn", "m", "LibreFasterRCNNm.pt"),
    ("faster_rcnn", "l", "LibreFasterRCNNl.pt"),
    ("retinanet", "r50", "LibreRetinaNetr50.pt"),
    ("retinanet", "r50v2", "LibreRetinaNetr50v2.pt"),
    ("ssd", "300", "LibreSSD300.pt"),
    ("mask_rcnn", "r50", "LibreMaskRCNNr50.pt"),
    ("centernet", "resdcn18", "LibreCenterNetresdcn18.pt"),
    ("centernet", "dla34", "LibreCenterNetdla34.pt"),
    ("fcos", "r50", "LibreFCOSr50.pt"),
    ("efficientdet", "d0", "LibreEfficientDetd0.pt"),
    ("efficientdet", "d1", "LibreEfficientDetd1.pt"),
    ("efficientdet", "d2", "LibreEfficientDetd2.pt"),
    ("efficientdet", "d3", "LibreEfficientDetd3.pt"),
    ("efficientdet", "d4", "LibreEfficientDetd4.pt"),
    ("deformable_detr", "r50ss", "LibreDeformableDETRr50ss.pt"),
    ("deformable_detr", "r50ssdc5", "LibreDeformableDETRr50ssdc5.pt"),
    ("deformable_detr", "r50", "LibreDeformableDETRr50.pt"),
    ("deformable_detr", "r50refine", "LibreDeformableDETRr50refine.pt"),
    (
        "deformable_detr",
        "r50twostage",
        "LibreDeformableDETRr50twostage.pt",
    ),
    ("dinodetr", "r50", "LibreDINODETRr50.pt"),
    ("dinodetr", "r50s5", "LibreDINODETRr50s5.pt"),
    ("dinodetr", "swinl", "LibreDINODETRswinl.pt"),
    ("ec", "s", "LibreECs.pt"),
    ("ec", "m", "LibreECm.pt"),
    ("ec", "l", "LibreECl.pt"),
    ("ec", "x", "LibreECx.pt"),
    ("rtdetr", "r18", "LibreRTDETRr18.pt"),
    ("rtdetr", "r34", "LibreRTDETRr34.pt"),
    ("rtdetr", "r50", "LibreRTDETRr50.pt"),
    ("rtdetr", "r50m", "LibreRTDETRr50m.pt"),
    ("rtdetr", "r101", "LibreRTDETRr101.pt"),
    ("rtdetrv2", "r18", "weights/LibreRTDETRv2r18.pt"),
    ("rtdetrv4", "s", "weights/LibreRTDETRv4s.pt"),
    ("picodet", "s", "LibrePICODETs.pt"),
    ("picodet", "m", "LibrePICODETm.pt"),
    ("picodet", "l", "LibrePICODETl.pt"),
    ("ppyoloe", "s", "LibrePPYOLOEs.pt"),
    ("ppyoloe", "m", "LibrePPYOLOEm.pt"),
    ("ppyoloe", "l", "LibrePPYOLOEl.pt"),
    ("ppyoloe", "x", "LibrePPYOLOEx.pt"),
    ("vit", "ti", "LibreViTti-cls.pt"),
    ("vit", "s", "LibreViTs-cls.pt"),
    ("vit", "b", "LibreViTb-cls.pt"),
    ("vit", "l", "LibreViTl-cls.pt"),
]

FLAGSHIP_FAMILIES = {"yolo9", "rfdetr"}

# One smallest inference case per public family. Keep this separate from
# MODEL_CATALOG: that catalog feeds validation/training tests, while this one is
# the general nightly contract that every family can load and run inference.
#
# Every entry must have a public auto-download route (LibreYOLO HF, or Deci's
# CDN for YOLO-NAS) so the gated nightly never depends on a hand-staged weight.
# L2CS/Gaze360 is intentionally excluded: its license forbids redistribution and
# it has no plain-HTTP route, so a skip-means-failure gate cannot provision it.
# Gaze inference stays covered by the non-gated per-family L2CS suite.
GENERAL_NIGHTLY_INFERENCE_MODELS = [
    ("gtr", "s", "LibreGTRs.pt"),
    ("yolox", "n", "LibreYOLOXn.pt"),
    ("yolo9", "t", "LibreYOLO9t.pt"),
    ("libreyolo26", "n", "LibreYOLO26n.pt"),
    ("yolo9_e2e", "t", "LibreYOLO9E2Et.pt"),
    ("yolonas", "s", "downloads/yolonas/yolo_nas_s_coco.pth"),
    ("rfdetr", "n", "LibreRFDETRn.pt"),
    ("dfine", "n", "LibreDFINEn.pt"),
    ("deim", "n", "weights/LibreDEIMn.pt"),
    ("deimv2", "atto", "LibreDEIMv2atto.pt"),
    ("tinyformer", "s", "LibreTinyFormers.pt"),
    ("ec", "s", "LibreECs.pt"),
    ("rtdetr", "r18", "LibreRTDETRr18.pt"),
    ("rtdetrv2", "r18", "weights/LibreRTDETRv2r18.pt"),
    ("rtdetrv4", "s", "weights/LibreRTDETRv4s.pt"),
    ("picodet", "s", "LibrePICODETs.pt"),
    ("rtmdet", "t", "LibreRTMDett.pt"),
    ("ppyoloe", "s", "LibrePPYOLOEs.pt"),
]

# Non-detect families keep task-specific opt-in checks outside the default
# nightly budget.
FCN_SEMANTIC_MODELS = [
    ("fcn", "r50", "LibreFCNr50.pt"),
]

# Semantic families do not belong in MODEL_CATALOG: that catalog feeds the
# COCO detection mAP gate. Keep task-appropriate public checkpoints separate.
DEEPLABV3_SEMANTIC_MODELS = [
    ("deeplabv3", "r50", "LibreDeepLabv3r50-sem.pt"),
    ("deeplabv3", "r101", "LibreDeepLabv3r101-sem.pt"),
    ("deeplabv3", "mv3", "LibreDeepLabv3mv3-sem.pt"),
]
DEEPLABV3_SMOKE_MODELS = [
    ("deeplabv3", "mv3", "LibreDeepLabv3mv3-sem.pt"),
]

# PP-LiteSeg, same reasoning: MODEL_CATALOG feeds the COCO detection mAP gate,
# which a dense semantic family fails by construction. All four released
# Cityscapes checkpoints, plus the smallest one as the smoke case. These
# weights are NON-COMMERCIAL (Cityscapes terms); the tests only run inference.
PPLITESEG_SEMANTIC_MODELS = [
    ("ppliteseg", "t50", "LibrePPLiteSegt50-sem.pt"),
    ("ppliteseg", "b50", "LibrePPLiteSegb50-sem.pt"),
    ("ppliteseg", "t75", "LibrePPLiteSegt75-sem.pt"),
    ("ppliteseg", "b75", "LibrePPLiteSegb75-sem.pt"),
]
PPLITESEG_SMOKE_MODELS = [
    ("ppliteseg", "t50", "LibrePPLiteSegt50-sem.pt"),
]

# OBB checkpoints do not belong in MODEL_CATALOG because that matrix feeds the
# COCO detection mAP and training gates. Keep the task-appropriate smoke case
# separate, as for the semantic-only matrices above. The representative N
# checkpoint has a public LibreYOLO auto-download route.
RTDETRV2_OBB_MODELS = [
    ("rtdetrv2", "n", "LibreRTDETRv2n-obb.pt"),
]

# RiO-DETRv2 is OBB-only; same reasoning as RT-DETRv2 OBB. Cover the DOTA
# default and the 800 px DIOR-R variant at the smallest size.
RIODETRV2_OBB_MODELS = [
    ("riodetrv2", "n", "LibreRiODETRv2n-obb.pt"),
    ("riodetrv2", "n", "LibreRiODETRv2n-obb-diorr.pt"),
]

# YOLO-NAS-R (rotated). Same reasoning as above: OBB stays out of
# MODEL_CATALOG. The weights are not on the LibreYOLO HF org (Deci's
# non-redistributable licence) but they do have a public auto-download route
# through Deci's CDN, which ``_has_libreyolo_download_route`` already accepts.
YOLONAS_OBB_MODELS = [
    ("yolonas", "s", "LibreYOLONASs-obb.pt"),
]

# V-JEPA 2 is a video family and does not belong in MODEL_CATALOG: that matrix
# feeds the COCO detection mAP and training gates, which a clip embedder fails
# by construction. It is also kept out of GENERAL_NIGHTLY_INFERENCE_MODELS,
# which is detect-only, so the general-nightly count in docs/testing.md is
# unchanged. The representative cases below are the two smallest artifacts:
# one encoder and one released probe.
# DEKR is bottom-up pose and does not belong in MODEL_CATALOG: that matrix feeds
# the COCO detection mAP and training gates, which a keypoint-only model fails
# by construction. It is also kept out of GENERAL_NIGHTLY_INFERENCE_MODELS,
# which is detect-only, so the general-nightly count in docs/testing.md is
# unchanged. The weights are not on the LibreYOLO HF org (no per-artifact
# redistribution grant was found) but they do have a public auto-download route
# through Deci's CDN, which ``_has_libreyolo_download_route`` already accepts.
DEKR_POSE_MODELS = [
    ("dekr", "w32", "LibreDEKRw32-pose.pt"),
]

VJEPA2_EMBED_MODELS = [
    ("vjepa2", "l256", "LibreVJEPA2l256-embed.pt"),
]
LEVJEPA_EMBED_MODELS = [
    ("levjepa", "l", "LibreLeVJEPAl-embed.pt"),
]
VJEPA2_CLASSIFY_MODELS = [
    ("vjepa2", "l256", "LibreVJEPA2l256-cls-ssv2.pt"),
]

# Derived lists (no manual maintenance)
YOLOX_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "yolox"]
YOLO9_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "yolo9"]
YOLO9E2E_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "yolo9_e2e"]
YOLONAS_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "yolonas"]
RFDETR_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "rfdetr"]
DFINE_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "dfine"]
DEIM_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "deim"]
DEIMV2_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "deimv2"]
DETR_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "detr"]
DEFORMABLE_DETR_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "deformable_detr"]
DINODETR_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "dinodetr"]
EC_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "ec"]
RTDETR_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "rtdetr"]
RTDETRV2_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "rtdetrv2"]
RTDETRV4_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "rtdetrv4"]
PICODET_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "picodet"]
PPYOLOE_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "ppyoloe"]
FASTER_RCNN_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "faster_rcnn"]
RETINANET_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "retinanet"]
SSD_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "ssd"]
MASK_RCNN_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "mask_rcnn"]
CENTERNET_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "centernet"]
FCOS_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "fcos"]
EFFICIENTDET_SIZES = [s for f, s, _ in MODEL_CATALOG if f == "efficientdet"]

ALL_MODELS = [(f, s) for f, s, _ in MODEL_CATALOG]
ALL_MODELS_WITH_WEIGHTS = MODEL_CATALOG
NON_RFDETR_MODELS = [(f, s) for f, s, _ in MODEL_CATALOG if f != "rfdetr"]

# Quick test set (for CI — smallest auto-available models only)
QUICK_TEST_MODELS = [("yolox", "n"), ("yolo9", "t"), ("rtdetr", "r18")]

# Full legacy export test set. Museum families with narrow, family-specific
# export contracts (Faster R-CNN, RetinaNet, SSD, Mask R-CNN, CenterNet, FCOS,
# EfficientDet) have dedicated runtime parity gates, so blocked formats must
# not attempt to export them merely because their public weights are in the
# catalog.
FULL_TEST_MODELS = [
    (family, size)
    for family, size in NON_RFDETR_MODELS
    if family
    not in {
        "faster_rcnn",
        "vit",
        "retinanet",
        "ssd",
        "mask_rcnn",
        "centernet",
        "fcos",
        "efficientdet",
    }
]

# RF-DETR test set (separate due to dependency)
RFDETR_TEST_MODELS = [(f, s) for f, s, _ in MODEL_CATALOG if f == "rfdetr"]

# RT-DETR test set (separate due to being transformer-based)
RTDETR_TEST_MODELS = [(f, s) for f, s, _ in MODEL_CATALOG if f == "rtdetr"]

FAMILY_MARKERS = {
    "alexnet": pytest.mark.alexnet,
    "yolox": pytest.mark.yolox,
    "yolo7": pytest.mark.yolo7,
    "yolo9": pytest.mark.yolo9,
    "yolo9_e2e": pytest.mark.yolo9_e2e,
    "libreyolo26": pytest.mark.libreyolo26,
    "yolonas": pytest.mark.yolonas,
    "rfdetr": pytest.mark.rfdetr,
    "detr": pytest.mark.detr,
    "deit": pytest.mark.deit,
    "deeplabv3": pytest.mark.deeplabv3,
    "lwdetr": pytest.mark.lwdetr,
    "faster_rcnn": pytest.mark.faster_rcnn,
    "retinanet": pytest.mark.retinanet,
    "ssd": pytest.mark.ssd,
    "mask_rcnn": pytest.mark.mask_rcnn,
    "fcn": pytest.mark.fcn,
    "ppliteseg": pytest.mark.ppliteseg,
    "centernet": pytest.mark.centernet,
    "fcos": pytest.mark.fcos,
    "efficientdet": pytest.mark.efficientdet,
    "deformable_detr": pytest.mark.deformable_detr,
    "dinodetr": pytest.mark.dinodetr,
    "hrnet": pytest.mark.hrnet,
    "dekr": pytest.mark.dekr,
    "dfine": pytest.mark.dfine,
    "domedetr": pytest.mark.domedetr,
    "deim": pytest.mark.deim,
    "deimv2": pytest.mark.deimv2,
    "tinyformer": pytest.mark.tinyformer,
    "ec": pytest.mark.ec,
    "gtr": pytest.mark.gtr,
    "rtdetr": pytest.mark.rtdetr,
    "riodetrv2": pytest.mark.riodetrv2,
    "rtdetrv2": pytest.mark.rtdetrv2,
    "rtdetrv4": pytest.mark.rtdetrv4,
    "picodet": pytest.mark.picodet,
    "ppyoloe": pytest.mark.ppyoloe,
    "rtmdet": pytest.mark.rtmdet,
    "l2cs": pytest.mark.l2cs,
    "fomo": pytest.mark.fomo,
    "vit": pytest.mark.vit,
    "vgg": pytest.mark.vgg,
    "swin": pytest.mark.swin,
}


def _normalize_marks(marks):
    """Normalize a mark or a collection of marks to a flat list."""
    if marks is None:
        return []
    if isinstance(marks, (list, tuple, set)):
        return [mark for mark in marks if mark is not None]
    return [marks]


def family_marks(family: str, marks=None):
    """Return pytest marks for a model family plus any extra marks."""
    return [FAMILY_MARKERS[family], *_normalize_marks(marks)]


def flagship_nightly_marks(family: str, *_):
    """Return the flagship nightly mark for YOLO9/RF-DETR parametrized cases."""
    if family in FLAGSHIP_FAMILIES:
        return pytest.mark.flagship_nightly
    return None


def rf1_flagship_nightly_marks(family: str, size: str, *_):
    """Return the RF1 nightly mark for one size per flagship family."""
    if (family, size) in {("yolo9", "t"), ("rfdetr", "n")}:
        return pytest.mark.flagship_nightly
    return None


def general_nightly_marks(*_):
    """Return the general nightly mark for broad inference parametrized cases."""
    return pytest.mark.general_nightly


def model_case(family: str, size: str, *, weights: str | None = None, marks=None):
    """Build a parametrized model case with family markers attached."""
    values = (family, size) if weights is None else (family, size, weights)
    return pytest.param(
        *values, marks=family_marks(family, marks), id=f"{family}-{size}"
    )


def model_cases(models, *, with_weights: bool = False, marks_resolver=None):
    """Attach family markers to a model matrix used in parametrized tests."""
    params = []
    for family, size, *rest in models:
        weights = rest[0] if with_weights else None
        marks = marks_resolver(family, size, *rest) if marks_resolver else None
        params.append(model_case(family, size, weights=weights, marks=marks))
    return params


QUICK_TEST_PARAMS = model_cases(QUICK_TEST_MODELS)
FULL_TEST_PARAMS = model_cases(FULL_TEST_MODELS)
RFDETR_TEST_PARAMS = model_cases(RFDETR_TEST_MODELS)
ALL_MODEL_WEIGHT_PARAMS = model_cases(
    ALL_MODELS_WITH_WEIGHTS,
    with_weights=True,
    marks_resolver=flagship_nightly_marks,
)
GENERAL_NIGHTLY_INFERENCE_PARAMS = model_cases(
    GENERAL_NIGHTLY_INFERENCE_MODELS,
    with_weights=True,
    marks_resolver=general_nightly_marks,
)
FCN_SEMANTIC_PARAMS = model_cases(
    FCN_SEMANTIC_MODELS,
    with_weights=True,
)
DEEPLABV3_SEMANTIC_PARAMS = model_cases(
    DEEPLABV3_SEMANTIC_MODELS,
    with_weights=True,
)
DEEPLABV3_SMOKE_PARAMS = model_cases(
    DEEPLABV3_SMOKE_MODELS,
    with_weights=True,
)
PPLITESEG_SEMANTIC_PARAMS = model_cases(
    PPLITESEG_SEMANTIC_MODELS,
    with_weights=True,
)
PPLITESEG_SMOKE_PARAMS = model_cases(
    PPLITESEG_SMOKE_MODELS,
    with_weights=True,
)
RTDETRV2_OBB_PARAMS = model_cases(
    RTDETRV2_OBB_MODELS,
    with_weights=True,
)
RIODETRV2_OBB_PARAMS = model_cases(
    RIODETRV2_OBB_MODELS,
    with_weights=True,
)
YOLONAS_OBB_PARAMS = model_cases(
    YOLONAS_OBB_MODELS,
    with_weights=True,
)


def get_model_weights(family: str, size: str) -> str:
    """Get the weight file name for a model family and size."""
    for f, s, w in MODEL_CATALOG:
        if f == family and s == size:
            return w
    raise ValueError(f"Unknown model: {family}-{size}")


@lru_cache(maxsize=None)
def _detect_local_weights_family(weights: str) -> str:
    """Detect a local checkpoint's family for skip-only environment validation."""
    from libreyolo import LibreYOLO

    model = LibreYOLO(weights)
    return model.FAMILY


@lru_cache(maxsize=None)
def _has_libreyolo_download_route(weights: str) -> bool:
    """Return whether a missing test weight has a public auto-download route.

    Accepts the canonical LibreYOLO HF mirror plus the upstream hosts that
    ``libreyolo.utils.download`` knows how to fetch from -- currently Deci's CDN
    for YOLO-NAS, whose proprietary weights are not mirrored on the LibreYOLO HF
    org. Weights with no public route at all (e.g. L2CS/Gaze360) still skip.
    """
    import libreyolo.models  # noqa: F401  (import registers model families)
    from libreyolo.models.base.model import BaseModel

    filename = Path(weights).name
    for cls in BaseModel._registry:
        try:
            url = cls.get_download_url(filename)
        except Exception:
            continue
        if url and (
            url.startswith("https://huggingface.co/LibreYOLO/")
            or "cloudfront.net" in url
            or ".deci.ai" in url
        ):
            return True
    return False


def require_test_weights(weights: str, expected_family: str | None = None) -> str:
    """Skip cleanly if a test depends on missing or obviously wrong local weights."""
    path = Path(weights)
    if path.parent != Path("."):
        if not path.exists():
            if _has_libreyolo_download_route(weights):
                return weights
            pytest.skip(f"Required local weights not found: {weights}")
        if expected_family is not None:
            try:
                detected_family = _detect_local_weights_family(str(path))
            except Exception as exc:
                pytest.skip(
                    f"Local weights are unusable for testing: {weights} ({exc})"
                )
            if detected_family != expected_family:
                pytest.skip(
                    "Local weights do not match the expected family: "
                    f"{weights} detected as '{detected_family}', expected '{expected_family}'"
                )
    return weights


def make_ids(models):
    """Generate test IDs like 'yolox-n' from (family, size, ...) tuples."""
    return [f"{m[0]}-{m[1]}" for m in models]


# ---------------------------------------------------------------------------
# Common utility functions for E2E tests
# ---------------------------------------------------------------------------


def compute_iou(box1, box2):
    """Compute IoU between two boxes in xyxy format.

    Simple Python implementation for test utilities (no torch dependency).
    For GPU-accelerated IoU, see libreyolo.utils.box_ops.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0


def match_detections(results1, results2, iou_threshold=0.5):
    """
    Match detections between two result sets.

    Returns:
        Tuple of (match_rate, matched_count, total_count)
    """
    if len(results1) == 0 and len(results2) == 0:
        return 1.0, 0, 0  # Perfect match (both empty)

    if len(results1) == 0 or len(results2) == 0:
        return 0.0, 0, max(len(results1), len(results2))

    boxes1 = results1.boxes.xyxy.cpu().numpy()
    classes1 = results1.boxes.cls.cpu().numpy()

    boxes2 = results2.boxes.xyxy.cpu().numpy()
    classes2 = results2.boxes.cls.cpu().numpy()

    matched = 0
    for box1, cls1 in zip(boxes1, classes1):
        for box2, cls2 in zip(boxes2, classes2):
            if cls1 == cls2:
                iou = compute_iou(box1, box2)
                if iou >= iou_threshold:
                    matched += 1
                    break

    total = max(len(boxes1), len(boxes2))
    match_rate = matched / total if total > 0 else 1.0

    return match_rate, matched, total


def load_model(model_type: str, size: str, device: str = "cuda"):
    """Load a model by type and size."""
    from libreyolo import LibreYOLO

    weights = require_test_weights(
        get_model_weights(model_type, size),
        expected_family=model_type,
    )
    return LibreYOLO(weights, device=device)


def results_are_acceptable(
    match_rate: float, count1: int, count2: int, threshold: float = 0.7
) -> bool:
    """
    Check if results are acceptable.

    Args:
        match_rate: Detection match rate
        count1: Number of detections in first result
        count2: Number of detections in second result
        threshold: Minimum acceptable match rate (default 0.7)
    """
    if match_rate >= threshold:
        return True

    det_diff = abs(count1 - count2)
    if det_diff <= 2 and count1 > 0:
        return True

    if count1 == 0 and count2 == 0:
        return True

    return False


# ---------------------------------------------------------------------------
# Shared export test helpers
# ---------------------------------------------------------------------------


def run_export_compare_test(
    model_type,
    size,
    sample_image,
    tmp_path,
    format,
    export_kwargs=None,
    match_threshold=0.7,
    device="cpu",
):
    """
    Common export -> inference -> compare flow.

    Returns (exported_path, pt_results, export_results).
    """
    from libreyolo import LibreYOLO

    pt_model = load_model(model_type, size, device=device)
    pt_results = pt_model(sample_image, conf=0.25)

    export_path = str(tmp_path / f"{model_type}_{size}.{format}")
    exported_path = pt_model.export(
        format=format,
        output_path=export_path,
        **(export_kwargs or {}),
    )

    exported_model = LibreYOLO(exported_path, device=device)
    export_results = exported_model(sample_image, conf=0.25)

    match_rate, matched, total = match_detections(pt_results, export_results)
    assert results_are_acceptable(
        match_rate,
        len(pt_results),
        len(export_results),
        threshold=match_threshold,
    ), (
        f"Results mismatch: PT={len(pt_results)}, {format}={len(export_results)}, "
        f"matched={matched}/{total}, rate={match_rate:.2%}"
    )

    return exported_path, pt_results, export_results


def run_consistency_test(
    model_type,
    size,
    sample_image,
    tmp_path,
    format,
    export_kwargs=None,
    device="cpu",
    n_runs=5,
):
    """Export model and verify consistent inference results across N runs."""
    from libreyolo import LibreYOLO

    pt_model = load_model(model_type, size, device=device)
    export_path = str(tmp_path / f"{model_type}_{size}.{format}")
    exported_path = pt_model.export(
        format=format, output_path=export_path, **(export_kwargs or {})
    )

    model = LibreYOLO(exported_path, device=device)
    results = [len(model(sample_image, conf=0.25)) for _ in range(n_runs)]
    assert len(set(results)) == 1, f"Inconsistent results across runs: {results}"


def run_metadata_round_trip_test(
    model_type,
    size,
    tmp_path,
    format,
    export_kwargs=None,
    device="cpu",
):
    """Export model and verify metadata is preserved when loading."""
    from libreyolo import LibreYOLO

    pt_model = load_model(model_type, size, device=device)
    export_path = str(tmp_path / f"{model_type}_{size}.{format}")
    exported_path = pt_model.export(
        format=format, output_path=export_path, **(export_kwargs or {})
    )

    loaded_model = LibreYOLO(exported_path, device=device)
    assert loaded_model.nb_classes == pt_model.nb_classes
    assert loaded_model.names == pt_model.names
