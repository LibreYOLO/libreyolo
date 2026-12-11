"""Developer-only parity harness: D-FINE-seg semantic and keypoint heads.

Compares LibreDFINE against the original D-FINE-seg code
(https://github.com/ArgoHA/D-FINE-seg, Apache-2.0, commit 87169a0) on the
published checkpoints:

1. **Network:** the upstream ``build_model`` and ``LibreDFINEModel`` load the
   same state dict and get the same input. Semantic: logits of every size on
   the native 1024x2048 canvas, plus size n off the canvas. Keypoints:
   logits, boxes and keypoints of size s at 640x640, plus a 480x640 input
   with dynamic anchors.
2. **End to end:** the raw upstream file goes through ``LibreYOLO()`` (runtime
   auto-conversion), the upstream ``TorchModel`` predicts on the same frames,
   one already at the model canvas and the source frame. Pose gates on both:
   equal scores, and boxes and keypoints within float32 rounding of the
   pixel scaling (1e-3 px). Semantic gates on equal labels at the canvas; on
   the source frame it is reported only, because LibreYOLO resizes the
   logits to the frame before the argmax (its shared semantic contract).

The upstream code is not a LibreYOLO dependency; run it from an environment
that has both installed:

    DFINE_SEG_REPO=/path/to/D-FINE-seg \\
    DFINE_SEG_CKPT_DIR=/path/to/checkpoints \\
    python weights/parity_dfine_seg.py [--sizes n,s] [--image street.jpg]

``DFINE_SEG_CKPT_DIR`` holds ``dfine_sem_{n,s,m,l,x}_cityscapes.pt`` and
``dfine_kpts_s_coco.pt`` from https://huggingface.co/ArgoSA/D-FINE-seg. Any
``dfine_seg_{size}_coco.pt`` there is checked end to end as well (instance
segmentation: equal detections and scores, masks within 1e-4 of pixels).
Exits non-zero when a gated comparison fails.

Last run 2026-12-11 (CPU, torch 2.15): every network output 0.0; pose
scores and presence 0.0, pixels within 1.9e-4 px; semantic labels equal at
the canvas and 0.35% to 0.95% different on the source frames; segment n
scores 0.0, masks at least 99.996% equal.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from _conversion_utils import add_repo_root_to_path

add_repo_root_to_path()

from libreyolo import LibreYOLO  # noqa: E402
from libreyolo.models.dfine.model import ANCHOR_BUFFER_KEYS  # noqa: E402
from libreyolo.models.dfine.nn import LibreDFINEModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = (
    REPO_ROOT / "tests" / "data" / "parkour.jpg",
    REPO_ROOT / "libreyolo" / "assets" / "guggenheim-bilbao.jpg",
)
SEMANTIC_CANVAS = (1024, 2048)
POSE_CANVAS = (640, 640)

failures: list[str] = []


# Boxes and keypoints are scaled to pixels in float32, in another order than
# upstream does it: allow that rounding (6.1e-5 px at 640 px), nothing more.
PIXEL_TOLERANCE = 1e-3


def _gate(label: str, value: float, tolerance: float = 0.0) -> None:
    status = "ok" if value <= tolerance else "MISMATCH"
    print(f"  {label}: {value:.3e} {status}")
    if value > tolerance:
        failures.append(label)


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def _state_dict(path: Path) -> dict:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    state = loaded.get("model", loaded)
    # D-FINE-seg rebuilds these at inference; the stored copies drifted.
    return {k: v for k, v in state.items() if k not in ANCHOR_BUFFER_KEYS}


def network_parity(ckpt_dir: Path, sizes: list[str]) -> None:
    from dfine_seg.model.dfine import build_model

    print("Network parity")
    state = _state_dict(ckpt_dir / "dfine_kpts_s_coco.pt")
    upstream = build_model(
        "s", 1, False, "cpu", img_size=None, task="kpts", num_kpts=17, num_kpt_layers=2
    ).eval()
    upstream.load_state_dict(state, strict=True)
    for eval_size, input_hw in ((POSE_CANVAS, POSE_CANVAS), (None, (480, 640))):
        ours = LibreDFINEModel(
            "s", nb_classes=1, eval_spatial_size=eval_size, num_kpts=17
        )
        result = ours.load_state_dict(state, strict=False)
        assert not result.unexpected_keys, result.unexpected_keys
        assert set(result.missing_keys) <= set(ANCHOR_BUFFER_KEYS), result.missing_keys
        ours.eval()
        x = torch.rand(2, 3, *input_hw, generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            out_up, out_ours = upstream(x), ours(x)
        for key in ("pred_logits", "pred_boxes", "pred_kpts"):
            _gate(
                f"pose s {input_hw[0]}x{input_hw[1]} {key}",
                _max_diff(out_up[key], out_ours[key]),
            )

    for size in sizes:
        state = _state_dict(ckpt_dir / f"dfine_sem_{size}_cityscapes.pt")
        upstream = build_model(
            size, 19, False, "cpu", img_size=None, task="sem_seg"
        ).eval()
        upstream.load_state_dict(state, strict=True)
        ours = LibreDFINEModel(
            size, nb_classes=19, eval_spatial_size=SEMANTIC_CANVAS, semantic=True
        ).eval()
        ours.load_state_dict(state, strict=True)
        inputs = [SEMANTIC_CANVAS] + ([(512, 1024)] if size == "n" else [])
        for input_hw in inputs:
            x = torch.rand(1, 3, *input_hw, generator=torch.Generator().manual_seed(3))
            with torch.no_grad():
                diff = _max_diff(
                    upstream(x)["sem_seg_logits"], ours(x)["semantic_logits"]
                )
            _gate(f"semantic {size} {input_hw[0]}x{input_hw[1]} logits", diff)


def _views(bgr: np.ndarray, canvas: tuple[int, int]):
    import cv2

    height, width = canvas
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return [("canvas", resized), ("source", bgr)]


def _pil(bgr: np.ndarray):
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(bgr[..., ::-1]))


def end_to_end_parity(ckpt_dir: Path, sizes: list[str], images: list[Path]) -> None:
    import cv2
    from dfine_seg.infer.torch_model import TorchModel

    print("End-to-end parity (raw upstream file through LibreYOLO())")
    source = ckpt_dir / "dfine_kpts_s_coco.pt"
    upstream = TorchModel(str(source), conf_thresh=0.25, apply_nms=False, device="cpu")
    ours = LibreYOLO(str(source), device="cpu")
    assert ours.task == "pose" and ours.num_keypoints == 17, (
        ours.task,
        ours.num_keypoints,
    )
    for image in images:
        for tag, frame in _views(cv2.imread(str(image)), POSE_CANVAS):
            up = upstream(frame)[0]
            res = ours.predict(_pil(frame), conf=0.25, save=False)
            res = res[0] if isinstance(res, list) else res
            up_order = np.argsort(-up["scores"].numpy(), kind="stable")
            our_order = np.argsort(-res.boxes.conf.numpy(), kind="stable")
            label = f"pose {image.name} {tag}"
            if len(up_order) != len(our_order):
                print(
                    f"  {label}: {len(up_order)} vs {len(our_order)} detections MISMATCH"
                )
                failures.append(label)
                continue
            diffs = {
                "score": np.abs(
                    up["scores"].numpy()[up_order] - res.boxes.conf.numpy()[our_order]
                ),
                "box": np.abs(
                    up["boxes"].numpy()[up_order] - res.boxes.xyxy.numpy()[our_order]
                ),
                "keypoint": np.abs(
                    up["kpts"].numpy()[up_order][..., :3]
                    - res.keypoints.data.numpy()[our_order]
                ),
            }
            for name, diff in diffs.items():
                value = float(diff.max()) if diff.size else 0.0
                if name == "keypoint":
                    # Pixel x, y; the presence column must match exactly.
                    _gate(
                        f"{label} keypoint xy",
                        float(diff[..., :2].max()) if diff.size else 0.0,
                        PIXEL_TOLERANCE,
                    )
                    _gate(
                        f"{label} keypoint presence",
                        float(diff[..., 2].max()) if diff.size else 0.0,
                    )
                else:
                    _gate(
                        f"{label} {name}",
                        value,
                        PIXEL_TOLERANCE if name == "box" else 0.0,
                    )

    for size in sizes:
        source = ckpt_dir / f"dfine_sem_{size}_cityscapes.pt"
        upstream = TorchModel(str(source), device="cpu")
        ours = LibreYOLO(str(source), device="cpu")
        assert ours.task == "semantic", ours.task
        for image in images:
            for tag, frame in _views(cv2.imread(str(image)), SEMANTIC_CANVAS):
                up = upstream(frame)[0]["sem_seg"].long()
                res = ours.predict(_pil(frame), save=False)
                res = res[0] if isinstance(res, list) else res
                labels = res.semantic_mask.data.long()
                disagree = float((up != labels).float().mean())
                label = f"semantic {size} {image.name} {tag} label disagreement"
                if tag == "canvas":
                    _gate(label, disagree)
                else:
                    print(
                        f"  {label}: {disagree:.3e} (logits resized before the argmax)"
                    )


def segment_parity(ckpt_dir: Path, images: list[Path]) -> None:
    import cv2
    from dfine_seg.infer.torch_model import TorchModel

    for source in sorted(ckpt_dir.glob("dfine_seg_*_coco.pt")):
        upstream = TorchModel(
            str(source), conf_thresh=0.25, apply_nms=False, device="cpu"
        )
        ours = LibreYOLO(str(source), device="cpu")
        assert ours.task == "segment", ours.task
        for image in images:
            for tag, frame in _views(cv2.imread(str(image)), POSE_CANVAS):
                up = upstream(frame)[0]
                res = ours.predict(_pil(frame), conf=0.25, save=False)
                res = res[0] if isinstance(res, list) else res
                label = f"segment {ours.size} {image.name} {tag}"
                up_order = np.argsort(-up["scores"].numpy(), kind="stable")
                our_order = np.argsort(-res.boxes.conf.numpy(), kind="stable")
                if len(up_order) != len(our_order):
                    print(
                        f"  {label}: {len(up_order)} vs {len(our_order)} detections MISMATCH"
                    )
                    failures.append(label)
                    continue
                if not len(up_order):
                    continue
                scores = np.abs(
                    up["scores"].numpy()[up_order] - res.boxes.conf.numpy()[our_order]
                )
                _gate(f"{label} score", float(scores.max()))
                up_masks = np.asarray(up["masks"])[up_order] > 0.5
                our_masks = res.masks.data.numpy()[our_order] > 0.5
                _gate(
                    f"{label} mask disagreement",
                    float((up_masks != our_masks).mean()),
                    1e-4,
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="n,s,m,l,x", help="semantic sizes")
    parser.add_argument("--image", action="append", type=Path, help="extra test image")
    args = parser.parse_args()

    repo = os.environ.get("DFINE_SEG_REPO")
    ckpt_dir = os.environ.get("DFINE_SEG_CKPT_DIR")
    if not repo or not ckpt_dir:
        print("Set DFINE_SEG_REPO and DFINE_SEG_CKPT_DIR (see the module docstring).")
        return 2
    sys.path.insert(0, repo)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    sizes = [s for s in args.sizes.split(",") if s]
    images = list(DEFAULT_IMAGES) + list(args.image or [])

    network_parity(Path(ckpt_dir), sizes)
    end_to_end_parity(Path(ckpt_dir), sizes, images)
    segment_parity(Path(ckpt_dir), images)
    if failures:
        print(f"FAILED: {len(failures)} gated comparison(s): {', '.join(failures)}")
        return 1
    print("All gated comparisons passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
