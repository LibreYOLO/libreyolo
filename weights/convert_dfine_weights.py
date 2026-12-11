"""Convert upstream D-FINE and D-FINE-seg weights into LibreYOLO format.

Upstream releases ship as ``{"model": state_dict}`` (or ``{"ema": {"module": state_dict}, ...}``).
LibreYOLO checkpoints add metadata (``model_family``, ``nc``, ``size``, ``names``)
so the unified ``LibreYOLO()`` factory can route correctly without filename heuristics.

D-FINE's module names already match LibreYOLO's, so this is a metadata wrap:
no key remapping required.

Usage:
    python weights/convert_dfine_weights.py weights/dfine_n_coco.pth weights/LibreDFINEn.pt --size n
    python weights/convert_dfine_weights.py weights/dfine_s_coco.pth weights/LibreDFINEs.pt --size s
    python weights/convert_dfine_weights.py weights/dfine_m_coco.pth weights/LibreDFINEm.pt --size m
    python weights/convert_dfine_weights.py weights/dfine_l_coco.pth weights/LibreDFINEl.pt --size l
    python weights/convert_dfine_weights.py weights/dfine_x_coco.pth weights/LibreDFINEx.pt --size x

D-FINE-seg checkpoints (ArgoSA/D-FINE-seg) are detected from their head keys,
or forced with ``--task``: instance segmentation (``dfine_seg_{n,s,m,l,x}_coco.pt``,
``decoder.mask_decoder.*`` / ``decoder.mask_head.*``), Cityscapes semantic
segmentation (``dfine_sem_{n,s,m,l,x}_cityscapes.pt``, ``decoder.classifier.*``
with no DETR decoder) and COCO person keypoints (``dfine_kpts_s_coco.pt``,
``decoder.kpt_head.*``):

    python weights/convert_dfine_weights.py dfine_seg_n_coco.pt weights/LibreDFINEn-seg.pt --size n
    python weights/convert_dfine_weights.py dfine_sem_n_cityscapes.pt weights/LibreDFINEn-sem.pt --size n
    python weights/convert_dfine_weights.py dfine_kpts_s_coco.pt weights/LibreDFINEs-pose.pt --size s

The class count is read from the class head unless ``--nc`` is given. Class
names, the input canvas and the keypoint layout come from the D-FINE-seg
``meta`` block when the checkpoint has one. The decoder anchor buffers of
segment and pose checkpoints are dropped: D-FINE-seg rebuilds them at
inference, and the stored copies drifted under EMA.

Add ``--verify`` to load the converted weights into a LibreDFINE wrapper and
run a smoke inference, confirming round-trip integrity.
"""

from __future__ import annotations

import argparse

import torch

from _conversion_utils import (
    add_repo_root_to_path,
    extract_state_dict,
    load_checkpoint,
    save_checkpoint,
    wrap_libreyolo_checkpoint,
)


def convert_weights(
    input_path: str,
    output_path: str,
    size: str,
    nc: int | None = None,
    task: str | None = None,
) -> dict:
    add_repo_root_to_path()
    from libreyolo.models.dfine.model import ANCHOR_BUFFER_KEYS, LibreDFINE

    print(f"Loading upstream weights from {input_path}")
    raw = load_checkpoint(input_path)
    state_dict = dict(extract_state_dict(raw))
    print(f"Found {len(state_dict)} parameter entries")

    if task is None:
        task = LibreDFINE.detect_checkpoint_task(state_dict) or "detect"
        print(f"Auto-detected task: {task}")
    if nc is None:
        nc = LibreDFINE.detect_nb_classes(state_dict) or 80
        print(f"Class count from the class head: {nc}")

    metadata = LibreDFINE.upstream_checkpoint_metadata(raw)
    names = metadata.pop("names", None) or LibreDFINE.default_checkpoint_names(
        nc, task=task
    )
    if task == "pose" and "num_keypoints" not in metadata:
        metadata["num_keypoints"] = LibreDFINE.detect_num_keypoints(state_dict)
        metadata.setdefault("keypoint_dim", 3)
    if task in LibreDFINE.REGENERATED_ANCHOR_TASKS:
        dropped = [k for k in ANCHOR_BUFFER_KEYS if k in state_dict]
        for key in dropped:
            del state_dict[key]
        if dropped:
            print(f"Dropped regenerated buffers: {', '.join(dropped)}")

    libreyolo_ckpt = wrap_libreyolo_checkpoint(
        state_dict,
        model_family="dfine",
        size=size,
        nc=nc,
        names=names,
        task=task,
        **metadata,
    )

    save_checkpoint(libreyolo_ckpt, output_path)
    print(f"Saved LibreYOLO-format checkpoint to {output_path} (task={task}, nc={nc})")
    return libreyolo_ckpt


def verify_conversion(converted_path: str, size: str, task: str = "detect") -> bool:
    """Load via LibreDFINE wrapper and run a smoke forward pass."""
    add_repo_root_to_path()
    from libreyolo import LibreDFINE
    from libreyolo.utils.image_size import imgsz_to_hw

    print(f"\nLoading converted weights into LibreDFINE-{size} (task={task})...")
    m = LibreDFINE(converted_path, size=size, device="cpu", task=task)
    print(f"  family={m.FAMILY} size={m.size} nc={m.nb_classes} task={m.task}")

    height, width = imgsz_to_hw(m.input_size)
    m.model.eval()
    with torch.no_grad():
        out = m.model(torch.zeros(1, 3, height, width))
    if task == "semantic":
        assert out["semantic_logits"].shape == (1, m.nb_classes, height, width)
    else:
        assert out["pred_logits"].shape == (1, 300, m.nb_classes)
        assert out["pred_boxes"].shape == (1, 300, 4)
    if task == "segment":
        assert "pred_masks" in out, "segment conversion missing pred_masks output"
        assert out["pred_masks"].shape[:2] == (1, 300)
    if task == "pose":
        assert out["pred_kpts"].shape == (1, 300, m.num_keypoints, 4)
    print("  forward pass OK, shapes match")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert D-FINE weights to LibreYOLO format"
    )
    parser.add_argument("input", help="Upstream D-FINE checkpoint (.pth / .pt)")
    parser.add_argument("output", help="Output LibreYOLO checkpoint (.pt)")
    parser.add_argument(
        "--size",
        required=True,
        choices=["n", "s", "m", "l", "x"],
        help="Size code",
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=None,
        help="Number of classes (default: read from the class head)",
    )
    parser.add_argument(
        "--task",
        choices=["detect", "segment", "semantic", "pose"],
        default=None,
        help="Checkpoint task (default: auto-detect from the head keys)",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify round-trip after conversion"
    )
    args = parser.parse_args()

    ckpt = convert_weights(args.input, args.output, args.size, args.nc, args.task)
    if args.verify:
        verify_conversion(args.output, args.size, ckpt.get("task", "detect"))
