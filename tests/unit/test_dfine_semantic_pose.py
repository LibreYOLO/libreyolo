"""Unit tests for the D-FINE-seg semantic and keypoint heads in LibreDFINE.

The real-weight parity against upstream D-FINE-seg lives in
``weights/parity_dfine_seg.py`` (it needs the upstream checkout and
checkpoints); these tests cover the wiring on tiny random models.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from libreyolo.models.dfine.encoder import HybridEncoder
from libreyolo.models.dfine.model import (
    ANCHOR_BUFFER_KEYS,
    CITYSCAPES_NAMES,
    SEMANTIC_INPUT_SIZE,
    LibreDFINE,
)
from libreyolo.models.dfine.nn import DFINEExportWrapper, LibreDFINEModel
from libreyolo.postprocess.dfine import (
    postprocess_pose,
    postprocess_semantic,
    semantic_logits_at,
)
from libreyolo.utils.serialization import wrap_libreyolo_checkpoint

pytestmark = pytest.mark.unit

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "weights"


def _has_onnxruntime() -> bool:
    return (
        importlib.util.find_spec("onnx") is not None
        and importlib.util.find_spec("onnxruntime") is not None
    )


def _semantic_net(nc=3, hw=(128, 256)):
    return LibreDFINEModel("n", nb_classes=nc, eval_spatial_size=hw, semantic=True)


def _pose_net(nc=1, num_kpts=17, hw=(640, 640)):
    return LibreDFINEModel("n", nb_classes=nc, eval_spatial_size=hw, num_kpts=num_kpts)


def _save(tmp_path, name, state_dict, **metadata):
    ckpt = wrap_libreyolo_checkpoint(
        state_dict, model_family="dfine", size="n", **metadata
    )
    path = tmp_path / name
    torch.save(ckpt, path)
    return path


# ---------------------------------------------------------------------------
# Routing: filenames and state dicts
# ---------------------------------------------------------------------------


def test_release_filenames_resolve_size_and_task():
    assert LibreDFINE.detect_size_from_filename("dfine_sem_n_cityscapes.pt") == "n"
    assert LibreDFINE.detect_size_from_filename("dfine_sem_x_cityscapes.pt") == "x"
    assert LibreDFINE.detect_size_from_filename("dfine_kpts_s_coco.pt") == "s"
    assert LibreDFINE.detect_task_from_filename("LibreDFINEn-sem.pt") == "semantic"
    assert LibreDFINE.detect_task_from_filename("LibreDFINEs-pose.pt") == "pose"


def test_state_dicts_are_claimed_and_sniffed_per_head():
    sem = _semantic_net(nc=3).state_dict()
    pose = _pose_net(nc=1, num_kpts=5).state_dict()
    seg = LibreDFINEModel(
        "n", nb_classes=2, eval_spatial_size=(640, 640), enable_mask_head=True
    ).state_dict()
    det = LibreDFINEModel("n", nb_classes=2, eval_spatial_size=(640, 640)).state_dict()

    assert LibreDFINE.can_load(sem)
    assert LibreDFINE.is_semantic_state_dict(sem)
    assert LibreDFINE.detect_checkpoint_task(sem) == "semantic"
    assert LibreDFINE.detect_nb_classes(sem) == 3

    assert LibreDFINE.can_load(pose)
    assert LibreDFINE.detect_checkpoint_task(pose) == "pose"
    assert LibreDFINE.detect_num_keypoints(pose) == 5

    # The dense head reuses the instance mask fuser; it must not read as segment
    # and the instance head must not read as semantic.
    assert not LibreDFINE.is_semantic_state_dict(seg)
    assert LibreDFINE.detect_checkpoint_task(seg) == "segment"
    assert not LibreDFINE.is_semantic_state_dict(det)
    assert LibreDFINE.detect_checkpoint_task(det) is None
    assert LibreDFINE.detect_num_keypoints(det) is None


def test_row_major_pos_embed_matches_upstream_on_square_grids():
    build = HybridEncoder.build_2d_sincos_position_embedding
    square_upstream = build(5, 5, 32)
    square_row_major = build(5, 5, 32, row_major=True)
    torch.testing.assert_close(square_row_major, square_upstream, rtol=0, atol=0)

    # On a 3x5 (h x w) grid, token y * w + x must carry row y and column x.
    pos = build(5, 3, 32, row_major=True)[0]
    omega = 1.0 / (10000.0 ** (torch.arange(8, dtype=torch.float32) / 8))
    y, x = 2, 4
    token = pos[y * 5 + x]
    torch.testing.assert_close(token[:8], torch.sin(y * omega))
    torch.testing.assert_close(token[16:24], torch.sin(x * omega))
    assert not torch.equal(build(5, 3, 32), pos[None])


# ---------------------------------------------------------------------------
# Forward shapes
# ---------------------------------------------------------------------------


def test_semantic_forward_shapes():
    net = _semantic_net(nc=3, hw=(128, 256))
    x = torch.randn(2, 3, 128, 256)

    net.train()
    out = net(x)
    assert set(out) == {"semantic_logits", "semantic_logits_aux"}
    assert out["semantic_logits"].shape == (2, 3, 128, 256)
    assert out["semantic_logits_aux"].shape == (2, 3, 128, 256)

    net.eval()
    with torch.no_grad():
        out = net(x)
    assert set(out) == {"semantic_logits"}
    assert out["semantic_logits"].shape == (2, 3, 128, 256)


def test_pose_eval_forward_emits_probability_columns():
    net = _pose_net(nc=1, num_kpts=17).eval()
    with torch.no_grad():
        out = net(torch.rand(1, 3, 640, 640))

    assert out["pred_logits"].shape == (1, 300, 1)
    assert out["pred_boxes"].shape == (1, 300, 4)
    kpts = out["pred_kpts"]
    assert kpts.shape == (1, 300, 17, 4)
    # x, y, then presence and visibility probabilities.
    assert kpts[..., 2:].min() >= 0 and kpts[..., 2:].max() <= 1


def test_export_wrapper_flattens_semantic_and_pose_outputs():
    sem = DFINEExportWrapper(_semantic_net(nc=3, hw=(128, 256))).eval()
    with torch.no_grad():
        logits = sem(torch.randn(1, 3, 128, 256))
    assert isinstance(logits, torch.Tensor) and logits.shape == (1, 3, 128, 256)

    pose = DFINEExportWrapper(_pose_net(num_kpts=17)).eval()
    with torch.no_grad():
        outs = pose(torch.rand(1, 3, 640, 640))
    assert [tuple(t.shape) for t in outs] == [(1, 300, 1), (1, 300, 4), (1, 300, 17, 4)]


# ---------------------------------------------------------------------------
# Postprocess
# ---------------------------------------------------------------------------


def test_semantic_postprocess_resizes_logits_before_argmax():
    torch.manual_seed(0)
    logits = torch.randn(1, 4, 8, 16)

    det = postprocess_semantic({"semantic_logits": logits}, original_size=(20, 10))

    expected = F.interpolate(
        logits, size=(10, 20), mode="bilinear", align_corners=False
    ).argmax(1)[0]
    assert det["semantic"].shape == (10, 20)
    assert torch.equal(det["semantic"], expected)
    # Same size: no resampling at all.
    torch.testing.assert_close(
        semantic_logits_at({"semantic_logits": logits}, (16, 8)), logits
    )


def test_pose_postprocess_scales_clamps_and_drops_empty_boxes():
    logits = torch.tensor([[[4.0], [3.0], [2.0], [-6.0]]])
    boxes = torch.tensor(
        [
            [
                [0.5, 0.5, 0.2, 0.4],  # inside the image
                [0.95, 0.5, 0.2, 0.2],  # crosses the right edge: clamped
                [1.5, 0.5, 0.2, 0.2],  # wholly outside: no area after clamping
                [0.5, 0.5, 0.2, 0.2],  # below the threshold
            ]
        ]
    )
    kpts = torch.zeros(1, 4, 2, 4)
    kpts[0, 0] = torch.tensor([[0.25, 0.5, 0.9, 0.1], [1.2, -0.1, 0.2, 0.7]])
    kpts[0, 1, :, 2] = 0.5

    det = postprocess_pose(
        {"pred_logits": logits, "pred_boxes": boxes, "pred_kpts": kpts},
        conf_thres=0.25,
        original_size=(200, 100),
    )

    assert det["num_detections"] == 2
    np.testing.assert_allclose(det["boxes"][0], [80.0, 30.0, 120.0, 70.0], atol=1e-4)
    np.testing.assert_allclose(det["boxes"][1], [170.0, 40.0, 200.0, 60.0], atol=1e-4)
    np.testing.assert_allclose(det["scores"], torch.sigmoid(logits[0, :2, 0]).numpy())
    assert det["keypoints"].shape == (2, 2, 3)
    # Pixels and the presence probability; keypoints are not clipped.
    np.testing.assert_allclose(
        det["keypoints"][0], [[50.0, 50.0, 0.9], [240.0, -10.0, 0.2]], atol=1e-4
    )


def test_pose_postprocess_empty_result_keeps_shapes():
    det = postprocess_pose(
        {
            "pred_logits": torch.full((1, 3, 1), -9.0),
            "pred_boxes": torch.full((1, 3, 4), 0.5),
            "pred_kpts": torch.zeros(1, 3, 5, 4),
        },
        conf_thres=0.5,
        original_size=(64, 48),
    )
    assert det["num_detections"] == 0
    assert det["boxes"].shape == (0, 4)
    assert det["keypoints"].shape == (0, 5, 3)


def test_backend_pose_parse_matches_native_postprocess():
    from libreyolo.backends.base import BaseBackend

    class _Backend(BaseBackend):
        def _run_inference(self, blob):
            raise NotImplementedError

    backend = _Backend(
        model_path="dummy",
        nb_classes=2,
        device="cpu",
        imgsz=640,
        model_family="dfine",
        names={0: "a", 1: "b"},
        task="pose",
        supported_tasks=("detect", "segment", "semantic", "pose"),
    )
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(1, 50, 2, generator=gen) * 3
    boxes = torch.rand(1, 50, 4, generator=gen) * torch.tensor([1.2, 1.2, 0.5, 0.5])
    kpts = torch.rand(1, 50, 7, 4, generator=gen)

    native = postprocess_pose(
        {"pred_logits": logits, "pred_boxes": boxes, "pred_kpts": kpts},
        conf_thres=0.3,
        original_size=(320, 240),
        max_det=40,
    )
    parsed = backend._parse_dfine_pose(
        [logits.numpy(), boxes.numpy(), kpts.numpy()], 320, 240, 0.3, max_det=40
    )
    p_boxes, p_scores, p_classes, p_masks, p_obb, p_kpts = parsed

    assert native["num_detections"] > 0
    assert p_masks is None and p_obb is None
    np.testing.assert_allclose(p_boxes, native["boxes"], atol=1e-4)
    np.testing.assert_allclose(p_scores, native["scores"], atol=1e-6)
    np.testing.assert_array_equal(p_classes, native["classes"])
    np.testing.assert_allclose(p_kpts, native["keypoints"], atol=1e-4)


def test_d_fine_seg_tasks_resize_like_upstream_in_pytorch_and_backends():
    """D-FINE-seg trains with OpenCV linear resizing; PIL's antialiased
    bilinear moved scores by up to 0.15 and lost detections on downscaled
    frames. Detect keeps the original D-FINE PIL resize."""
    from PIL import Image

    from libreyolo.backends.base import BaseBackend

    class _Backend(BaseBackend):
        def _run_inference(self, blob):
            raise NotImplementedError

    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (300, 500, 3), dtype=np.uint8))

    backend_tensor, _, _ = BaseBackend._preprocess_dfine(
        image, 640, "auto", cv2_resize=True
    )
    for task in ("pose", "segment"):
        model = LibreDFINE(None, size="n", device="cpu", task=task)
        tensor, _, size, ratio = model._preprocess(image)
        assert size == (500, 300) and ratio == 1.0
        assert torch.equal(tensor, backend_tensor)
    detect_tensor = LibreDFINE(None, size="n", device="cpu")._preprocess(image)[0]
    assert torch.equal(
        detect_tensor, BaseBackend._preprocess_dfine(image, 640, "auto")[0]
    )
    assert not torch.equal(detect_tensor, backend_tensor)

    sem = LibreDFINE(None, size="n", device="cpu", task="semantic")
    backend = _Backend(
        model_path="dummy",
        nb_classes=19,
        device="cpu",
        imgsz=(128, 256),
        model_family="dfine",
        names=dict(CITYSCAPES_NAMES),
        task="semantic",
        supported_tasks=("detect", "segment", "semantic", "pose"),
    )
    sem_tensor = sem._preprocess(image, input_size=(128, 256))[0]
    assert sem_tensor.shape == (1, 3, 128, 256)
    assert torch.equal(
        sem_tensor, backend._preprocess_semantic(image, (128, 256), "auto")[0]
    )


# ---------------------------------------------------------------------------
# Wrapper: defaults, loading, transfer
# ---------------------------------------------------------------------------


def test_fresh_semantic_and_pose_models_default_to_published_classes():
    sem = LibreDFINE(None, size="n", device="cpu", task="semantic")
    assert sem.nb_classes == 19
    assert sem.names == CITYSCAPES_NAMES
    assert sem.input_size == SEMANTIC_INPUT_SIZE
    assert sem.semantic_val_imgsz == SEMANTIC_INPUT_SIZE

    pose = LibreDFINE(None, size="n", device="cpu", task="pose")
    assert pose.nb_classes == 1
    assert pose.names == {0: "person"}
    assert pose.num_keypoints == 17
    assert pose.input_size == 640
    assert pose.semantic_val_imgsz is None


def test_unpublished_pose_sizes_fail_before_downloading():
    with pytest.raises(FileNotFoundError, match="size s only"):
        LibreDFINE.get_download_url("LibreDFINEn-pose.pt")
    assert LibreDFINE.get_download_url("LibreDFINEs-pose.pt").endswith(
        "LibreDFINEs-pose/resolve/main/LibreDFINEs-pose.pt"
    )
    assert LibreDFINE.get_download_url("LibreDFINEx-sem.pt").endswith(
        "LibreDFINEx-sem/resolve/main/LibreDFINEx-sem.pt"
    )


def test_pose_checkpoint_rebuilds_keypoint_head_and_regenerates_anchors(tmp_path):
    net = _pose_net(nc=2, num_kpts=5)
    state = net.state_dict()
    # Published checkpoints carry EMA-drifted anchors; the model keeps its own.
    state["decoder.anchors"] = state["decoder.anchors"] + 1.0
    path = _save(tmp_path, "LibreDFINEn-pose.pt", state, task="pose", nc=2)
    fresh_anchors = _pose_net(nc=2, num_kpts=5).decoder.anchors

    from libreyolo import LibreYOLO

    for model in (
        LibreDFINE(str(path), size="n", device="cpu", task="pose"),
        LibreYOLO(str(path), device="cpu"),
    ):
        assert model.task == "pose"
        assert model.nb_classes == 2
        assert model.num_keypoints == 5
        assert not model.model.training
        torch.testing.assert_close(model.model.decoder.anchors, fresh_anchors)
        torch.testing.assert_close(
            model.model.decoder.kpt_head[0].layers[2].weight,
            net.decoder.kpt_head[0].layers[2].weight,
        )


def test_detect_checkpoint_keeps_its_stored_anchors(tmp_path):
    net = LibreDFINEModel("n", nb_classes=2, eval_spatial_size=(640, 640))
    state = net.state_dict()
    state["decoder.anchors"] = state["decoder.anchors"] + 1.0
    path = _save(tmp_path, "LibreDFINEn.pt", state, task="detect", nc=2)

    model = LibreDFINE(str(path), size="n", device="cpu")

    torch.testing.assert_close(model.model.decoder.anchors, state["decoder.anchors"])


def test_semantic_checkpoint_routes_and_refuses_other_tasks(tmp_path):
    from libreyolo import LibreYOLO

    net = _semantic_net(nc=3, hw=SEMANTIC_INPUT_SIZE)
    path = _save(tmp_path, "custom.pt", net.state_dict(), task="semantic", nc=3)

    with pytest.raises(RuntimeError, match="task='semantic'"):
        LibreDFINE(str(path), size="n", device="cpu", task="detect")

    loaded = LibreYOLO(str(path), device="cpu")
    assert isinstance(loaded, LibreDFINE)
    assert loaded.task == "semantic"
    assert loaded.nb_classes == 3
    assert not loaded.model.training


def test_detect_weights_need_the_transfer_flag_for_pose_and_semantic(tmp_path):
    det = LibreDFINEModel("n", nb_classes=2, eval_spatial_size=(640, 640))
    det_state = det.state_dict()
    path = _save(tmp_path, "LibreDFINEn.pt", det_state, task="detect", nc=2)

    with pytest.raises(RuntimeError, match="allow_detect_to_pose_transfer"):
        LibreDFINE(str(path), size="n", device="cpu", task="pose")
    pose = LibreDFINE(
        str(path),
        size="n",
        device="cpu",
        task="pose",
        allow_detect_to_pose_transfer=True,
    )
    assert pose.task == "pose"
    assert hasattr(pose.model.decoder, "kpt_head")
    torch.testing.assert_close(
        pose.model.state_dict()["decoder.dec_score_head.0.weight"],
        det_state["decoder.dec_score_head.0.weight"],
    )

    with pytest.raises(RuntimeError, match="allow_detect_to_semantic_transfer"):
        LibreDFINE(str(path), size="n", device="cpu", task="semantic")
    sem = LibreDFINE(
        str(path),
        size="n",
        device="cpu",
        task="semantic",
        allow_detect_to_semantic_transfer=True,
    )
    assert sem.task == "semantic"
    for key in (
        "backbone.stem.stem1.conv.weight",
        "encoder.lateral_convs.0.conv.weight",
    ):
        torch.testing.assert_close(sem.model.state_dict()[key], det_state[key])


def test_segment_weights_seed_the_semantic_mask_fuser(tmp_path):
    seg = LibreDFINEModel(
        "n", nb_classes=2, eval_spatial_size=(640, 640), enable_mask_head=True
    )
    seg_state = seg.state_dict()
    path = _save(tmp_path, "LibreDFINEn-seg.pt", seg_state, task="segment", nc=2)

    sem = LibreDFINE(
        str(path),
        size="n",
        device="cpu",
        task="semantic",
        allow_detect_to_semantic_transfer=True,
    )

    fuser = [k for k in seg_state if k.startswith("decoder.mask_decoder.")]
    assert fuser
    sem_state = sem.model.state_dict()
    for key in fuser:
        torch.testing.assert_close(sem_state[key], seg_state[key])


@pytest.mark.parametrize(
    ("module_name", "class_name", "size"),
    [
        ("libreyolo.models.dfine.model", "LibreDFINE", "n"),
        ("libreyolo.models.deim.model", "LibreDEIM", "n"),
        ("libreyolo.models.ec.model", "LibreEC", "s"),
        ("libreyolo.models.loopdvr.model", "LibreLoopDVR", "s"),
    ],
)
def test_class_count_rebuild_on_load_leaves_the_model_in_eval(
    tmp_path, module_name, class_name, size
):
    """The factory builds with 80 classes and lets the loader rebuild for the
    checkpoint's count; the rebuilt module must not stay in training mode
    (dropout and training-only decoder paths changed predictions)."""
    cls = getattr(importlib.import_module(module_name), class_name)
    source = cls(None, size=size, nb_classes=2, device="cpu")
    ckpt = wrap_libreyolo_checkpoint(
        source.model.state_dict(),
        model_family=cls.FAMILY,
        size=size,
        task="detect",
        nc=2,
    )
    path = tmp_path / f"{cls.FILENAME_PREFIX}{size}.pt"
    torch.save(ckpt, path)

    loaded = cls(str(path), size=size, nb_classes=80, device="cpu")

    assert loaded.nb_classes == 2
    assert not any(module.training for module in loaded.model.modules())


# ---------------------------------------------------------------------------
# Conversion of raw D-FINE-seg checkpoints
# ---------------------------------------------------------------------------


def _upstream_kpts_checkpoint(tmp_path, name="dfine_kpts_n_coco.pt"):
    sigmas = [round(0.025 + 0.001 * i, 3) for i in range(17)]
    raw = {
        "model": _pose_net(nc=1, num_kpts=17).state_dict(),
        "meta": {
            "label_to_name": {0: "person"},
            "img_size": [640, 640],
            "kpts": {"shape": [17, 3], "sigmas": sigmas},
        },
    }
    path = tmp_path / name
    torch.save(raw, path)
    return path, sigmas


def test_converter_reads_the_dfine_seg_meta_block(tmp_path):
    if str(WEIGHTS_DIR) not in sys.path:
        sys.path.insert(0, str(WEIGHTS_DIR))
    from convert_dfine_weights import convert_weights

    source, sigmas = _upstream_kpts_checkpoint(tmp_path)
    ckpt = convert_weights(str(source), str(tmp_path / "LibreDFINEn-pose.pt"), size="n")

    assert ckpt["task"] == "pose"
    assert ckpt["nc"] == 1
    assert ckpt["names"] == {0: "person"}
    assert ckpt["num_keypoints"] == 17
    assert ckpt["oks_sigmas"] == sigmas
    assert not set(ANCHOR_BUFFER_KEYS) & set(ckpt["model"])

    sem_names = {i: f"label_{i}" for i in range(19)}
    sem_source = tmp_path / "dfine_sem_n_cityscapes.pt"
    torch.save(
        {
            "model": _semantic_net(nc=19, hw=SEMANTIC_INPUT_SIZE).state_dict(),
            "meta": {"label_to_name": sem_names, "img_size": [1024, 2048]},
        },
        sem_source,
    )
    sem_ckpt = convert_weights(
        str(sem_source), str(tmp_path / "LibreDFINEn-sem.pt"), size="n"
    )
    assert sem_ckpt["task"] == "semantic"
    assert sem_ckpt["nc"] == 19
    assert sem_ckpt["names"] == sem_names
    assert (sem_ckpt["imgsz"], sem_ckpt["imgsz_h"], sem_ckpt["imgsz_w"]) == (
        2048,
        1024,
        2048,
    )


def test_released_cityscapes_label_map_uses_library_spelling():
    released = {
        k: v.replace("traffic ", "traffic-") for k, v in CITYSCAPES_NAMES.items()
    }
    assert released[6] == "traffic-light"
    meta = LibreDFINE.upstream_checkpoint_metadata(
        {"meta": {"label_to_name": released}}
    )
    assert meta["names"] == CITYSCAPES_NAMES
    assert meta["names"][6] == "traffic light"

    custom = {**released, 18: "e-scooter"}
    meta = LibreDFINE.upstream_checkpoint_metadata({"meta": {"label_to_name": custom}})
    assert meta["names"] == custom


def test_raw_dfine_seg_keypoint_file_autoconverts(tmp_path):
    from libreyolo import LibreYOLO

    source, _ = _upstream_kpts_checkpoint(tmp_path)

    model = LibreYOLO(str(source), device="cpu")

    assert isinstance(model, LibreDFINE)
    assert model.task == "pose"
    assert model.size == "n"
    assert model.names == {0: "person"}
    assert model.num_keypoints == 17


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_onnxruntime(), reason="onnx/onnxruntime not installed")
def test_pose_onnx_export_matches_the_native_graph(tmp_path):
    import onnx
    import onnxruntime as ort

    torch.manual_seed(0)
    model = LibreDFINE(None, size="n", device="cpu", task="pose")
    out = model.export(
        format="onnx",
        output_path=str(tmp_path / "LibreDFINEn-pose.onnx"),
        simplify=False,
    )

    proto = onnx.load(out)
    assert [o.name for o in proto.graph.output] == [
        "pred_logits",
        "pred_boxes",
        "pred_keypoints",
    ]
    meta = {p.key: p.value for p in proto.metadata_props}
    assert meta["task"] == "pose"
    assert meta["num_keypoints"] == "17"

    x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = DFINEExportWrapper(copy.deepcopy(model.model)).eval()(x)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    got = [np.asarray(o)[0] for o in sess.run(None, {"images": x.numpy()})]
    ref = [t.numpy()[0] for t in ref]
    # An untrained network scores neighbouring queries within float noise of
    # each other, so the query order (and which query lands at a top-k
    # boundary) differs between any two runtimes, even between the fused and
    # unfused PyTorch model. Compare the queries as a set instead.
    np.testing.assert_allclose(
        np.sort(got[0].ravel()), np.sort(ref[0].ravel()), atol=1e-4
    )
    native_rows = np.concatenate([r.reshape(300, -1) for r in ref], axis=1)
    exported_rows = np.concatenate([g.reshape(300, -1) for g in got], axis=1)
    nearest = np.abs(exported_rows[:, None] - native_rows[None]).max(-1).min(1)
    assert (nearest > 1e-3).sum() <= 3

    exported = __import__("libreyolo").LibreYOLO(out, device="cpu")
    assert exported.task == "pose"


@pytest.mark.skipif(not _has_onnxruntime(), reason="onnx/onnxruntime not installed")
def test_semantic_onnx_export_keeps_a_rectangular_canvas(tmp_path):
    import onnx
    import onnxruntime as ort

    model = LibreDFINE(None, size="n", device="cpu", task="semantic")
    out = model.export(
        format="onnx",
        output_path=str(tmp_path / "LibreDFINEn-sem.onnx"),
        imgsz=(128, 256),
        simplify=False,
    )

    proto = onnx.load(out)
    assert [o.name for o in proto.graph.output] == ["semantic_logits"]
    meta = {p.key: p.value for p in proto.metadata_props}
    assert (meta["imgsz_h"], meta["imgsz_w"]) == ("128", "256")

    x = torch.rand(1, 3, 128, 256)
    with torch.no_grad():
        ref = model.model.eval()(x)["semantic_logits"]
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    (got,) = sess.run(None, {"images": x.numpy()})
    assert got.shape == (1, 19, 128, 256)
    np.testing.assert_allclose(got, ref.numpy(), atol=1e-4, rtol=1e-3)


def test_export_support_rows_cover_the_new_tasks():
    from libreyolo.export.support import get_support

    for task in ("semantic", "pose"):
        for fmt in ("onnx", "torchscript"):
            assert get_support("dfine", task, fmt).tier == "validated"
    assert get_support("dfine", "pose", "executorch").tier == "blocked"
