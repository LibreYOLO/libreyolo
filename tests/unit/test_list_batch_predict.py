"""Tests for in-memory batch prediction via list/tuple sources (issue #384)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo.backends import base as backend_base
from libreyolo.backends.base import BaseBackend
from libreyolo.backends.tensorrt import TensorRTBackend
from libreyolo.models.base import inference as inference_base
from libreyolo.models.base.inference import InferenceRunner
from libreyolo.utils.image_loader import ImageLoader


pytestmark = pytest.mark.unit


class _StubModel:
    """Minimal stand-in for a BaseModel as seen by InferenceRunner."""

    task = "detect"
    TTA_ENABLED = False
    size = "n"
    names = {0: "thing"}
    device = torch.device("cpu")

    def _get_input_size(self):
        return 32

    def _get_model_name(self):
        return "stub"

    def _preprocess(self, image, color_format="auto", input_size=None):
        assert not isinstance(image, (list, tuple))
        pil = ImageLoader.load(image, color_format=color_format)
        return torch.zeros(1, 3, 32, 32), pil, pil.size, 1.0

    def _forward(self, tensor):
        return tensor

    def _postprocess(
        self,
        output,
        conf,
        iou,
        original_size,
        max_det=300,
        ratio=1.0,
        classes=None,
        **kwargs,
    ):
        return {
            "boxes": [[1.0, 1.0, 5.0, 5.0]],
            "scores": [0.9],
            "classes": [0],
            "num_detections": 1,
        }


# =============================================================================
# PyTorch pipeline (InferenceRunner)
# =============================================================================


def test_runner_accepts_list_of_in_memory_images():
    runner = InferenceRunner(_StubModel())
    images = [
        np.zeros((16, 20, 3), dtype=np.uint8),
        np.zeros((16, 20, 3), dtype=np.uint8),
    ]

    results = runner(images)

    assert isinstance(results, list)
    assert len(results) == 2
    assert all(r.path is None for r in results)
    assert all(len(r) == 1 for r in results)


def test_runner_reads_numpy_input_as_bgr_by_default():
    """cv2.imread() frames are BGR; predict must not read them as RGB."""
    seen = []

    class _Recorder(_StubModel):
        def _preprocess(self, image, color_format="auto", input_size=None):
            out = super()._preprocess(image, color_format, input_size)
            seen.append(np.array(out[1]))
            return out

    runner = InferenceRunner(_Recorder())
    frame_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    frame_bgr[..., 2] = 255  # red in BGR

    result = runner(frame_bgr)
    runner(frame_bgr[..., ::-1].copy(), color_format="rgb")

    assert seen[0][0, 0].tolist() == [255, 0, 0]
    assert seen[1][0, 0].tolist() == [255, 0, 0]
    assert result.orig_img[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(
    "source",
    [
        torch.rand(3, 3, 16, 16),
        np.zeros((3, 16, 16, 3), dtype=np.uint8),
    ],
    ids=["nchw_tensor", "nhwc_array"],
)
def test_runner_splits_batched_array_into_one_result_per_image(source, batch):
    results = InferenceRunner(_StubModel())(source, batch=batch)

    assert isinstance(results, list)
    assert len(results) == 3
    assert all(r.orig_shape == (16, 16) for r in results)


def test_runner_batch_of_one_still_returns_a_list():
    results = InferenceRunner(_StubModel())(torch.rand(1, 3, 16, 16))

    assert isinstance(results, list)
    assert len(results) == 1


def test_runner_accepts_a_single_int_class_filter():
    runner = InferenceRunner(_StubModel())
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    assert len(runner(image, classes=0)) == 1
    assert len(runner(image, classes=1)) == 0
    assert len(runner(image, classes=np.int64(0))) == 1


class _RankedStubModel(_StubModel):
    """Postprocess that keeps its top ``max_det`` over all classes."""

    SUPPORTS_BATCHED_PREDICT = True

    def _postprocess(self, output, conf, iou, original_size, max_det=300, **kwargs):
        dets = [
            ([1.0, 1.0, 5.0, 5.0], 0.9, 0),
            ([6.0, 1.0, 9.0, 5.0], 0.7, 1),
            ([1.0, 6.0, 5.0, 9.0], 0.6, 1),
        ][:max_det]
        return {
            "boxes": [d[0] for d in dets],
            "scores": [d[1] for d in dets],
            "classes": [d[2] for d in dets],
            "num_detections": len(dets),
        }


@pytest.mark.parametrize("batch", [1, 2])
def test_runner_filters_classes_before_max_det(batch):
    runner = InferenceRunner(_RankedStubModel())
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    (result, _) = runner([image, image], classes=[1], max_det=1, batch=batch)
    assert result.boxes.cls.tolist() == [1.0]
    assert result.boxes.conf.tolist() == pytest.approx([0.7])

    result = runner(image, classes=[1], max_det=2)
    assert result.boxes.conf.tolist() == pytest.approx([0.7, 0.6])
    assert len(runner(image, max_det=1)) == 1


def test_runner_accepts_tuple_and_empty_list():
    runner = InferenceRunner(_StubModel())

    assert runner([]) == []

    results = runner((np.zeros((8, 8, 3), dtype=np.uint8),))
    assert len(results) == 1


def test_runner_list_mixes_paths_and_in_memory_images(tmp_path):
    img_file = tmp_path / "photo.png"
    Image.new("RGB", (10, 10)).save(img_file)
    runner = InferenceRunner(_StubModel())

    results = runner([str(img_file), np.zeros((8, 8, 3), dtype=np.uint8)])

    assert results[0].path == str(img_file)
    assert results[1].path is None


def test_runner_path_result_exposes_orig_img(tmp_path):
    img_file = tmp_path / "photo.png"
    rgb = np.zeros((10, 12, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    Image.fromarray(rgb).save(img_file)

    result = InferenceRunner(_StubModel())(str(img_file))

    assert result.orig_img.shape == (10, 12, 3)
    assert result.orig_img[0, 0].tolist() == [0, 0, 255]  # BGR


def test_runner_list_save_uses_indexed_filenames(tmp_path):
    runner = InferenceRunner(_StubModel())
    out_dir = tmp_path / "out"
    images = [
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
    ]

    runner(images, save=True, output_path=str(out_dir))

    assert sorted(p.name for p in out_dir.iterdir()) == ["image0.jpg", "image1.jpg"]


def test_runner_tiling_list_save_uses_indexed_filenames(tmp_path):
    """The tiling branch must thread save_stem through its fallbacks too."""
    runner = InferenceRunner(_StubModel())
    out_dir = tmp_path / "out"
    # 16px images are below the 32px stub input size, so _predict_tiled takes
    # its small-image fallback into _predict_single.
    images = [
        np.zeros((16, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.uint8),
    ]

    runner(images, tiling=True, save=True, output_path=str(out_dir))

    assert sorted(p.name for p in out_dir.iterdir()) == ["image0.jpg", "image1.jpg"]


@pytest.mark.parametrize("size", [16, 64])
@pytest.mark.parametrize("as_list", [False, True])
def test_runner_tiling_rejects_pose(size, as_list):
    """Tile merging keeps only boxes, so keypoints would be lost."""
    model = _StubModel()
    model.task = "pose"
    image = np.zeros((size, size, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="does not support pose keypoints"):
        InferenceRunner(model)([image] if as_list else image, tiling=True)


@pytest.mark.parametrize("overlap_ratio", [1.0, 1.5, -0.1, float("nan")])
def test_runner_tiling_rejects_overlap_ratio_outside_unit_interval(overlap_ratio):
    # A 16px image skips slicing; the check must not depend on image size.
    runner = InferenceRunner(_StubModel())

    with pytest.raises(ValueError, match=r"overlap_ratio must be in \[0, 1\)"):
        runner(
            np.zeros((16, 16, 3), dtype=np.uint8),
            tiling=True,
            overlap_ratio=overlap_ratio,
        )


def test_slice_bboxes_rejects_overlap_that_would_not_advance():
    from libreyolo.utils.general import get_slice_bboxes

    assert get_slice_bboxes(100, 50, slice_size=64, overlap_ratio=0.0) == [
        (0, 0, 64, 50),
        (36, 0, 100, 50),
    ]
    with pytest.raises(ValueError, match="overlap_ratio"):
        get_slice_bboxes(100, 50, slice_size=64, overlap_ratio=-0.1)


def test_runner_tiling_list_save_indexes_large_image_dirs(tmp_path):
    """The full tiled path derives its save directory stem from save_stem."""
    runner = InferenceRunner(_StubModel())
    out_dir = tmp_path / "out"
    # 64px images exceed the 32px stub input size, so the real tiled path
    # runs and writes one timestamped directory per image.
    images = [
        np.zeros((64, 64, 3), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.uint8),
    ]

    runner(images, tiling=True, save=True, output_path=str(out_dir))

    stems = sorted(p.name.split("_stub_")[0] for p in out_dir.iterdir())
    assert stems == ["image0", "image1"]


def test_runner_streams_list_lazily_in_batch_sized_chunks():
    runner = InferenceRunner(_StubModel())
    images = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    calls = []

    def fake_process(chunk, *, batch, start_idx, **kwargs):
        calls.append((len(chunk), batch, start_idx))
        return [f"result-{start_idx + i}" for i in range(len(chunk))]

    runner._process_in_batches = fake_process
    results = runner(images, batch=2, stream=True)

    assert calls == []
    assert next(results) == "result-0"
    assert calls == [(2, 2, 0)]
    assert list(results) == ["result-1", "result-2"]
    assert calls == [(2, 2, 0), (1, 2, 2)]


def test_runner_streams_single_image_as_one_result():
    runner = InferenceRunner(_StubModel())
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    results = runner(image, stream=True)

    assert not isinstance(results, list)
    streamed = list(results)
    assert len(streamed) == 1
    assert streamed[0].orig_shape == (8, 8)


def test_runner_empty_stream_yields_nothing():
    runner = InferenceRunner(_StubModel())

    assert list(runner([], stream=True)) == []


def test_runner_screen_source_grabs_one_rgb_image(monkeypatch):
    runner = InferenceRunner(_StubModel())
    monkeypatch.setattr(
        inference_base,
        "grab_screen",
        lambda source: np.zeros((9, 11, 3), dtype=np.uint8),
    )

    result = runner("screen 1")

    assert result.orig_shape == (9, 11)
    assert result.path == "screen 1"


def test_runner_stream_screen_opens_capture_lazily(monkeypatch):
    runner = InferenceRunner(_StubModel())
    opened = []

    def fake_screen_source(source, vid_stride):
        opened.append((source, vid_stride))
        return object()

    def fake_run_video(source, predict_frame, **kwargs):
        if False:
            yield source, predict_frame, kwargs

    monkeypatch.setattr(inference_base, "ScreenSource", fake_screen_source)
    monkeypatch.setattr(inference_base, "run_video_inference", fake_run_video)

    results = runner("screen", stream=True, vid_stride=3)

    assert opened == []
    assert list(results) == []
    assert opened == [("screen", 3)]


@pytest.mark.parametrize("source", [0, "rtsp://127.0.0.1:8554/camera"])
def test_runner_live_sources_require_lazy_streaming(source):
    runner = InferenceRunner(_StubModel())

    with pytest.raises(ValueError, match="stream=True"):
        runner(source)


def test_runner_routes_multi_camera_sources_to_threaded_capture(monkeypatch):
    runner = InferenceRunner(_StubModel())
    sentinel = object()
    calls = {}

    def fake_build(spec, *, vid_stride, stream_buffer):
        calls["build"] = (spec.items, vid_stride, stream_buffer)
        return sentinel

    def fake_predict(source, **kwargs):
        calls["predict"] = (source, kwargs)
        yield "frame"

    monkeypatch.setattr(inference_base, "build_stream_source", fake_build)
    runner._predict_video = fake_predict

    results = runner(
        [0, "rtsp://127.0.0.1:8554/camera"],
        stream=True,
        stream_buffer=True,
        vid_stride=2,
    )

    assert list(results) == ["frame"]
    assert calls["build"] == (
        (0, "rtsp://127.0.0.1:8554/camera"),
        2,
        True,
    )
    assert calls["predict"][0] is sentinel


# =============================================================================
# Exported-backend pipeline (BaseBackend and TensorRT batching)
# =============================================================================


def _bare_backend():
    backend = TensorRTBackend.__new__(TensorRTBackend)
    backend.model_path = "LibreRFDETR_s.engine"
    backend.model_family = "rfdetr"
    backend._sidecar_size = None
    backend.device = "cpu"
    return backend


def test_backend_call_routes_list_to_process_in_batches():
    backend = _bare_backend()
    seen = {}

    def fake_process(images, **kwargs):
        seen["images"] = images
        seen["batch"] = kwargs.get("batch")
        return ["r"] * len(images)

    backend._process_in_batches = fake_process

    out = backend([np.zeros((8, 8, 3), dtype=np.uint8)] * 3, batch=2)

    assert out == ["r", "r", "r"]
    assert seen["batch"] == 2
    assert len(seen["images"]) == 3


def test_backend_call_splits_batched_array():
    backend = _bare_backend()
    seen = {}

    def fake_process(images, **kwargs):
        seen["shapes"] = [image.shape for image in images]
        return ["r"] * len(images)

    backend._process_in_batches = fake_process

    out = backend(np.zeros((2, 8, 8, 3), dtype=np.uint8))

    assert out == ["r", "r"]
    assert seen["shapes"] == [(8, 8, 3), (8, 8, 3)]


def test_backend_call_accepts_a_single_int_class_filter():
    backend = _bare_backend()
    seen = {}

    def fake_single(image, **kwargs):
        seen["classes"] = kwargs.get("classes")
        return "r"

    backend._predict_single = fake_single

    backend(np.zeros((8, 8, 3), dtype=np.uint8), classes=0)

    assert seen["classes"] == [0]


def test_backend_filters_classes_before_max_det():
    backend = _bare_backend()
    backend.names = {0: "a", 1: "b"}
    backend.task = "detect"

    result = backend._build_result(
        np.array([[0, 0, 4, 4], [5, 5, 9, 9], [0, 5, 4, 9]], dtype=np.float32),
        np.array([0.9, 0.7, 0.6], dtype=np.float32),
        np.array([0, 1, 1]),
        orig_shape=(10, 10),
        image_path=None,
        iou=0.5,
        classes=[1],
        max_det=1,
    )

    assert result.boxes.cls.tolist() == [1.0]
    assert result.boxes.conf.tolist() == pytest.approx([0.7])


def test_backend_streams_list_lazily_in_batch_sized_chunks():
    backend = _bare_backend()
    images = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    calls = []

    def fake_process(chunk, *, batch, start_idx, **kwargs):
        calls.append((len(chunk), batch, start_idx))
        return [f"result-{start_idx + i}" for i in range(len(chunk))]

    backend._process_in_batches = fake_process
    results = backend(images, batch=2, stream=True)

    assert calls == []
    assert next(results) == "result-0"
    assert calls == [(2, 2, 0)]
    assert list(results) == ["result-1", "result-2"]
    assert calls == [(2, 2, 0), (1, 2, 2)]


def test_backend_streams_single_image_as_one_result():
    backend = _bare_backend()
    seen = []

    def fake_process(chunk, **kwargs):
        seen.extend(chunk)
        return ["result"]

    backend._process_in_batches = fake_process
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    results = backend(image, stream=True)

    assert seen == []
    assert list(results) == ["result"]
    assert len(seen) == 1 and seen[0] is image


def test_backend_screen_source_grabs_one_rgb_image(monkeypatch):
    backend = _bare_backend()
    captured = {}

    def fake_single(image, **kwargs):
        captured["image"] = image
        captured["kwargs"] = kwargs
        return type("Result", (), {"path": None})()

    backend._predict_single = fake_single
    monkeypatch.setattr(
        backend_base,
        "grab_screen",
        lambda source: np.zeros((9, 11, 3), dtype=np.uint8),
    )

    result = backend("screen 1")

    assert captured["image"].shape == (9, 11, 3)
    assert captured["kwargs"]["color_format"] == "rgb"
    assert result.path == "screen 1"


@pytest.mark.parametrize("source", [0, "rtsp://127.0.0.1:8554/camera"])
def test_backend_live_sources_require_lazy_streaming(source):
    backend = _bare_backend()

    with pytest.raises(ValueError, match="stream=True"):
        backend(source)


def test_backend_routes_webcam_to_threaded_capture(monkeypatch):
    backend = _bare_backend()
    sentinel = object()
    calls = {}

    def fake_build(spec, *, vid_stride, stream_buffer):
        calls["build"] = (spec.items, vid_stride, stream_buffer)
        return sentinel

    def fake_predict(source, **kwargs):
        calls["predict"] = (source, kwargs)
        yield "frame"

    monkeypatch.setattr(backend_base, "build_stream_source", fake_build)
    backend._predict_video = fake_predict

    results = backend(0, stream=True, stream_buffer=True, vid_stride=3)

    assert list(results) == ["frame"]
    assert calls["build"] == ((0,), 3, True)
    assert calls["predict"][0] is sentinel


def test_backend_sequential_batches_pass_indexed_save_stems():
    backend = _bare_backend()
    stems = []

    def fake_single(image, **kwargs):
        stems.append(kwargs["save_stem"])
        return "r"

    backend._predict_single = fake_single

    BaseBackend._process_in_batches(
        backend, ["a.jpg", np.zeros((4, 4, 3), dtype=np.uint8)]
    )

    assert stems == [None, "image1"]


def test_tensorrt_batched_in_memory_images_keep_path_none_and_indexed_saves():
    backend = _bare_backend()
    backend.task = "detect"
    backend._dynamic_batch = True
    backend._max_batch = 2
    backend.imgsz = 64
    backend.output_names = ["dets", "labels"]

    def preprocess(image, imgsz, color_format):
        assert isinstance(image, np.ndarray)
        return (
            torch.zeros(1, 3, imgsz, imgsz),
            np.zeros((imgsz, imgsz, 3), dtype=np.uint8),
            (imgsz, imgsz),
        )

    def infer(batched_input):
        return {
            "dets": np.zeros((batched_input.shape[0], 1, 4), dtype=np.float32),
            "labels": np.zeros((batched_input.shape[0], 1, 2), dtype=np.float32),
        }

    seen_parse_kwargs = []

    def parse_outputs(
        per_image, imgsz, orig_size, conf, ratio=1.0, iou=0.45, max_det=300
    ):
        seen_parse_kwargs.append({"iou": iou, "max_det": max_det})
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            None,
        )

    built_paths = []

    def build_result(
        boxes,
        max_scores,
        class_ids,
        *,
        masks,
        obb=None,
        keypoints=None,
        orig_shape,
        image_path,
        iou,
        classes,
        max_det,
    ):
        built_paths.append(image_path)
        return image_path

    saved_names = []

    def save_annotated(result, orig_img, image_path, output_path):
        saved_names.append(image_path)

    backend._preprocess = preprocess
    backend._infer = infer
    backend._parse_outputs = parse_outputs
    backend._build_result = build_result
    backend._save_annotated = save_annotated

    images = [np.zeros((8, 8, 3), dtype=np.uint8)] * 3
    results = backend._process_in_batches(
        images, batch=2, save=True, iou=0.6, max_det=50, start_idx=4
    )

    assert len(results) == 3
    assert built_paths == [None, None, None]
    assert saved_names == ["image4", "image5", "image6"]
    # iou/max_det must reach the parser, mirroring _predict_single.
    assert seen_parse_kwargs == [{"iou": 0.6, "max_det": 50}] * 3


def _tensorrt_parser_max_det(**predict_kwargs):
    """max_det the TensorRT batch path hands its output parser."""
    backend = _bare_backend()
    backend.task = "detect"
    backend._dynamic_batch = True
    backend._max_batch = 2
    backend.imgsz = 64
    backend.output_names = ["dets"]
    backend._preprocess = lambda image, imgsz, color_format: (
        torch.zeros(1, 3, imgsz, imgsz),
        np.zeros((imgsz, imgsz, 3), dtype=np.uint8),
        (imgsz, imgsz),
    )
    backend._infer = lambda blob: {
        "dets": np.zeros((blob.shape[0], 1, 4), dtype=np.float32)
    }
    seen = []

    def parse_outputs(per_image, imgsz, orig_size, conf, ratio=1.0, iou=0.45, max_det=300):
        seen.append(max_det)
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            None,
        )

    backend._parse_outputs = parse_outputs
    backend._build_result = lambda *args, **kwargs: None
    backend(
        [np.zeros((8, 8, 3), dtype=np.uint8)] * 2, batch=2, max_det=2, **predict_kwargs
    )
    return seen


def test_tensorrt_batch_uses_the_single_image_candidate_budget():
    """Filtering and suppression need candidates beyond max_det (#931 review).

    The batch path used to hand the parser the caller's max_det, so with
    agnostic_nms (or classes) it kept fewer boxes than batch=1.
    """
    assert _tensorrt_parser_max_det() == [2, 2]
    assert _tensorrt_parser_max_det(agnostic_nms=True) == [300, 300]
    assert _tensorrt_parser_max_det(classes=[0]) == [300, 300]


def test_tensorrt_batch_matches_single_image_under_agnostic_nms():
    """Two overlapping top boxes and a third: batch=2 must agree with batch=1."""
    boxes = np.array(
        [[2, 2, 12, 12], [3, 3, 13, 13], [20, 20, 28, 28]], dtype=np.float32
    )
    scores = np.array([0.9, 0.6, 0.5], dtype=np.float32)
    class_ids = np.array([0, 1, 2])

    def run(batch):
        backend = _bare_backend()
        backend.task = "detect"
        backend.names = {0: "a", 1: "b", 2: "c"}
        backend._dynamic_batch = True
        backend._max_batch = 2
        backend.imgsz = 64
        backend.output_names = ["dets"]
        backend._preprocess = lambda image, imgsz, color_format: (
            torch.zeros(1, 3, 64, 64),
            np.zeros((64, 64, 3), dtype=np.uint8),
            (64, 64),
            1.0,
        )
        backend._infer = lambda blob: {
            "dets": np.zeros((blob.shape[0], 1, 4), dtype=np.float32)
        }
        backend._run_inference = lambda blob: [np.zeros((1, 1, 4), dtype=np.float32)]

        def parse_outputs(outputs, imgsz, orig_size, conf, ratio=1.0, iou=0.45, max_det=300):
            return boxes[:max_det], scores[:max_det], class_ids[:max_det], None

        backend._parse_outputs = parse_outputs
        results = backend(
            [np.zeros((8, 8, 3), dtype=np.uint8)] * 2,
            batch=batch,
            max_det=2,
            iou=0.5,
            agnostic_nms=True,
        )
        return [sorted(int(c) for c in r.boxes.cls.tolist()) for r in results]

    assert run(batch=1) == [[0, 2], [0, 2]]
    assert run(batch=2) == [[0, 2], [0, 2]]


# =============================================================================
# True batched inference: PyTorch pipeline mechanics
# =============================================================================


class _BatchedStubModel:
    """Stub with the batched-predict contract: stackable tensors, dict output.

    Each image's preprocessed tensor is filled with the image's mean pixel
    value, so per-image routing through the batched forward can be asserted
    from the Results scores.
    """

    task = "detect"
    TTA_ENABLED = False
    SUPPORTS_BATCHED_PREDICT = True
    names = {0: "thing"}
    device = torch.device("cpu")

    def __init__(self):
        self.forward_shapes = []

    def _get_input_size(self):
        return 32

    def _preprocess(self, image, color_format="auto", input_size=None):
        pil = ImageLoader.load(image, color_format=color_format)
        marker = float(np.asarray(pil, dtype=np.float32).mean())
        return torch.full((1, 3, 32, 32), marker), pil, pil.size, 1.0

    def _forward(self, tensor):
        self.forward_shapes.append(tuple(tensor.shape))
        return {"predictions": tensor, "obb": False}

    def _postprocess(
        self,
        output,
        conf,
        iou,
        original_size,
        max_det=300,
        ratio=1.0,
        classes=None,
        **kwargs,
    ):
        assert output["predictions"].shape[0] == 1, "expected a batch-1 slice"
        marker = float(output["predictions"].flatten()[0])
        return {
            "boxes": [[0.0, 0.0, 1.0, 1.0]],
            "scores": [marker],
            "classes": [0],
            "num_detections": 1,
        }


def test_batched_runner_stacks_chunks_and_routes_each_image():
    model = _BatchedStubModel()
    runner = InferenceRunner(model)
    images = [
        np.full((16, 24, 3), 10, dtype=np.uint8),
        np.full((20, 12, 3), 60, dtype=np.uint8),
        np.full((8, 8, 3), 200, dtype=np.uint8),
    ]

    results = runner(images, batch=2)

    # One stacked forward per chunk: 2 + 1.
    assert model.forward_shapes == [(2, 3, 32, 32), (1, 3, 32, 32)]
    # Scores carry each image's marker; order and per-image routing held.
    assert [float(r.boxes.conf[0]) for r in results] == [10.0, 60.0, 200.0]
    # Per-image original sizes survived the batched path.
    assert [r.orig_shape for r in results] == [(16, 24), (20, 12), (8, 8)]


def test_batched_runner_keeps_paths_and_indexed_save_names(tmp_path):
    img_file = tmp_path / "photo.png"
    Image.new("RGB", (10, 10), color=(60, 60, 60)).save(img_file)
    out_dir = tmp_path / "out"
    model = _BatchedStubModel()
    runner = InferenceRunner(model)
    images = [
        np.full((16, 16, 3), 10, dtype=np.uint8),
        str(img_file),
        np.full((16, 16, 3), 200, dtype=np.uint8),
    ]

    results = runner(images, batch=3, save=True, output_path=str(out_dir))

    assert model.forward_shapes == [(3, 3, 32, 32)]
    assert results[0].path is None
    assert results[1].path == str(img_file)
    assert results[2].path is None
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "image0.jpg",
        "image2.jpg",
        "photo.jpg",
    ]


def test_runner_without_batched_flag_stays_sequential():
    class _Counting(_StubModel):
        def __init__(self):
            self.forward_shapes = []

        def _forward(self, tensor):
            self.forward_shapes.append(tuple(tensor.shape))
            return tensor

    model = _Counting()
    runner = InferenceRunner(model)

    runner([np.zeros((8, 8, 3), dtype=np.uint8)] * 3, batch=2)

    assert model.forward_shapes == [(1, 3, 32, 32)] * 3


def test_batched_runner_falls_back_when_tensors_not_stackable():
    class _RaggedStub(_BatchedStubModel):
        def _preprocess(self, image, color_format="auto", input_size=None):
            pil = ImageLoader.load(image, color_format=color_format)
            side = 32 if pil.size[0] >= 16 else 16
            return torch.zeros(1, 3, side, side), pil, pil.size, 1.0

    model = _RaggedStub()
    runner = InferenceRunner(model)
    images = [
        np.zeros((8, 24, 3), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.uint8),
    ]

    results = runner(images, batch=2)

    assert len(results) == 2
    # Ragged shapes → chunk re-ran sequentially, one forward per image.
    assert model.forward_shapes == [(1, 3, 32, 32), (1, 3, 16, 16)]


# =============================================================================
# True batched inference: parity against sequential, real models
# =============================================================================


def _rand_images(seed, sizes):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8) for h, w in sizes]


def _assert_results_parity(sequential, batched):
    assert len(sequential) == len(batched)
    for r_seq, r_bat in zip(sequential, batched):
        assert r_seq.orig_shape == r_bat.orig_shape
        assert len(r_seq) == len(r_bat)
        if r_seq.boxes is not None and len(r_seq) > 0:
            torch.testing.assert_close(
                r_seq.boxes.xyxy, r_bat.boxes.xyxy, rtol=1e-3, atol=1e-3
            )
            torch.testing.assert_close(
                r_seq.boxes.conf, r_bat.boxes.conf, rtol=1e-3, atol=1e-3
            )
            torch.testing.assert_close(
                r_seq.boxes.cls, r_bat.boxes.cls, rtol=0.0, atol=0.0
            )
        if r_seq.keypoints is not None and len(r_seq) > 0:
            torch.testing.assert_close(
                r_seq.keypoints.data, r_bat.keypoints.data, rtol=1e-3, atol=1e-3
            )
        if r_seq.masks is not None and len(r_seq) > 0:
            assert r_seq.masks.data.shape == r_bat.masks.data.shape


@pytest.mark.parametrize("task", ["detect"])
def test_yolo9_batched_predict_smoke_matches_sequential(task):
    """Full real forward+postprocess smoke; random-init weights rarely clear
    conf=0.25, so numeric coverage lives in the marker-routing tests below."""
    from libreyolo import LibreYOLO9

    torch.manual_seed(0)
    model = LibreYOLO9(None, size="t", task=task, device="cpu")
    model.model.eval()  # weightless init leaves train mode; BN must use running stats
    images = _rand_images(7, [(64, 48), (40, 80), (56, 56)])

    sequential = model(images, conf=0.25, batch=1, imgsz=64)
    batched = model(images, conf=0.25, batch=2, imgsz=64)

    _assert_results_parity(sequential, batched)


def test_batched_gate_skips_train_mode_models():
    """Train-mode BatchNorm would mix chunk-mates; the gate keeps it sequential."""

    class _TrainFlag:
        training = True

    model = _BatchedStubModel()
    model.model = _TrainFlag()
    runner = InferenceRunner(model)
    images = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (10, 60, 200)]

    results = runner(images, batch=3)

    assert model.forward_shapes == [(1, 3, 32, 32)] * 3
    assert [float(r.boxes.conf[0]) for r in results] == [10.0, 60.0, 200.0]

    # Flipping to eval restores the stacked path.
    model.model.training = False
    model.forward_shapes.clear()
    runner(images, batch=3)
    assert model.forward_shapes == [(3, 3, 32, 32)]


def test_yolo9_batched_forward_slices_match_single_forwards():
    from libreyolo import LibreYOLO9
    from libreyolo.postprocess.slicing import slice_batch_outputs

    torch.manual_seed(0)
    model = LibreYOLO9(None, size="t", device="cpu")
    model.model.eval()
    first = torch.rand(1, 3, 64, 64)
    second = torch.rand(1, 3, 64, 64)

    with torch.no_grad():
        out_batched = model._forward(torch.cat([first, second]))
        out_first = model._forward(first)
        out_second = model._forward(second)

    torch.testing.assert_close(
        slice_batch_outputs(out_batched, 0)["predictions"],
        out_first["predictions"],
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(
        slice_batch_outputs(out_batched, 1)["predictions"],
        out_second["predictions"],
        rtol=1e-4,
        atol=1e-5,
    )


def test_deimv2_batched_predict_smoke_matches_sequential():
    """Real forward smoke with tie-robust assertions.

    Random-init weights make every (query, class) score a near-tie, and
    stacked vs single forwards can differ bitwise (BLAS path selection,
    e.g. macOS Accelerate), flipping which rows win top-k. Counts and
    sorted scores are stable under such flips; exact box parity lives in
    the marker-routing test below and the real-weights nightly tier.
    """
    from libreyolo import LibreDEIMv2

    torch.manual_seed(0)
    model = LibreDEIMv2(None, size="atto", device="cpu")
    model.model.eval()
    images = _rand_images(11, [(48, 64), (64, 48), (32, 32)])

    # conf=0.0 + top-k selection: a fixed number of rows per image, so the
    # comparison always has signal even with random weights.
    sequential = model(images, conf=0.0, batch=1, max_det=20)
    batched = model(images, conf=0.0, batch=2, max_det=20)

    assert len(sequential) == len(batched) == 3
    for r_seq, r_bat in zip(sequential, batched):
        assert r_seq.orig_shape == r_bat.orig_shape
        assert len(r_seq) == len(r_bat) == 20
        torch.testing.assert_close(
            r_seq.boxes.conf.sort(descending=True).values,
            r_bat.boxes.conf.sort(descending=True).values,
            rtol=1e-3,
            atol=1e-3,
        )


def test_deimv2_batched_routing_with_marker_outputs():
    """Deterministic per-image routing proof for the DETR dict contract.

    The forward is replaced with a hand-marked batched dict: image i's
    slice carries one hot query at a distinct class/score/box, and each
    image has a distinct original size. Any cross-image slicing mistake
    flips the class or score; any original-size routing mistake breaks
    the box scaling.
    """
    from libreyolo import LibreDEIMv2

    torch.manual_seed(0)
    model = LibreDEIMv2(None, size="atto", device="cpu")
    model.model.eval()

    num_queries, num_classes = 8, 80
    logits = torch.full((3, num_queries, num_classes), -10.0)
    boxes = torch.full((3, num_queries, 4), 0.5)
    queries, classes_, logit_vals = (2, 4, 6), (0, 3, 7), (2.0, 1.5, 1.0)
    centers = (0.3, 0.5, 0.7)
    for i, (q_i, c_i, l_i, cx_i) in enumerate(
        zip(queries, classes_, logit_vals, centers)
    ):
        logits[i, q_i, c_i] = l_i
        boxes[i, q_i] = torch.tensor([cx_i, 0.5, 0.2, 0.4])
    marked = {"pred_logits": logits, "pred_boxes": boxes}

    native = model._get_input_size()

    def fake_forward(tensor):
        assert tuple(tensor.shape) == (
            3,
            3,
            native,
            native,
        ), "expected one stacked forward"
        return marked

    model._forward = fake_forward
    sizes = [(64, 64), (32, 48), (16, 24)]
    images = [np.zeros((h, w, 3), dtype=np.uint8) for h, w in sizes]

    results = model(images, batch=3, conf=0.25)

    for i, (result, (orig_h, orig_w)) in enumerate(zip(results, sizes)):
        assert len(result) == 1
        assert int(result.boxes.cls[0]) == classes_[i]
        torch.testing.assert_close(
            result.boxes.conf[0],
            torch.tensor(logit_vals[i]).sigmoid(),
            rtol=1e-5,
            atol=1e-6,
        )
        cx = centers[i]
        expected = torch.tensor(
            [
                (cx - 0.1) * orig_w,
                (0.5 - 0.2) * orig_h,
                (cx + 0.1) * orig_w,
                (0.5 + 0.2) * orig_h,
            ]
        )
        torch.testing.assert_close(result.boxes.xyxy[0], expected, rtol=1e-5, atol=1e-4)


def test_picodet_batched_predict_smoke_matches_sequential():
    """Real forward smoke with tie-robust assertions.

    See the DEIMv2 smoke note: random-init near-ties plus NMS make exact
    box parity platform-dependent, so this asserts counts and shapes only.
    Exact parity lives in the real-weights nightly tier.
    """
    from libreyolo import LibrePICODET

    torch.manual_seed(0)
    model = LibrePICODET(None, size="s", device="cpu")
    model.model.eval()
    images = _rand_images(13, [(48, 64), (40, 40)])

    sequential = model(images, conf=0.001, batch=1, max_det=20)
    batched = model(images, conf=0.001, batch=2, max_det=20)

    assert len(sequential) == len(batched) == 2
    for r_seq, r_bat in zip(sequential, batched):
        assert r_seq.orig_shape == r_bat.orig_shape
        assert len(r_seq) == len(r_bat)
        assert len(r_seq) > 0, "parity comparison has no detections to compare"


# =============================================================================
# True batched inference: exported-backend pipeline (BaseBackend)
# =============================================================================


def _batchable_backend():
    backend = _bare_backend()
    backend.imgsz = 32
    backend.task = "detect"
    return backend


def _marker_preprocess(image, imgsz, color_format):
    marker = float(np.asarray(image, dtype=np.float32).mean())
    return (
        torch.full((1, 3, imgsz, imgsz), marker),
        np.zeros((imgsz, imgsz, 3), dtype=np.uint8),
        (imgsz, imgsz),
        1.0,
    )


def _marker_parse_outputs(
    per_image, imgsz, orig_size, conf, ratio=1.0, iou=0.45, max_det=300
):
    marker = float(np.asarray(per_image[0]).ravel()[0])
    return (
        np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
        np.array([marker], dtype=np.float32),
        np.array([0], dtype=np.int64),
        None,
    )


def _marker_build_result(
    boxes,
    max_scores,
    class_ids,
    *,
    masks,
    obb=None,
    keypoints=None,
    orig_shape,
    image_path,
    iou,
    classes,
    max_det,
    reading_order=None,
):
    return (image_path, float(max_scores[0]))


def test_backend_predict_batch_runs_single_stacked_inference():
    backend = _batchable_backend()
    blob_shapes = []

    def run_inference(blob):
        blob_shapes.append(blob.shape)
        return [blob[:, :1, :1, :1].reshape(blob.shape[0], 1)]

    backend._preprocess = _marker_preprocess
    backend._run_inference = run_inference
    backend._parse_outputs = _marker_parse_outputs
    backend._build_result = _marker_build_result
    backend._supports_batched_inference = lambda: True

    images = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (10, 60, 200)]
    results = BaseBackend._process_in_batches(backend, images, batch=2)

    assert blob_shapes == [(2, 3, 32, 32), (1, 3, 32, 32)]
    assert results == [(None, 10.0), (None, 60.0), (None, 200.0)]


def test_backend_predict_batch_falls_back_when_runtime_rejects_batch():
    backend = _batchable_backend()
    blob_shapes = []

    def run_inference(blob):
        blob_shapes.append(blob.shape)
        if blob.shape[0] != 1:
            raise RuntimeError("static batch-1 graph")
        return [blob[:, :1, :1, :1].reshape(blob.shape[0], 1)]

    backend._preprocess = _marker_preprocess
    backend._run_inference = run_inference
    backend._parse_outputs = _marker_parse_outputs
    backend._build_result = _marker_build_result
    backend._supports_batched_inference = lambda: True

    images = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (10, 60, 200)]
    results = BaseBackend._process_in_batches(backend, images, batch=2)

    # Chunk of 2 fails batched, re-runs per image; final chunk of 1 runs
    # sequentially because the failure latched batching off.
    assert blob_shapes == [
        (2, 3, 32, 32),
        (1, 3, 32, 32),
        (1, 3, 32, 32),
        (1, 3, 32, 32),
    ]
    assert [marker for _, marker in results] == [10.0, 60.0, 200.0]
    assert backend._batched_inference_failed is True

    # Subsequent calls never retry the stacked path.
    blob_shapes.clear()
    BaseBackend._process_in_batches(backend, images, batch=2)
    assert blob_shapes == [(1, 3, 32, 32)] * 3


def test_backend_without_batch_support_stays_sequential():
    backend = _batchable_backend()
    blob_shapes = []

    def run_inference(blob):
        blob_shapes.append(blob.shape)
        return [blob[:, :1, :1, :1].reshape(blob.shape[0], 1)]

    backend._preprocess = _marker_preprocess
    backend._run_inference = run_inference
    backend._parse_outputs = _marker_parse_outputs
    backend._build_result = _marker_build_result

    images = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (10, 60)]
    results = BaseBackend._process_in_batches(backend, images, batch=2)

    assert blob_shapes == [(1, 3, 32, 32), (1, 3, 32, 32)]
    assert len(results) == 2


def test_onnx_backend_batched_list_predict_matches_sequential(tmp_path):
    """End to end: dynamic ONNX export of a real model, list predict, batch>1."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from libreyolo import LibreDEIMv2
    from libreyolo.backends.onnx import OnnxBackend

    torch.manual_seed(0)
    model = LibreDEIMv2(None, size="atto", device="cpu")
    out_path = tmp_path / "LibreDEIMv2_atto.onnx"
    model.export("onnx", output_path=str(out_path), simplify=False, dynamic=True)

    backend = OnnxBackend(str(out_path), device="cpu")
    assert backend._supports_batched_inference()

    images = _rand_images(17, [(48, 64), (64, 48), (32, 40)])
    sequential = backend(images, conf=0.0, batch=1, max_det=20)
    batched = backend(images, conf=0.0, batch=2, max_det=20)

    _assert_results_parity(sequential, batched)


def test_onnx_supports_batched_inference_flag():
    from libreyolo.backends.onnx import OnnxBackend

    backend = OnnxBackend.__new__(OnnxBackend)
    backend._dynamic_batch_axis = True
    backend.embedded_nms = False
    assert backend._supports_batched_inference()

    backend.embedded_nms = True
    assert not backend._supports_batched_inference()

    backend.embedded_nms = False
    backend._dynamic_batch_axis = False
    assert not backend._supports_batched_inference()


def test_openvino_detects_dynamic_batch_axis():
    from libreyolo.backends.openvino import OpenVINOBackend

    class _Dim:
        def __init__(self, dynamic):
            self.is_dynamic = dynamic

    class _Input:
        def __init__(self, dynamic):
            self._dynamic = dynamic

        def get_partial_shape(self):
            return [_Dim(self._dynamic)]

    class _Model:
        def __init__(self, dynamic):
            self.inputs = [_Input(dynamic)]

    assert OpenVINOBackend._detect_dynamic_batch_axis(_Model(True)) is True
    assert OpenVINOBackend._detect_dynamic_batch_axis(_Model(False)) is False

    class _Broken:
        inputs = []

    # API mismatch / older runtimes degrade to "no batching", never raise.
    assert OpenVINOBackend._detect_dynamic_batch_axis(_Broken()) is False


def test_openvino_supports_batched_inference_flag():
    from libreyolo.backends.openvino import OpenVINOBackend

    backend = OpenVINOBackend.__new__(OpenVINOBackend)
    backend._dynamic_batch_axis = True
    backend.embedded_nms = False
    assert backend._supports_batched_inference()

    backend._dynamic_batch_axis = False
    assert not backend._supports_batched_inference()


def test_ncnn_run_inference_rejects_batched_blob():
    from libreyolo.backends.ncnn import NcnnBackend

    backend = NcnnBackend.__new__(NcnnBackend)
    with pytest.raises(ValueError, match="one image per forward pass"):
        backend._run_inference(np.zeros((2, 3, 8, 8), dtype=np.float32))
