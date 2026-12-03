"""Local-only coverage for live prediction-source dispatch and capture."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from libreyolo.utils import source as source_module
from libreyolo.utils.results import Probs, Results
from libreyolo.utils.source import (
    ImageSequenceSource,
    MultiStreamSource,
    SourceKind,
    StreamFrame,
    StreamSource,
    classify_source,
    redact_source,
    resolve_youtube_stream,
)
from libreyolo.utils.video import run_video_inference

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [0, 2, "0", "3"])
def test_webcam_indices_dispatch_as_streams(value):
    spec = classify_source(value)
    assert spec.kind == SourceKind.STREAM
    assert spec.items == (int(value),)


@pytest.mark.parametrize(
    "value",
    [
        "rtsp://127.0.0.1:8554/camera",
        "rtmp://127.0.0.1/live/camera",
        "tcp://127.0.0.1:9000",
        "udp://127.0.0.1:9000",
        "https://example.test/live/camera.m3u8",
    ],
)
def test_network_urls_dispatch_before_image_paths(value):
    spec = classify_source(value)
    assert spec.kind == SourceKind.STREAM
    assert spec.items == (value,)


@pytest.mark.parametrize(
    "value",
    [
        "https://www.youtube.com/watch?v=abc123",
        "https://youtu.be/abc123",
    ],
)
def test_youtube_pages_dispatch_as_streams(value):
    assert classify_source(value).kind == SourceKind.STREAM


def test_image_url_remains_an_image():
    assert classify_source("https://example.test/camera.jpg").kind == SourceKind.IMAGE


def test_stream_list_file_supports_comments_webcams_and_rtsp(tmp_path):
    path = tmp_path / "cameras.streams"
    path.write_text(
        "# loading dock\n0\n\nrtsp://127.0.0.1:8554/warehouse\n",
        encoding="utf-8",
    )
    spec = classify_source(path)
    assert spec.kind == SourceKind.STREAMS
    assert spec.items == (0, "rtsp://127.0.0.1:8554/warehouse")


def test_multi_source_list_cannot_mix_images_and_streams():
    with pytest.raises(TypeError, match="cannot mix"):
        classify_source([0, np.zeros((4, 4, 3), dtype=np.uint8)])


def test_rtsp_credentials_are_redacted_from_result_label():
    label = redact_source("rtsp://alice:secret@camera.test:8554/live")
    assert "secret" not in label
    assert label == "rtsp://alice:***@camera.test:8554/live"


def test_youtube_resolution_uses_yt_dlp_without_downloading(monkeypatch):
    calls = {}

    class FakeYDL:
        def __init__(self, options):
            calls["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def extract_info(self, url, download):
            calls["url"] = url
            calls["download"] = download
            return {"url": "https://media.test/direct.mp4"}

    monkeypatch.setattr(
        source_module,
        "_import_yt_dlp",
        lambda: SimpleNamespace(YoutubeDL=FakeYDL),
    )
    resolved = resolve_youtube_stream("https://youtu.be/example")
    assert resolved == "https://media.test/direct.mp4"
    assert calls["download"] is False
    assert calls["options"]["noplaylist"] is True


class _FakeCapture:
    def __init__(self, source, frames, *, first_read_barrier=None, props=None):
        self.source = source
        self.frames = list(frames)
        self.first_read_barrier = first_read_barrier
        self.props = props or {}
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        import cv2

        values = {
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_WIDTH: 8,
            cv2.CAP_PROP_FRAME_HEIGHT: 6,
            **self.props,
        }
        return values.get(prop, 0)

    def read(self):
        if self.read_count == 0 and self.first_read_barrier is not None:
            self.first_read_barrier.wait(timeout=2)
        self.read_count += 1
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def _frames(source_index, count=3):
    return [
        np.full((6, 8, 3), source_index * 10 + i, dtype=np.uint8) for i in range(count)
    ]


def test_single_webcam_capture_runs_on_reader_thread(monkeypatch):
    import cv2

    captures = []

    def fake_video_capture(source, *args):
        capture = _FakeCapture(source, _frames(0))
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)
    with StreamSource(0, buffer=True) as stream:
        packets = list(stream)

    assert [packet.frame_idx for packet in packets] == [0, 1, 2]
    assert [int(packet.frame_bgr[0, 0, 0]) for packet in packets] == [0, 1, 2]
    assert captures[0].released is True
    assert stream._thread is not None
    assert stream._thread.name == "libreyolo-stream-0"


def test_multiple_cameras_open_and_read_independently(monkeypatch):
    import cv2

    barrier = threading.Barrier(2)
    captures = {}

    def fake_video_capture(source, *args):
        capture = _FakeCapture(
            source,
            _frames(int(source), count=2),
            first_read_barrier=barrier,
        )
        captures[source] = capture
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)
    with MultiStreamSource([0, 1], buffer=True) as streams:
        packets = list(streams)

    assert {(packet.source_index, packet.frame_idx) for packet in packets} == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    assert {packet.source_label for packet in packets} == {"0", "1"}
    assert all(capture.released for capture in captures.values())


def test_existing_numeric_filename_is_not_claimed_as_webcam(tmp_path, monkeypatch):
    numeric_file = tmp_path / "0"
    numeric_file.write_bytes(b"not an image")
    monkeypatch.chdir(tmp_path)
    assert classify_source("0").kind == SourceKind.IMAGE


@pytest.mark.parametrize("name", ["cam.mts", "cam.dav", "cam.bin", "cam"])
def test_existing_video_with_uncommon_extension_dispatches_as_video(tmp_path, name):
    cv2 = pytest.importorskip("cv2", reason="opencv-python required for video tests")
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (20, 16))
    for _ in range(2):
        writer.write(np.zeros((16, 20, 3), dtype=np.uint8))
    writer.release()
    source = clip.rename(tmp_path / name)

    assert classify_source(str(source)).kind == SourceKind.VIDEO


def _write_clip(path):
    cv2 = pytest.importorskip("cv2", reason="opencv-python required for video tests")
    clip = path.with_name(path.name + ".tmp.mp4")
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (20, 16))
    for _ in range(2):
        writer.write(np.zeros((16, 20, 3), dtype=np.uint8))
    writer.release()
    return clip.rename(path)


@pytest.mark.parametrize("name", ["cam.bin", "cam.dump", "cam"])
def test_source_lists_probe_videos_like_single_sources(tmp_path, name):
    probed = str(_write_clip(tmp_path / name))
    known = str(_write_clip(tmp_path / "known.mp4"))

    spec = classify_source([probed])
    assert spec.kind == SourceKind.STREAMS
    assert spec.items == (probed,)
    assert classify_source([known, probed]).items == (known, probed)

    stream_list = tmp_path / "cameras.streams"
    stream_list.write_text(f"{probed}\n", encoding="utf-8")
    assert classify_source(stream_list).items == (probed,)


def test_source_list_of_extensionless_images_stays_a_batch(tmp_path):
    path = tmp_path / "frame"
    Image.new("RGB", (8, 8)).save(path, format="PNG")

    spec = classify_source([path, str(path)])
    assert spec.kind == SourceKind.IMAGE_BATCH


def test_extensionless_image_file_stays_an_image(tmp_path):
    path = tmp_path / "frame"
    Image.new("RGB", (8, 8)).save(path, format="PNG")

    assert classify_source(path).kind == SourceKind.IMAGE


def test_missing_stream_list_fails_at_dispatch(tmp_path):
    path = Path(tmp_path) / "missing.streams"
    with pytest.raises(FileNotFoundError, match="Stream list not found"):
        classify_source(path)


def test_shared_video_loop_preserves_per_camera_path_and_frame_index():
    class FakeMultiSource:
        total_frames = 0
        fps = 25.0
        width = 8
        height = 6
        save_name = "streams"
        num_streams = 2

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def __iter__(self):
            for source_index, label in enumerate(("camera-a", "camera-b")):
                yield StreamFrame(
                    frame_bgr=np.zeros((6, 8, 3), dtype=np.uint8),
                    frame_idx=4 + source_index,
                    source_index=source_index,
                    source_label=label,
                    fps=25.0,
                )

    def predict_frame(_image):
        return Results(
            boxes=None,
            orig_shape=(6, 8),
            probs=Probs(torch.tensor([1.0])),
            names={0: "frame"},
        )

    results = list(
        run_video_inference(
            FakeMultiSource(),
            predict_frame,
            progress=False,
        )
    )

    assert [(result.path, result.frame_idx) for result in results] == [
        ("camera-a", 4),
        ("camera-b", 5),
    ]


# --- Finite sources in a stream list (#1084) ---------------------------------


# A lost wakeup would block these tests forever: fail them instead (unit runs
# set no global timeout).
_THREADED = pytest.mark.timeout(30)


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


def _fake_captures(monkeypatch, frames_by_source, props_by_source=None):
    """Route cv2.VideoCapture to fakes keyed by the locator OpenCV receives."""
    import cv2

    captures = {}

    def fake_video_capture(source, *args):
        capture = _FakeCapture(
            source,
            frames_by_source[source],
            props=(props_by_source or {}).get(source),
        )
        captures[source] = capture
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)
    return captures


def _video_file(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")  # decoded by the fake capture
    return str(path.absolute())


def _assert_reader_bounded(capture, taken, total):
    # Let the reader run ahead as far as it can: one frame queued and one
    # waiting to be queued, never more.
    assert _wait_until(lambda: capture.read_count >= min(taken + 2, total + 1))
    assert capture.read_count <= taken + 2


@_THREADED
@pytest.mark.parametrize("buffer", [False, True])
def test_video_file_waits_for_a_slow_consumer(tmp_path, monkeypatch, buffer):
    path = _video_file(tmp_path, "clip.mp4")
    captures = _fake_captures(monkeypatch, {path: _frames(0, 12)})

    packets = []
    with StreamSource(path, buffer=buffer) as stream:
        for packet in stream:
            packets.append(packet)
            _assert_reader_bounded(captures[path], len(packets), 12)

    assert [packet.frame_idx for packet in packets] == list(range(12))
    assert [int(packet.frame_bgr[0, 0, 0]) for packet in packets] == list(range(12))
    assert captures[path].released is True


@_THREADED
def test_vid_stride_scales_frame_fps_and_keeps_source_fps_raw(tmp_path, monkeypatch):
    path = _video_file(tmp_path, "clip.mp4")
    _fake_captures(monkeypatch, {path: _frames(0, 10), 0: _frames(1, 4)})

    with StreamSource(path, vid_stride=3) as recording:
        recorded = list(recording)
    with StreamSource(0, vid_stride=2, buffer=True) as camera:
        live = list(camera)

    assert [packet.frame_idx for packet in recorded] == [0, 3, 6, 9]
    assert recording.fps == 25.0
    assert all(packet.fps == pytest.approx(25.0 / 3) for packet in recorded)
    assert [packet.frame_idx for packet in live] == [0, 2]
    assert camera.fps == 25.0
    assert all(packet.fps == pytest.approx(12.5) for packet in live)


@_THREADED
def test_two_video_files_of_different_lengths_keep_every_frame(tmp_path, monkeypatch):
    short = _video_file(tmp_path, "short.mp4")
    long = _video_file(tmp_path, "long.mp4")
    captures = _fake_captures(monkeypatch, {short: _frames(1, 3), long: _frames(2, 9)})
    totals = {0: 3, 1: 9}

    seen = {0: [], 1: []}
    with MultiStreamSource([short, long]) as streams:
        for packet in streams:
            seen[packet.source_index].append(packet.frame_idx)
            for index, path in enumerate((short, long)):
                _assert_reader_bounded(captures[path], len(seen[index]), totals[index])

    assert seen == {0: [0, 1, 2], 1: list(range(9))}
    assert all(capture.released for capture in captures.values())


@_THREADED
def test_camera_keeps_its_newest_frame_while_a_listed_file_keeps_every_frame(
    tmp_path, monkeypatch
):
    path = _video_file(tmp_path, "clip.mp4")
    captures = _fake_captures(monkeypatch, {0: _frames(1, 5), path: _frames(2, 6)})

    seen = {0: [], 1: []}
    with MultiStreamSource([0, path]) as streams:
        # The camera reader never waits and reaches its end; the file reader
        # waits with frame 0 queued.
        assert _wait_until(lambda: captures[0].read_count == 6)
        assert _wait_until(lambda: captures[path].read_count == 2)
        for packet in streams:
            seen[packet.source_index].append(packet.frame_idx)

    assert seen == {0: [4], 1: list(range(6))}


def _waiting_file_stream(tmp_path, monkeypatch):
    path = _video_file(tmp_path, "clip.mp4")
    captures = _fake_captures(monkeypatch, {path: _frames(0, 10)})
    return StreamSource(path), captures, path


def _assert_stopped(stream, capture):
    assert stream._thread is not None and not stream._thread.is_alive()
    assert capture.released is True
    assert capture.read_count <= 3


@_THREADED
def test_break_stops_a_waiting_file_reader(tmp_path, monkeypatch):
    stream, captures, path = _waiting_file_stream(tmp_path, monkeypatch)
    with stream:
        for _packet in stream:
            # Frame 1 is queued and the reader waits to queue frame 2.
            assert _wait_until(lambda: captures[path].read_count == 3)
            break
    _assert_stopped(stream, captures[path])


@_THREADED
def test_consumer_exception_stops_a_waiting_file_reader(tmp_path, monkeypatch):
    stream, captures, path = _waiting_file_stream(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="consumer failed"), stream:
        for _packet in stream:
            assert _wait_until(lambda: captures[path].read_count == 3)
            raise RuntimeError("consumer failed")
    _assert_stopped(stream, captures[path])


@_THREADED
def test_release_stops_a_waiting_file_reader(tmp_path, monkeypatch):
    stream, captures, path = _waiting_file_stream(tmp_path, monkeypatch)
    stream.__enter__()
    # Frame 0 is queued and the reader waits to queue frame 1.
    assert _wait_until(lambda: captures[path].read_count == 2)
    stream.release()
    _assert_stopped(stream, captures[path])
    assert [packet.frame_idx for packet in stream._queue] == [0]


@_THREADED
def test_closing_the_results_generator_releases_a_waiting_file_reader(
    tmp_path, monkeypatch
):
    stream, captures, path = _waiting_file_stream(tmp_path, monkeypatch)

    def predict_frame(_image):
        return Results(
            boxes=None,
            orig_shape=(6, 8),
            probs=Probs(torch.tensor([1.0])),
            names={0: "frame"},
        )

    results = run_video_inference(stream, predict_frame, progress=False)
    assert next(results).frame_idx == 0
    assert _wait_until(lambda: captures[path].read_count == 3)
    results.close()
    _assert_stopped(stream, captures[path])


@_THREADED
def test_local_file_named_like_a_camera_opens_by_absolute_path(tmp_path, monkeypatch):
    (tmp_path / "0").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    expected = str(Path("0").absolute())
    captures = _fake_captures(monkeypatch, {expected: _frames(0, 2)})

    with StreamSource("0") as stream:
        packets = list(stream)

    assert list(captures) == [expected]
    assert stream._finite is True
    assert [packet.frame_idx for packet in packets] == [0, 1]


@_THREADED
def test_file_removed_after_opening_still_keeps_every_frame(tmp_path, monkeypatch):
    import cv2

    path = _video_file(tmp_path, "clip.mp4")
    captures = _fake_captures(monkeypatch, {path: _frames(0, 12)})
    open_fake = cv2.VideoCapture

    def open_then_remove(source, *args):
        capture = open_fake(source, *args)
        Path(path).unlink()  # the open handle stays valid, the path does not
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", open_then_remove)

    packets = []
    with StreamSource(path) as stream:
        for packet in stream:
            packets.append(packet)
            _assert_reader_bounded(captures[path], len(packets), 12)

    assert stream._finite is True
    assert [packet.frame_idx for packet in packets] == list(range(12))


@_THREADED
@pytest.mark.parametrize("fps", [float("nan"), float("inf"), 0.0])
def test_invalid_capture_fps_falls_back_to_30(monkeypatch, fps):
    import cv2

    _fake_captures(monkeypatch, {0: _frames(0, 1)}, {0: {cv2.CAP_PROP_FPS: fps}})
    with StreamSource(0) as stream:
        packets = list(stream)

    assert stream.fps == 30.0
    assert packets[0].fps == 30.0


@_THREADED
@pytest.mark.parametrize(
    "source, opened_as, frame_count, finite",
    [
        ("http://media.test/clip.mp4", None, 120, True),
        ("https://media.test/clip.mp4", None, 120, True),
        ("https://media.test/live.ts", None, 0, False),
        ("https://media.test/live.ts", None, float("inf"), False),
        ("https://media.test/live.m3u8", None, 120, False),
        ("rtsp://media.test/camera", None, 120, False),
        ("https://youtu.be/example", "https://media.test/direct.mp4", 120, False),
        (0, None, 120, False),
    ],
)
def test_only_recordings_are_finite(
    monkeypatch, source, opened_as, frame_count, finite
):
    import cv2

    opened_as = source if opened_as is None else opened_as
    monkeypatch.setattr(source_module, "resolve_youtube_stream", lambda _url: opened_as)
    _fake_captures(
        monkeypatch,
        {opened_as: _frames(0, 1)},
        {opened_as: {cv2.CAP_PROP_FRAME_COUNT: frame_count}},
    )
    with StreamSource(source) as stream:
        list(stream)

    assert stream._finite is finite


def test_list_of_images_dispatches_as_image_batch():
    images = [Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))]
    spec = classify_source(images)
    assert spec.kind == SourceKind.IMAGE_BATCH
    assert spec.items == tuple(images)


def test_bare_generator_dispatches_as_image_sequence():
    def frames():
        yield Image.new("RGB", (4, 4))

    gen = frames()
    spec = classify_source(gen)
    assert spec.kind == SourceKind.IMAGE_SEQUENCE
    assert spec.source is gen


def test_ndarray_is_not_mistaken_for_an_image_sequence():
    # np.ndarray has __iter__ but not __next__; must stay a single IMAGE.
    assert classify_source(np.zeros((4, 4, 3), dtype=np.uint8)).kind == SourceKind.IMAGE


@pytest.mark.parametrize(
    "batch",
    [np.zeros((2, 8, 8, 3), dtype=np.uint8), torch.zeros(2, 3, 8, 8)],
    ids=["nhwc_array", "nchw_tensor"],
)
def test_batched_array_is_an_image_batch(batch):
    spec = classify_source(batch)

    assert spec.kind == SourceKind.IMAGE_BATCH
    assert len(spec.items) == 2
    assert all(item.ndim == 3 for item in spec.items)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((8, 8, 3), dtype=np.uint8),
        torch.zeros(3, 8, 8),
        torch.zeros(1, 4, 3, 8, 8),
    ],
    ids=["hwc_array", "chw_tensor", "clip_tensor"],
)
def test_unbatched_array_stays_a_single_image(image):
    assert classify_source(image).kind == SourceKind.IMAGE


def test_bytesio_is_not_mistaken_for_an_image_sequence():
    assert classify_source(io.BytesIO(b"image bytes")).kind == SourceKind.IMAGE


class TestImageSequenceSource:
    def test_iterates_a_finite_list_reporting_its_length(self):
        images = [Image.new("RGB", (4, 4)) for _ in range(3)]
        src = ImageSequenceSource(images, fps=15.0, save_name="clip")

        assert src.total_frames == 3
        with src as opened:
            packets = list(opened)

        assert [p.frame_idx for p in packets] == [0, 1, 2]
        assert all(p.fps == 15.0 for p in packets)
        assert all(p.frame_bgr.shape == (4, 4, 3) for p in packets)
        assert src.save_name == "clip"

    def test_iterates_a_lazy_iterator_reporting_unknown_length(self):
        def frames():
            for _ in range(5):
                yield Image.new("RGB", (4, 4))

        src = ImageSequenceSource(frames())
        assert src.total_frames == 0

        packets = list(src)
        assert [p.frame_idx for p in packets] == [0, 1, 2, 3, 4]

    def test_applies_vid_stride(self):
        images = [Image.new("RGB", (4, 4)) for _ in range(5)]
        src = ImageSequenceSource(images, vid_stride=2)

        packets = list(src)
        assert [p.frame_idx for p in packets] == [0, 2, 4]
        assert src.total_frames == 3

    def test_vid_stride_scales_down_reported_fps(self):
        # Retaining half the frames must halve the reported fps, or a saved
        # output video (written one retained frame per tick) plays back
        # vid_stride times too fast.
        images = [Image.new("RGB", (4, 4)) for _ in range(4)]
        src = ImageSequenceSource(images, vid_stride=2, fps=30.0)

        packets = list(src)
        assert all(p.fps == 15.0 for p in packets)

    def test_bgr_numpy_frames_preserve_their_color_format(self):
        frame_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        frame_bgr[:] = [0, 0, 255]
        src = ImageSequenceSource([frame_bgr], color_format="bgr")

        (packet,) = list(src)
        assert packet.frame_bgr[0, 0].tolist() == [0, 0, 255]

    def test_numpy_frames_default_to_bgr(self):
        frame_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
        frame_bgr[:] = [0, 0, 255]
        src = ImageSequenceSource([frame_bgr])

        (packet,) = list(src)
        assert packet.frame_bgr[0, 0].tolist() == [0, 0, 255]

    @pytest.mark.parametrize("fps", [0, -1, np.nan, np.inf])
    def test_rejects_invalid_fps(self, fps):
        with pytest.raises(ValueError, match="fps must be a finite value > 0"):
            ImageSequenceSource([Image.new("RGB", (4, 4))], fps=fps)

    def test_path_items_are_reported_as_the_source_label(self, tmp_path):
        path = tmp_path / "frame.png"
        Image.new("RGB", (4, 4)).save(path)
        src = ImageSequenceSource([path])

        (packet,) = list(src)
        assert packet.source_label == str(path)

    def test_in_memory_items_have_no_source_label(self):
        src = ImageSequenceSource([Image.new("RGB", (4, 4))])

        (packet,) = list(src)
        assert packet.source_label is None

    def test_reiteration_raises(self):
        src = ImageSequenceSource([Image.new("RGB", (4, 4))])
        list(src)
        with pytest.raises(RuntimeError, match="already been consumed"):
            list(src)
